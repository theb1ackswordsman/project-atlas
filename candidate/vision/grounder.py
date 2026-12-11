"""
Pluggable plain-English object grounding for Level 3.
Supports offline MockGrounder and box-format normalization (pixel vs 0-1000, x/y order).
"""

from dataclasses import dataclass
import base64
import json
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request
import cv2
import numpy as np


def _load_dotenv(path: str) -> None:
    """Load key=value settings without overriding variables already exported by the shell."""
    if not os.path.isfile(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as env_file:
            for raw_line in env_file:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip("\"").strip("'")
                if key and key not in os.environ:
                    os.environ[key] = value
    except OSError:
        return


@dataclass
class GroundingResult:
    found: bool
    bbox: Optional[Tuple[int, int, int, int]] = None  # (x, y, w, h) in pixels
    confidence: float = 0.0
    label: str = ""
    raw_response: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


def normalize_bbox(
    raw_box: Sequence[float],
    frame_w: int,
    frame_h: int,
    box_format: str = "auto",
) -> Optional[Tuple[int, int, int, int]]:
    """
    Normalize provider bounding boxes to integer pixel (x, y, w, h).

    Supported `box_format` values:
      - "xywh_px": [x, y, w, h] in pixels
      - "xyxy_px": [x1, y1, x2, y2] in pixels
      - "xywh_norm": [x, y, w, h] in [0, 1]
      - "xyxy_norm": [x1, y1, x2, y2] in [0, 1]
      - "yx_1000" / "gemini_yx": [ymin, xmin, ymax, xmax] in [0, 1000]
      - "xy_1000": [xmin, ymin, xmax, ymax] in [0, 1000]
      - "auto": infers 0-1 normalized vs 0-1000 vs pixel xyxy
    """
    if not raw_box or len(raw_box) != 4:
        return None
    v0, v1, v2, v3 = [float(v) for v in raw_box]
    if not all(np.isfinite([v0, v1, v2, v3])):
        return None

    fmt = box_format.lower()
    if fmt == "auto":
        mx = max(abs(v0), abs(v1), abs(v2), abs(v3))
        if mx <= 1.0 + 1e-6:
            fmt = "xyxy_norm" if (v2 > v0 and v3 > v1 and mx <= 1.0) else "xywh_norm"
        elif mx <= 1000.0 and (frame_w > 1000 or frame_h > 1000 or (v2 <= 1000 and v3 <= 1000)):
            # Default 0-1000 assumption: [xmin, ymin, xmax, ymax] unless caller specifies yx_1000
            fmt = "xy_1000"
        else:
            fmt = "xyxy_px"

    if fmt in ("yx_1000", "gemini_yx"):
        ymin, xmin, ymax, xmax = v0, v1, v2, v3
        x1 = int(round((xmin / 1000.0) * frame_w))
        y1 = int(round((ymin / 1000.0) * frame_h))
        x2 = int(round((xmax / 1000.0) * frame_w))
        y2 = int(round((ymax / 1000.0) * frame_h))
    elif fmt == "xy_1000":
        xmin, ymin, xmax, ymax = v0, v1, v2, v3
        x1 = int(round((xmin / 1000.0) * frame_w))
        y1 = int(round((ymin / 1000.0) * frame_h))
        x2 = int(round((xmax / 1000.0) * frame_w))
        y2 = int(round((ymax / 1000.0) * frame_h))
    elif fmt == "xyxy_norm":
        x1 = int(round(v0 * frame_w))
        y1 = int(round(v1 * frame_h))
        x2 = int(round(v2 * frame_w))
        y2 = int(round(v3 * frame_h))
    elif fmt == "xywh_norm":
        x1 = int(round(v0 * frame_w))
        y1 = int(round(v1 * frame_h))
        x2 = int(round((v0 + v2) * frame_w))
        y2 = int(round((v1 + v3) * frame_h))
    elif fmt == "xywh_px":
        x1 = int(round(v0))
        y1 = int(round(v1))
        x2 = int(round(v0 + v2))
        y2 = int(round(v1 + v3))
    else:  # xyxy_px
        x1 = int(round(v0))
        y1 = int(round(v1))
        x2 = int(round(v2))
        y2 = int(round(v3))

    x1 = max(0, min(frame_w - 1, x1))
    y1 = max(0, min(frame_h - 1, y1))
    x2 = max(0, min(frame_w, x2))
    y2 = max(0, min(frame_h, y2))
    w = x2 - x1
    h = y2 - y1
    if w <= 1 or h <= 1:
        return None
    return (x1, y1, w, h)


class MockGrounder:
    """
    Deterministic offline grounder for testing and CPU benchmarking without API keys.
    Supports keyword-guided HSV/color grounding or explicit mock_boxes injection.
    """

    COLOR_RANGES: Dict[str, List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]] = {
        "red": [((0, 90, 60), (12, 255, 255)), ((168, 90, 60), (180, 255, 255))],
        "orange": [((10, 100, 70), (25, 255, 255))],
        "yellow": [((22, 90, 70), (36, 255, 255))],
        "green": [((38, 70, 50), (85, 255, 255))],
        "cyan": [((85, 70, 50), (105, 255, 255))],
        "blue": [((100, 80, 50), (132, 255, 255))],
        "purple": [((132, 60, 50), (165, 255, 255))],
    }

    def __init__(self, latency_s: float = 0.0):
        self.latency_s = latency_s

    def ground(self, frame: np.ndarray, description: str) -> GroundingResult:
        if self.latency_s > 0:
            import time
            time.sleep(self.latency_s)

        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        desc_lower = description.lower()

        mask = None
        matched_color = "salient"
        for color_name, ranges in self.COLOR_RANGES.items():
            if color_name in desc_lower:
                matched_color = color_name
                mask = np.zeros((h, w), dtype=np.uint8)
                for lo, hi in ranges:
                    mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(lo), np.array(hi)))
                break

        if mask is None:
            # Fallback: most saturated foreground region
            s_chan = hsv[:, :, 1]
            v_chan = hsv[:, :, 2]
            mask = cv2.bitwise_and(
                cv2.inRange(s_chan, 70, 255),
                cv2.inRange(v_chan, 50, 255),
            )

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        best_area = 0
        best_bbox = None
        for idx in range(1, num_labels):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area >= 60 and area > best_area:
                best_area = area
                x = int(stats[idx, cv2.CC_STAT_LEFT])
                y = int(stats[idx, cv2.CC_STAT_TOP])
                bw = int(stats[idx, cv2.CC_STAT_WIDTH])
                bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
                best_bbox = (x, y, bw, bh)

        if best_bbox is None:
            return GroundingResult(found=False, bbox=None, confidence=0.0, label=description)

        return GroundingResult(
            found=True,
            bbox=best_bbox,
            confidence=0.95,
            label=f"mock:{matched_color}",
        )


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", text, re.DOTALL)
        if brace:
            text = brace.group(0)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


class VisionGrounder:
    """
    Env-var configured async-ready VLM/LLM grounding adapter.
    Reads VISION_API_URL, VISION_API_KEY, VISION_MODEL (plus optional VISION_BOX_FORMAT, VISION_API_PROVIDER).
    Supports OpenAI-compatible chat completions and Gemini REST generateContent.
    """

    SYSTEM_PROMPT = (
        "Locate the object described by the user in the image. "
        "Respond ONLY with valid JSON: "
        '{"found": true, "bbox": [x1, y1, x2, y2], "box_format": "xy_1000", "confidence": 0.9, "label": "..."} '
        'or {"found": false, "bbox": null, "confidence": 0.0, "label": "not found"} if absent.'
    )

    def __init__(
        self,
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        box_format: Optional[str] = None,
        provider: Optional[str] = None,
        timeout_s: float = 12.0,
    ):
        env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "vision", ".env")
        _load_dotenv(env_path)
        self.api_url = (api_url if api_url is not None else os.environ.get("VISION_API_URL", "")).strip()
        self.api_key = (api_key if api_key is not None else os.environ.get("VISION_API_KEY", "")).strip()
        self.model = (model if model is not None else os.environ.get("VISION_MODEL", "gpt-4o-mini")).strip()
        self.box_format = (box_format if box_format is not None else os.environ.get("VISION_BOX_FORMAT", "auto")).strip()
        self.provider = (provider if provider is not None else os.environ.get("VISION_API_PROVIDER", "auto")).strip().lower()
        self.timeout_s = timeout_s

    def is_configured(self) -> bool:
        return bool(self.api_url and self.api_key)

    def _detect_provider(self) -> str:
        if self.provider in ("openai", "gemini"):
            return self.provider
        if "generativelanguage.googleapis.com" in self.api_url or ":generateContent" in self.api_url:
            return "gemini"
        return "openai"

    def parse_provider_payload(self, raw_text: str, frame_w: int, frame_h: int) -> GroundingResult:
        parsed = _extract_json_object(raw_text)
        if not parsed:
            return GroundingResult(found=False, error=f"Unparseable VLM response: {raw_text[:120]}")

        if parsed.get("found") is False:
            return GroundingResult(
                found=False,
                bbox=None,
                confidence=float(parsed.get("confidence", 0.0)),
                label=str(parsed.get("label", "not found")),
                raw_response=parsed,
            )

        raw_box = parsed.get("bbox") or parsed.get("box_2d") or parsed.get("box")
        if raw_box is None:
            return GroundingResult(found=False, bbox=None, confidence=0.0, label="not found", raw_response=parsed)

        # Gemini `box_2d` defaults to [ymin, xmin, ymax, xmax] in 0-1000 unless overridden
        inferred_fmt = self.box_format
        if inferred_fmt == "auto":
            if "box_format" in parsed and isinstance(parsed["box_format"], str):
                inferred_fmt = parsed["box_format"]
            elif "box_2d" in parsed or self._detect_provider() == "gemini":
                inferred_fmt = "yx_1000"

        bbox = normalize_bbox(raw_box, frame_w, frame_h, box_format=inferred_fmt)
        if bbox is None:
            return GroundingResult(found=False, bbox=None, confidence=0.0, label="invalid_bbox", raw_response=parsed)

        return GroundingResult(
            found=True,
            bbox=bbox,
            confidence=float(parsed.get("confidence", 0.85)),
            label=str(parsed.get("label", "")),
            raw_response=parsed,
        )

    def ground(self, frame: np.ndarray, description: str) -> GroundingResult:
        if not self.is_configured():
            return GroundingResult(found=False, error="VISION_API_URL or VISION_API_KEY not set")

        fh, fw = frame.shape[:2]
        ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok_enc:
            return GroundingResult(found=False, error="Failed to JPEG-encode frame")
        b64_img = base64.b64encode(buf.tobytes()).decode("ascii")

        provider = self._detect_provider()
        prompt_text = f"{self.SYSTEM_PROMPT}\nTarget description: {description}"

        if provider == "gemini":
            url = self.api_url
            if "key=" not in url and self.api_key:
                sep = "&" if "?" in url else "?"
                url = f"{url}{sep}key={self.api_key}"
            body = {
                "contents": [{
                    "parts": [
                        {"text": prompt_text},
                        {"inlineData": {"mimeType": "image/jpeg", "data": b64_img}},
                    ]
                }],
                "generationConfig": {"temperature": 0.0},
            }
            headers = {"Content-Type": "application/json"}
        else:
            url = self.api_url
            body = {
                "model": self.model,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": f"Target description: {description}"},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                        ],
                    },
                ],
            }
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            }

        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            return GroundingResult(found=False, error=f"API request failed: {exc}")

        if provider == "gemini":
            text = (
                resp_data.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
            )
        else:
            text = (
                resp_data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )

        return self.parse_provider_payload(text, fw, fh)


class AsyncGrounderWorker:
    """
    Non-blocking background worker for slow semantic grounding.
    Never blocks the main frame loop.
    """

    def __init__(self, grounder: Any):
        self.grounder = grounder
        self._lock = threading.Lock()
        self._busy = False
        self._result: Optional[Tuple[int, float, GroundingResult]] = None

    def is_busy(self) -> bool:
        with self._lock:
            return self._busy

    def submit(self, frame: np.ndarray, description: str, frame_idx: int, timestamp_ms: float) -> bool:
        with self._lock:
            if self._busy:
                return False
            self._busy = True

        frame_copy = frame.copy()

        def _worker() -> None:
            try:
                res = self.grounder.ground(frame_copy, description)
            except Exception as exc:
                res = GroundingResult(found=False, error=str(exc))
            with self._lock:
                self._result = (frame_idx, timestamp_ms, res)
                self._busy = False

        threading.Thread(target=_worker, daemon=True).start()
        return True

    def poll_result(self) -> Optional[Tuple[int, float, GroundingResult]]:
        with self._lock:
            res = self._result
            self._result = None
            return res
