"""
Level 3 Vision Pipeline Runner.
Supports both `--video <file>` and `--live <camera_idx|frame_dir>` through the same
`process_frame(frame, timestamp_ms, description)` API.
"""

import argparse
import glob
import json
import math
import os
import time
from typing import Any, Dict, Iterator, Optional, Tuple
import cv2
import numpy as np

from grounder import AsyncGrounderWorker, MockGrounder, VisionGrounder
from segmenter_tracker import SegmenterTracker


STATUS_COLORS = {
    "TRACKING": (40, 210, 60),
    "REACQUIRING": (0, 190, 255),
    "LOST": (40, 40, 230),
}


def draw_overlay(frame: np.ndarray, res: Dict[str, Any], prompt: str) -> np.ndarray:
    vis = frame.copy()
    mask = res.get("mask")
    status = res["status"]
    color = STATUS_COLORS.get(status, (200, 200, 200))

    if mask is not None and res["area_px"] > 0:
        overlay = vis.copy()
        overlay[mask > 0] = (0, 220, 180)
        vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (0, 255, 220), 2)

    if res.get("obb_points"):
        pts = np.array(res["obb_points"], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [pts], True, (255, 180, 0), 2)

    proposals = res.get("proposals") or []
    for idx, (px, py, pw, ph) in enumerate(proposals, start=1):
        cv2.rectangle(vis, (px, py), (px + pw, py + ph), (255, 200, 40), 2)
        cv2.putText(vis, f"#{idx}", (px + 4, max(18, py + 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 220, 60), 2)

    if res["bbox"] is not None:
        x, y, bw, bh = res["bbox"]
        cv2.rectangle(vis, (x, y), (x + bw, y + bh), color, 2)

    if res["centroid_px"] is not None:
        cx, cy = int(round(res["centroid_px"][0])), int(round(res["centroid_px"][1]))
        cv2.drawMarker(vis, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
        if res["orientation_deg"] is not None:
            ang = math.radians(res["orientation_deg"])
            ex = int(round(cx + 45 * math.cos(ang)))
            ey = int(round(cy + 45 * math.sin(ang)))
            cv2.arrowedLine(vis, (cx, cy), (ex, ey), (255, 255, 0), 2, tipLength=0.25)

    mode_str = f"DETECTED {len(proposals)} OBJECTS (click/#1-9 or [s])" if proposals else f"{status} | FPS: {res['fps_instant']:.1f} | Area: {res['area_px']}px"
    cv2.rectangle(vis, (8, 8), (min(vis.shape[1] - 8, 560), 82), (20, 20, 20), -1)
    cv2.putText(vis, mode_str, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 220, 60) if proposals else color, 2)
    cv2.putText(vis, f"Prompt: {prompt[:48]}", (16, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1)
    cv2.putText(vis, "Keys: [click / 1-9] pick  [s] draw box  [r] reset  [q] quit", (16, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 220, 255), 1)
    return vis


def _iter_video_frames(video_path: str) -> Iterator[Tuple[np.ndarray, float]]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts_ms = (idx / fps) * 1000.0
            yield frame, ts_ms
            idx += 1
    finally:
        cap.release()


def _iter_live_frames(live_source: str, max_frames: int = 0) -> Iterator[Tuple[np.ndarray, float]]:
    if os.path.isdir(live_source):
        patterns = ("*.png", "*.jpg", "*.jpeg", "*.bmp")
        files = []
        for pat in patterns:
            files.extend(glob.glob(os.path.join(live_source, pat)))
        files.sort()
        t_start = time.perf_counter()
        for idx, fpath in enumerate(files):
            if max_frames > 0 and idx >= max_frames:
                break
            frame = cv2.imread(fpath)
            if frame is None:
                continue
            ts_ms = (time.perf_counter() - t_start) * 1000.0 if idx > 0 else 0.0
            yield frame, ts_ms
        return

    cam_idx = int(live_source) if live_source.isdigit() else live_source
    cap = cv2.VideoCapture(cam_idx)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open live source: {live_source}")
    t_start = time.perf_counter()
    count = 0
    try:
        while max_frames <= 0 or count < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            ts_ms = (time.perf_counter() - t_start) * 1000.0
            yield frame, ts_ms
            count += 1
    finally:
        cap.release()


def build_tracker(use_mock: bool = False, mock_latency_s: float = 0.0) -> SegmenterTracker:
    if not use_mock:
        vg = VisionGrounder()
        if vg.is_configured():
            return SegmenterTracker(AsyncGrounderWorker(vg))
    return SegmenterTracker(AsyncGrounderWorker(MockGrounder(latency_s=mock_latency_s)))


def run_pipeline(
    frame_iter: Iterator[Tuple[np.ndarray, float]],
    prompt: str,
    out_dir: str,
    use_mock: bool = False,
    mock_latency_s: float = 0.0,
    tracker: Optional[SegmenterTracker] = None,
    write_video: bool = True,
    show: bool = False,
    select_roi: bool = False,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    tracks_path = os.path.join(out_dir, "tracks.jsonl")
    video_out_path = os.path.join(out_dir, "annotated.mp4")

    if tracker is None:
        tracker = build_tracker(use_mock=use_mock, mock_latency_s=mock_latency_s)

    writer = None
    latencies_ms = []
    statuses = []

    roi_pending = select_roi
    if select_roi or (show and not use_mock and not VisionGrounder().is_configured()):
        tracker.manual_roi_mode = True

    win_name = "ATLAS Level 3 Vision"
    click_state: Dict[str, Any] = {"pt": None}

    def _on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            click_state["pt"] = (x, y)

    if show:
        cv2.namedWindow(win_name)
        cv2.setMouseCallback(win_name, _on_mouse)

    with open(tracks_path, "w", encoding="utf-8") as tf:
        for frame, ts_ms in frame_iter:
            if roi_pending:
                roi_pending = False
                sel_win = "Select Object (Draw Box + ENTER)"
                box = cv2.selectROI(sel_win, frame, fromCenter=False, showCrosshair=True)
                cv2.destroyWindow(sel_win)
                cv2.waitKey(1)
                if box[2] > 2 and box[3] > 2:
                    tracker.manual_roi_mode = True
                    tracker.frame_history.append((tracker.frame_idx, frame))
                    tracker._catch_up_from_grounding(tracker.frame_idx, tuple(int(v) for v in box))
                continue

            t0 = time.perf_counter()
            res = tracker.process_frame(frame, ts_ms, prompt)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(lat_ms)
            statuses.append(res["status"])

            # Handle click inside any detected proposal box
            if show and click_state["pt"] is not None:
                cx, cy = click_state["pt"]
                click_state["pt"] = None
                for px, py, pw, ph in res.get("proposals") or []:
                    if px <= cx <= px + pw and py <= cy <= py + ph:
                        tracker.manual_roi_mode = True
                        tracker._catch_up_from_grounding(res["frame_idx"], (px, py, pw, ph))
                        break

            record = {
                "frame_idx": res["frame_idx"],
                "timestamp_ms": res["timestamp_ms"],
                "status": res["status"],
                "centroid_px": res["centroid_px"],
                "centroid_norm": res["centroid_norm"],
                "bbox": res["bbox"],
                "orientation_deg": res["orientation_deg"],
                "area_px": res["area_px"],
                "area_pct": res["area_pct"],
                "displacement_px": res["displacement_px"],
                "velocity_px_per_frame": res["velocity_px_per_frame"],
                "fps_instant": res["fps_instant"],
                "vlm_sync_age_ms": res["vlm_sync_age_ms"],
            }
            tf.write(json.dumps(record) + "\n")

            if write_video or show:
                vis = draw_overlay(frame, res, prompt)
                if write_video:
                    if writer is None:
                        fh, fw = frame.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(video_out_path, fourcc, 30.0, (fw, fh))
                    writer.write(vis)
                if show:
                    cv2.imshow(win_name, vis)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        break
                    if key == ord("s"):
                        roi_pending = True
                    elif key == ord("r"):
                        tracker.manual_roi_mode = True
                        tracker.reset_to_discovery()
                    elif ord("1") <= key <= ord("9"):
                        p_idx = key - ord("1")
                        props = res.get("proposals") or []
                        if p_idx < len(props):
                            tracker.manual_roi_mode = True
                            tracker._catch_up_from_grounding(res["frame_idx"], props[p_idx])

    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()

    avg_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    avg_fps = (1000.0 / avg_ms) if avg_ms > 0 else 0.0
    return {
        "frames": len(latencies_ms),
        "avg_latency_ms": round(avg_ms, 3),
        "p95_latency_ms": round(p95_ms, 3),
        "avg_fps": round(avg_fps, 2),
        "statuses": statuses,
        "tracks_path": tracks_path,
        "video_out_path": video_out_path if write_video else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Level 3 Prompt-Driven Vision Pipeline")
    parser.add_argument("--prompt", required=True, help="Plain-English target object description")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--video", help="Path to input video file")
    group.add_argument("--live", help="Live source: camera index (0) or frame directory")
    parser.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "out"))
    parser.add_argument("--mock", action="store_true", help="Force offline MockGrounder")
    parser.add_argument("--show", action="store_true", help="Display live annotated preview window (press q or ESC to quit)")
    parser.add_argument("--select-roi", action="store_true", help="Draw an initial bounding box around any object on frame 0")
    parser.add_argument("--max-frames", type=int, default=0, help="0 = run until q/ESC (live) or end of file")
    args = parser.parse_args()

    if args.video:
        it = _iter_video_frames(args.video)
    else:
        it = _iter_live_frames(args.live, max_frames=args.max_frames)

    summary = run_pipeline(it, args.prompt, args.out_dir, use_mock=args.mock, show=args.show, select_roi=args.select_roi)
    print(json.dumps({k: v for k, v in summary.items() if k != "statuses"}, indent=2))


if __name__ == "__main__":
    main()
