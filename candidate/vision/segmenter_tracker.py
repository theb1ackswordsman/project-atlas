"""
Fast local segmentation, multi-object proposal discovery, morphological mask cleaning,
spatial geometry extraction, and strict target-locked tracking (TRACKING / REACQUIRING / LOST).

- Discovery (offline/unselected): detects distinct objects via Lab center-surround saliency + edges + NMS.
- Initialization: GrabCut inside the selected/grounded bounding box (no prompt color words or fixed HSV).
- Tracking: Forward-backward Lucas-Kanade optical flow + online-updated CIE Lab foreground/background
  posterior with spatial prior + 16x16 Lab patch & histogram lock verification.
"""

from collections import deque
import math
import time
from typing import Any, Deque, Dict, List, Optional, Tuple
import cv2
import numpy as np


_OPEN_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def clean_mask(
    mask: np.ndarray,
    min_area_px: int = 30,
    prev_centroid: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """
    Denoise a binary mask via morphological open/close and select the best connected component.
    Returns a clean uint8 binary mask with values {0, 255}.
    """
    if mask is None or mask.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)

    binary = (mask > 0).astype(np.uint8) * 255
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, _OPEN_KERNEL)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, _CLOSE_KERNEL)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(closed)

    best_idx = -1
    best_score = -1.0
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue
        if prev_centroid is not None:
            cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
            dist = math.hypot(cx - prev_centroid[0], cy - prev_centroid[1])
            score = area / (1.0 + 0.08 * dist)
        else:
            score = float(area)
        if score > best_score:
            best_score = score
            best_idx = idx

    if best_idx < 0:
        return np.zeros_like(closed)

    out = np.zeros_like(closed)
    out[labels == best_idx] = 255
    return out


def _candidate_matches_prediction(
    candidate_box: Tuple[int, int, int, int],
    predicted_box: Tuple[int, int, int, int],
    max_center_error_fraction: float = 0.35,
) -> bool:
    cx, cy, cw, ch = candidate_box
    px, py, pw, ph = predicted_box
    if min(cw, ch, pw, ph) <= 0:
        return False

    candidate_cx = cx + cw * 0.5
    candidate_cy = cy + ch * 0.5
    predicted_cx = px + pw * 0.5
    predicted_cy = py + ph * 0.5
    max_error = max(6.0, math.hypot(pw, ph) * max_center_error_fraction)
    if math.hypot(candidate_cx - predicted_cx, candidate_cy - predicted_cy) > max_error:
        return False

    intersection_w = max(0, min(cx + cw, px + pw) - max(cx, px))
    intersection_h = max(0, min(cy + ch, py + ph) - max(cy, py))
    intersection = intersection_w * intersection_h
    return intersection / max(1, min(cw * ch, pw * ph)) >= 0.15


def extract_mask_geometry(mask: np.ndarray, frame_w: int, frame_h: int) -> Dict[str, Any]:
    """
    Compute centroid, tight AABB, OBB, principal-axis orientation angle, and area
    directly from the cleaned binary segmentation mask.
    """
    area_px = int(cv2.countNonZero(mask))
    total_px = max(1, frame_w * frame_h)
    area_pct = round((area_px / total_px) * 100.0, 4)

    if area_px == 0:
        return {
            "area_px": 0,
            "area_pct": 0.0,
            "centroid_px": None,
            "centroid_norm": None,
            "bbox": None,
            "orientation_deg": None,
            "obb_points": None,
        }

    m = cv2.moments(mask, binaryImage=True)
    m00 = m["m00"] if m["m00"] > 0 else float(area_px)
    cx = float(m["m10"] / m00)
    cy = float(m["m01"] / m00)

    x, y, bw, bh = cv2.boundingRect(mask)

    mu20 = m["mu20"] / m00
    mu02 = m["mu02"] / m00
    mu11 = m["mu11"] / m00
    theta_rad = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
    orientation_deg = math.degrees(theta_rad)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    obb_points = None
    if contours:
        largest = max(contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(largest)
        box = cv2.boxPoints(rect)
        obb_points = [[int(round(pt[0])), int(round(pt[1]))] for pt in box]

    return {
        "area_px": area_px,
        "area_pct": area_pct,
        "centroid_px": [round(cx, 2), round(cy, 2)],
        "centroid_norm": [round(cx / frame_w, 5), round(cy / frame_h, 5)],
        "bbox": [int(x), int(y), int(bw), int(bh)],
        "orientation_deg": round(orientation_deg, 2),
        "obb_points": obb_points,
    }


def _box_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax1 + aw, bx1 + bw)
    iy2 = min(ay1 + ah, by1 + bh)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / max(1, union)


def detect_object_proposals(
    frame: np.ndarray,
    max_proposals: int = 9,
    min_area_frac: float = 0.004,
    max_area_frac: float = 0.35,
    motion_mask: Optional[np.ndarray] = None,
) -> List[Tuple[int, int, int, int]]:
    """
    Detect distinct foreground/salient objects in a frame using Lab center-surround contrast,
    edge boundaries, and optional motion foreground mask, followed by NMS.
    Filters out static full-border background structures and extreme aspect ratios.
    """
    fh, fw = frame.shape[:2]
    scale = min(1.0, 320.0 / max(fw, fh))
    sw = max(32, int(round(fw * scale)))
    sh = max(32, int(round(fh * scale)))
    small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else frame

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2Lab).astype(np.float32)
    fine = cv2.GaussianBlur(lab, (3, 3), 0)
    coarse = cv2.GaussianBlur(lab, (35, 35), 0)
    sal = np.linalg.norm(fine - coarse, axis=2)
    sal_u8 = np.clip(sal * (255.0 / max(1.0, float(np.percentile(sal, 98)))), 0, 255).astype(np.uint8)

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 140)
    edges_dil = cv2.dilate(edges, _OPEN_KERNEL, iterations=1)

    _, sal_bin = cv2.threshold(sal_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    combined = cv2.bitwise_and(sal_bin, cv2.dilate(edges_dil, _CLOSE_KERNEL, iterations=1))

    motion_small = None
    if motion_mask is not None and motion_mask.size > 0:
        motion_small = cv2.resize(motion_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
        motion_small = cv2.morphologyEx(motion_small, cv2.MORPH_OPEN, _OPEN_KERNEL)
        motion_small = cv2.morphologyEx(motion_small, cv2.MORPH_CLOSE, _CLOSE_KERNEL)
        combined = cv2.bitwise_or(combined, motion_small)

    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, _CLOSE_KERNEL)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, _OPEN_KERNEL)

    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    small_area = float(sw * sh)
    scored: List[Tuple[float, Tuple[int, int, int, int]]] = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        box_area = bw * bh
        if box_area < min_area_frac * small_area or box_area > max_area_frac * small_area:
            continue
        if bw < 16 or bh < 16:
            continue
        aspect = max(bw / max(1, bh), bh / max(1, bw))
        if aspect > 4.5:
            continue
        # Reject static background patches touching two or more frame borders
        border_hits = int(x <= 2) + int(y <= 2) + int(x + bw >= sw - 2) + int(y + bh >= sh - 2)
        if border_hits >= 2:
            continue

        mean_sal = float(np.mean(sal_u8[y:y + bh, x:x + bw]))
        motion_bonus = 1.0
        if motion_small is not None:
            m_frac = float(np.mean(motion_small[y:y + bh, x:x + bw] > 0))
            motion_bonus = 1.0 + 3.0 * m_frac

        # Prefer centered foreground objects over corner clutter
        cx_n = (x + bw * 0.5) / sw - 0.5
        cy_n = (y + bh * 0.5) / sh - 0.5
        center_weight = math.exp(-2.0 * (cx_n * cx_n + cy_n * cy_n))

        fill_ratio = cv2.contourArea(cnt) / max(1.0, float(box_area))
        score = mean_sal * motion_bonus * center_weight * (0.4 + 0.6 * fill_ratio) * math.sqrt(box_area)
        fx = int(round(x / scale))
        fy = int(round(y / scale))
        fbw = min(fw - fx, max(12, int(round(bw / scale))))
        fbh = min(fh - fy, max(12, int(round(bh / scale))))
        scored.append((score, (fx, fy, fbw, fbh)))

    scored.sort(key=lambda item: item[0], reverse=True)
    kept: List[Tuple[int, int, int, int]] = []
    for _, box in scored:
        if any(_box_iou(box, prev) > 0.35 for prev in kept):
            continue
        kept.append(box)
        if len(kept) >= max_proposals:
            break
    return kept


class SegmenterTracker:
    """
    High-FPS local segmenter & tracker:
      - Initializes via GrabCut inside the grounded/selected bbox.
      - Learns CIE Lab (L,a) & (a,b) histograms + 16x16 Lab spatial signature from GrabCut pixels.
      - Tracks strictly via forward-backward optical flow + online-updated background posterior
        + spatial prior inside the locked box, refusing to jump to background lookalikes.
    """

    def __init__(
        self,
        async_grounder: Any,
        reground_interval_ms: float = 2000.0,
        min_area_px: int = 40,
        max_jump_frac: float = 0.25,
        history_len: int = 32,
    ):
        self.async_grounder = async_grounder
        self.reground_interval_ms = reground_interval_ms
        self.min_area_px = min_area_px
        self.max_jump_frac = max_jump_frac

        self.status: str = "REACQUIRING"
        self.manual_roi_mode: bool = False
        self.frame_idx: int = 0
        self.last_ground_req_ms: float = -1e9
        self.last_ground_sync_ms: Optional[float] = None

        # Learned CIE Lab appearance model (12x12 smoothed L1 histograms)
        self.fg_hist_la: Optional[np.ndarray] = None
        self.bg_hist_la: Optional[np.ndarray] = None
        self.fg_hist_lb: Optional[np.ndarray] = None
        self.bg_hist_lb: Optional[np.ndarray] = None
        self.fg_hist_ab: Optional[np.ndarray] = None
        self.bg_hist_ab: Optional[np.ndarray] = None
        self.ref_hist_lab: Optional[np.ndarray] = None
        self.ref_patch_lab: Optional[np.ndarray] = None
        self.ref_size: Optional[Tuple[int, int]] = None
        self.model_ready: bool = False
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=60, varThreshold=32, detectShadows=False)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))

        # Optical flow state
        self.prev_gray: Optional[np.ndarray] = None
        self.prev_pts: Optional[np.ndarray] = None

        self.prev_bbox: Optional[Tuple[int, int, int, int]] = None
        self.prev_centroid: Optional[Tuple[float, float]] = None
        self.velocity: Tuple[float, float] = (0.0, 0.0)
        self.ema_area: Optional[float] = None
        self.miss_streak: int = 0
        self.last_proposals: List[Tuple[int, int, int, int]] = []

        self.frame_history: Deque[Tuple[int, np.ndarray]] = deque(maxlen=history_len)

    def reset_to_discovery(self) -> None:
        self.model_ready = False
        self.fg_hist_la = None
        self.bg_hist_la = None
        self.fg_hist_ab = None
        self.bg_hist_ab = None
        self.ref_hist_lab = None
        self.ref_patch_lab = None
        self.ref_size = None
        self.prev_bbox = None
        self.prev_centroid = None
        self.prev_pts = None
        self.velocity = (0.0, 0.0)
        self.ema_area = None
        self.miss_streak = 0
        self.status = "REACQUIRING"

    def _to_norm_lab(self, bgr_img: np.ndarray) -> np.ndarray:
        """Convert BGR to CIE Lab with CLAHE applied to L to resist brightness/glare shifts."""
        lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2Lab)
        lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
        return lab

    def _compute_target_signature(self, lab_frame: np.ndarray, bbox: Tuple[int, int, int, int], mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        fh, fw = lab_frame.shape[:2]
        x, y, bw, bh = bbox
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(fw, x + bw), min(fh, y + bh)
        crop = lab_frame[y1:y2, x1:x2]
        patch = cv2.resize(crop, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
        # Weight chroma (a, b) higher than lightness (L) to tolerate glare/exposure shifts
        patch[:, :, 0] *= 0.45
        m_crop = mask[y1:y2, x1:x2] if mask is not None else None
        hist = cv2.calcHist([crop], [0, 1, 2], m_crop, [6, 10, 10], [0, 256, 0, 256, 0, 256])
        cv2.normalize(hist, hist, 1.0, 0.0, cv2.NORM_L1)
        return hist, patch

    def _verify_target_similarity(self, lab_frame: np.ndarray, bbox: Tuple[int, int, int, int], mask: Optional[np.ndarray] = None) -> float:
        if self.ref_hist_lab is None or self.ref_patch_lab is None:
            return 1.0
        fh, fw = lab_frame.shape[:2]
        x, y, bw, bh = bbox
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(fw, x + bw), min(fh, y + bh)
        if x2 <= x1 + 4 or y2 <= y1 + 4:
            return 0.0

        cand_hist, cand_patch = self._compute_target_signature(lab_frame, bbox, mask)
        # Bhattacharyya similarity (1 - distance): 1.0 = identical color/lightness distribution
        b_dist = cv2.compareHist(self.ref_hist_lab, cand_hist, cv2.HISTCMP_BHATTACHARYYA)
        hist_sim = max(0.0, 1.0 - float(b_dist))

        # 16x16 Lab normalized cosine similarity (preserves coarse spatial layout)
        a = cand_patch.reshape(-1) - np.mean(cand_patch)
        b = self.ref_patch_lab.reshape(-1) - np.mean(self.ref_patch_lab)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        patch_sim = max(0.0, float(np.dot(a, b) / denom)) if denom > 1e-6 else 0.0

        return 0.55 * hist_sim + 0.45 * patch_sim

    def _smooth_l1_hist(self, lab_img: np.ndarray, ch: List[int], mask: Optional[np.ndarray]) -> np.ndarray:
        hist = cv2.calcHist([lab_img], ch, mask, [12, 12], [0, 256, 0, 256]).astype(np.float32)
        hist = cv2.GaussianBlur(hist, (3, 3), 0.75)
        s = float(np.sum(hist))
        if s > 1e-6:
            hist /= s
        return hist

    def _update_bg_histograms(self, lab_frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> None:
        """Update background histograms online from the ring immediately outside the tracked box."""
        fh, fw = lab_frame.shape[:2]
        x, y, bw, bh = bbox
        ring = max(14, int(max(bw, bh) * 0.45))
        bx1 = max(0, x - ring)
        by1 = max(0, y - ring)
        bx2 = min(fw, x + bw + ring)
        by2 = min(fh, y + bh + ring)
        bg_mask = np.zeros((by2 - by1, bx2 - bx1), dtype=np.uint8)
        bg_mask.fill(255)
        ix1 = max(0, x - bx1 - 2)
        iy1 = max(0, y - by1 - 2)
        ix2 = min(bx2 - bx1, x + bw - bx1 + 2)
        iy2 = min(by2 - by1, y + bh - by1 + 2)
        bg_mask[iy1:iy2, ix1:ix2] = 0
        if cv2.countNonZero(bg_mask) < 40:
            return
        crop = lab_frame[by1:by2, bx1:bx2]
        cur_bg_la = self._smooth_l1_hist(crop, [0, 1], bg_mask)
        cur_bg_lb = self._smooth_l1_hist(crop, [0, 2], bg_mask)
        cur_bg_ab = self._smooth_l1_hist(crop, [1, 2], bg_mask)
        if self.bg_hist_la is not None:
            self.bg_hist_la = 0.90 * self.bg_hist_la + 0.10 * cur_bg_la
            self.bg_hist_lb = 0.90 * self.bg_hist_lb + 0.10 * cur_bg_lb
            self.bg_hist_ab = 0.90 * self.bg_hist_ab + 0.10 * cur_bg_ab
        else:
            self.bg_hist_la = cur_bg_la
            self.bg_hist_lb = cur_bg_lb
            self.bg_hist_ab = cur_bg_ab

    def _update_fg_histograms(self, lab_frame: np.ndarray, mask: np.ndarray) -> None:
        """Slowly adapt foreground histograms when tracking with high confidence to handle lighting/glare drift."""
        if cv2.countNonZero(mask) < 40:
            return
        cur_fg_la = self._smooth_l1_hist(lab_frame, [0, 1], mask)
        cur_fg_lb = self._smooth_l1_hist(lab_frame, [0, 2], mask)
        cur_fg_ab = self._smooth_l1_hist(lab_frame, [1, 2], mask)
        self.fg_hist_la = 0.98 * self.fg_hist_la + 0.02 * cur_fg_la
        self.fg_hist_lb = 0.98 * self.fg_hist_lb + 0.02 * cur_fg_lb
        self.fg_hist_ab = 0.98 * self.fg_hist_ab + 0.02 * cur_fg_ab

    def _init_with_grabcut(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Run mask-constrained GrabCut strictly inside `bbox` (preventing foreground/background
        inversion), learn smoothed L1 CIE Lab histograms, and return the initial binary mask.
        """
        fh, fw = frame.shape[:2]
        x, y, bw, bh = bbox
        pad = max(16, int(max(bw, bh) * 0.35))
        rx1 = max(0, x - pad)
        ry1 = max(0, y - pad)
        rx2 = min(fw, x + bw + pad)
        ry2 = min(fh, y + bh + pad)
        roi = frame[ry1:ry2, rx1:rx2]
        rh, rw = roi.shape[:2]

        max_dim = max(rw, rh)
        scale = min(1.0, 64.0 / max(1, max_dim))
        sw = max(12, int(round(rw * scale)))
        sh = max(12, int(round(rh * scale)))
        roi_small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else roi

        rect_x = max(1, min(sw - 3, int(round((x - rx1) * scale))))
        rect_y = max(1, min(sh - 3, int(round((y - ry1) * scale))))
        rect_w = max(4, min(sw - rect_x - 1, int(round(bw * scale))))
        rect_h = max(4, min(sh - rect_y - 1, int(round(bh * scale))))

        # Definite background outside box, probable FG inside box, definite FG at center 40%
        gc_mask = np.full((sh, sw), cv2.GC_BGD, dtype=np.uint8)
        gc_mask[rect_y:rect_y + rect_h, rect_x:rect_x + rect_w] = cv2.GC_PR_FGD
        cx1 = rect_x + max(1, int(rect_w * 0.25))
        cy1 = rect_y + max(1, int(rect_h * 0.25))
        cx2 = rect_x + max(cx1 - rect_x + 1, int(rect_w * 0.75))
        cy2 = rect_y + max(cy1 - rect_y + 1, int(rect_h * 0.75))
        gc_mask[cy1:cy2, cx1:cx2] = cv2.GC_FGD

        bgd_model = np.zeros((1, 65), dtype=np.float64)
        fgd_model = np.zeros((1, 65), dtype=np.float64)
        try:
            cv2.grabCut(
                roi_small,
                gc_mask,
                (rect_x, rect_y, rect_w, rect_h),
                bgd_model,
                fgd_model,
                2,
                cv2.GC_INIT_WITH_MASK,
            )
            fg_small = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        except cv2.error:
            fg_small = np.zeros((sh, sw), dtype=np.uint8)

        # Ensure GrabCut stays inside the grounded box
        box_clamp = np.zeros((sh, sw), dtype=np.uint8)
        box_clamp[rect_y:rect_y + rect_h, rect_x:rect_x + rect_w] = 255
        fg_small = cv2.bitwise_and(fg_small, box_clamp)

        if cv2.countNonZero(fg_small) < max(12, int(0.15 * rect_w * rect_h)):
            fg_small.fill(0)
            fg_small[cy1:cy2, cx1:cx2] = 255

        fg_roi = (
            cv2.resize(fg_small, (rw, rh), interpolation=cv2.INTER_NEAREST)
            if scale < 1.0
            else fg_small
        )
        fg_roi = clean_mask(fg_roi, min_area_px=max(15, self.min_area_px // 2))
        bg_roi = cv2.bitwise_not(fg_roi)
        # Keep bg_roi strictly outside the grounded box so foreground object rim never pollutes bg
        box_inner = np.zeros((rh, rw), dtype=np.uint8)
        box_inner[max(0, y - ry1):min(rh, y + bh - ry1), max(0, x - rx1):min(rw, x + bw - rx1)] = 255
        bg_roi = cv2.bitwise_and(bg_roi, cv2.bitwise_not(box_inner))
        if cv2.countNonZero(bg_roi) < 20:
            bg_roi = cv2.bitwise_not(fg_roi)

        lab_roi = self._to_norm_lab(roi)
        self.fg_hist_la = self._smooth_l1_hist(lab_roi, [0, 1], fg_roi)
        self.bg_hist_la = self._smooth_l1_hist(lab_roi, [0, 1], bg_roi)
        self.fg_hist_lb = self._smooth_l1_hist(lab_roi, [0, 2], fg_roi)
        self.bg_hist_lb = self._smooth_l1_hist(lab_roi, [0, 2], bg_roi)
        self.fg_hist_ab = self._smooth_l1_hist(lab_roi, [1, 2], fg_roi)
        self.bg_hist_ab = self._smooth_l1_hist(lab_roi, [1, 2], bg_roi)

        full_mask = np.zeros((fh, fw), dtype=np.uint8)
        full_mask[ry1:ry2, rx1:rx2] = fg_roi
        lab_full = self._to_norm_lab(frame)
        self.ref_hist_lab, self.ref_patch_lab = self._compute_target_signature(lab_full, bbox, full_mask)
        self.ref_size = (bw, bh)
        self.model_ready = True
        return full_mask

    def _segment_roi(
        self,
        frame: np.ndarray,
        roi_box: Tuple[int, int, int, int],
        pred_box: Optional[Tuple[int, int, int, int]] = None,
        prev_centroid: Optional[Tuple[float, float]] = None,
        lab_frame: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        fh, fw = frame.shape[:2]
        if not self.model_ready:
            return np.zeros((fh, fw), dtype=np.uint8)

        rx, ry, rw, rh = roi_box
        rx1 = max(0, rx)
        ry1 = max(0, ry)
        rx2 = min(fw, rx + rw)
        ry2 = min(fh, ry + rh)
        if rx2 <= rx1 or ry2 <= ry1:
            return np.zeros((fh, fw), dtype=np.uint8)

        lab = lab_frame[ry1:ry2, rx1:rx2] if lab_frame is not None else self._to_norm_lab(frame[ry1:ry2, rx1:rx2])
        lab_f = lab.astype(np.float32)

        def _post(ch: List[int], fg_h: np.ndarray, bg_h: np.ndarray) -> np.ndarray:
            fg_p = cv2.calcBackProject([lab_f], ch, fg_h, [0, 256, 0, 256], 1.0)
            bg_p = cv2.calcBackProject([lab_f], ch, bg_h, [0, 256, 0, 256], 1.0)
            return fg_p / (fg_p + bg_p + 1e-3)

        post = (
            0.25 * _post([0, 1], self.fg_hist_la, self.bg_hist_la)
            + 0.25 * _post([0, 2], self.fg_hist_lb, self.bg_hist_lb)
            + 0.50 * _post([1, 2], self.fg_hist_ab, self.bg_hist_ab)
        )

        # Soft spatial prior + hard clamp to 1.25x predicted box prevents background capture
        if pred_box is not None:
            px, py, pw, ph = pred_box
            cx = (px + pw * 0.5) - rx1
            cy = (py + ph * 0.5) - ry1
            sx = max(8.0, pw * 0.55)
            sy = max(8.0, ph * 0.55)
            yy, xx = np.ogrid[:(ry2 - ry1), :(rx2 - rx1)]
            spatial = np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2)).astype(np.float32)
            inside = ((np.abs(xx - cx) <= pw * 0.65) & (np.abs(yy - cy) <= ph * 0.65)).astype(np.float32)
            post = post * (0.20 + 0.80 * spatial) * inside

        score = np.clip(post * 255.0, 0, 255).astype(np.uint8)
        blurred = cv2.GaussianBlur(score, (5, 5), 0)
        _, raw_roi_mask = cv2.threshold(blurred, 118, 255, cv2.THRESH_BINARY)

        local_prev = (prev_centroid[0] - rx1, prev_centroid[1] - ry1) if prev_centroid else None
        clean_roi = clean_mask(raw_roi_mask, min_area_px=self.min_area_px, prev_centroid=local_prev)

        full_mask = np.zeros((fh, fw), dtype=np.uint8)
        full_mask[ry1:ry2, rx1:rx2] = clean_roi
        return full_mask

    def _sample_flow_points(self, gray: np.ndarray, mask: np.ndarray) -> Optional[np.ndarray]:
        return cv2.goodFeaturesToTrack(
            gray,
            maxCorners=45,
            qualityLevel=0.04,
            minDistance=4,
            mask=mask,
        )

    def _predict_flow_shift(self, gray: np.ndarray) -> Tuple[float, float, int]:
        if self.prev_gray is None or self.prev_pts is None or len(self.prev_pts) < 3:
            return (self.velocity[0], self.velocity[1], 0)
        next_pts, st, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray,
            gray,
            self.prev_pts,
            None,
            winSize=(15, 15),
            maxLevel=2,
        )
        if next_pts is None or st is None:
            return (self.velocity[0], self.velocity[1], 0)

        # Forward-backward consistency check rejects background/occlusion outliers
        back_pts, st_back, _ = cv2.calcOpticalFlowPyrLK(
            gray,
            self.prev_gray,
            next_pts,
            None,
            winSize=(15, 15),
            maxLevel=2,
        )
        if back_pts is None or st_back is None:
            return (self.velocity[0], self.velocity[1], 0)

        p0 = self.prev_pts.reshape(-1, 2)
        p1 = next_pts.reshape(-1, 2)
        p0_back = back_pts.reshape(-1, 2)
        fb_err = np.linalg.norm(p0 - p0_back, axis=1)
        good = (st.flatten() == 1) & (st_back.flatten() == 1) & (fb_err < 2.0)

        if int(np.sum(good)) < 3:
            return (self.velocity[0], self.velocity[1], 0)

        deltas = p1[good] - p0[good]
        return (float(np.median(deltas[:, 0])), float(np.median(deltas[:, 1])), int(np.sum(good)))

    def _catch_up_from_grounding(self, req_frame_idx: int, bbox: Tuple[int, int, int, int]) -> None:
        history_list = list(self.frame_history)
        start_pos = None
        for idx, (f_idx, _) in enumerate(history_list):
            if f_idx == req_frame_idx:
                start_pos = idx
                break

        if start_pos is None:
            if history_list:
                _, last_frame = history_list[-1]
                fh, fw = last_frame.shape[:2]
                init_mask = self._init_with_grabcut(last_frame, bbox)
                geom = extract_mask_geometry(init_mask, fw, fh)
                self.prev_bbox = tuple(geom["bbox"]) if geom["bbox"] else bbox
                self.prev_centroid = tuple(geom["centroid_px"]) if geom["centroid_px"] else (bbox[0] + bbox[2] * 0.5, bbox[1] + bbox[3] * 0.5)
                gray = cv2.cvtColor(last_frame, cv2.COLOR_BGR2GRAY)
                self.prev_gray = gray
                self.prev_pts = self._sample_flow_points(gray, init_mask)
            return

        _, req_frame = history_list[start_pos]
        fh, fw = req_frame.shape[:2]
        init_mask = self._init_with_grabcut(req_frame, bbox)
        geom = extract_mask_geometry(init_mask, fw, fh)
        cur_bbox = tuple(geom["bbox"]) if geom["bbox"] else bbox
        cur_centroid = tuple(geom["centroid_px"]) if geom["centroid_px"] else (bbox[0] + bbox[2] * 0.5, bbox[1] + bbox[3] * 0.5)
        cur_gray = cv2.cvtColor(req_frame, cv2.COLOR_BGR2GRAY)
        cur_pts = self._sample_flow_points(cur_gray, init_mask)
        cur_vel = (0.0, 0.0)

        for _, later_frame in history_list[start_pos + 1:]:
            later_gray = cv2.cvtColor(later_frame, cv2.COLOR_BGR2GRAY)
            self.prev_gray = cur_gray
            self.prev_pts = cur_pts
            dx, dy, _ = self._predict_flow_shift(later_gray)
            pred_box = (
                int(round(cur_bbox[0] + dx)),
                int(round(cur_bbox[1] + dy)),
                cur_bbox[2],
                cur_bbox[3],
            )
            pad_x = max(18, int(cur_bbox[2] * 0.35))
            pad_y = max(18, int(cur_bbox[3] * 0.35))
            roi = (pred_box[0] - pad_x, pred_box[1] - pad_y, pred_box[2] + 2 * pad_x, pred_box[3] + 2 * pad_y)
            mask = self._segment_roi(later_frame, roi, pred_box, (cur_centroid[0] + dx, cur_centroid[1] + dy))
            later_geom = extract_mask_geometry(mask, fw, fh)
            if later_geom["area_px"] >= self.min_area_px and later_geom["bbox"] is not None:
                new_c = tuple(later_geom["centroid_px"])
                cur_vel = (new_c[0] - cur_centroid[0], new_c[1] - cur_centroid[1])
                cur_bbox = tuple(later_geom["bbox"])
                cur_centroid = new_c
                cur_pts = self._sample_flow_points(later_gray, mask)
            cur_gray = later_gray

        self.prev_gray = cur_gray
        self.prev_pts = cur_pts
        self.prev_bbox = cur_bbox
        self.prev_centroid = cur_centroid
        self.velocity = cur_vel
        self.ema_area = float(cur_bbox[2] * cur_bbox[3]) * 0.6
        self.miss_streak = 0
        self.status = "TRACKING"

    def _reacquire_from_proposals(self, frame: np.ndarray, lab_frame: np.ndarray) -> Optional[Tuple[Tuple[int, int, int, int], np.ndarray]]:
        """When LOST in manual ROI mode, search object proposals ONLY for the locked target."""
        proposals = detect_object_proposals(frame)
        self.last_proposals = proposals
        best_sim = 0.0
        best_cand = None
        fh, fw = frame.shape[:2]

        for p_box in proposals:
            if self.ref_size is not None:
                rw, rh = self.ref_size
                ratio_w = p_box[2] / max(1, rw)
                ratio_h = p_box[3] / max(1, rh)
                if ratio_w < 0.45 or ratio_w > 2.2 or ratio_h < 0.45 or ratio_h > 2.2:
                    continue
            pad = 10
            roi = (p_box[0] - pad, p_box[1] - pad, p_box[2] + 2 * pad, p_box[3] + 2 * pad)
            mask = self._segment_roi(frame, roi, p_box, None, lab_frame=lab_frame)
            geom = extract_mask_geometry(mask, fw, fh)
            if geom["area_px"] < self.min_area_px or geom["bbox"] is None:
                continue
            sim = self._verify_target_similarity(lab_frame, tuple(geom["bbox"]), mask)
            if sim > best_sim:
                best_sim = sim
                best_cand = (tuple(geom["bbox"]), mask)

        if best_cand is not None and best_sim >= 0.62:
            return best_cand
        return None

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp_ms: float,
        description: str,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        fh, fw = frame.shape[:2]
        cur_idx = self.frame_idx
        self.frame_idx += 1
        self.frame_history.append((cur_idx, frame))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 1. Poll completed async grounding without blocking
        completed = self.async_grounder.poll_result()
        if completed is not None:
            req_idx, _, g_res = completed
            self.last_ground_sync_ms = timestamp_ms
            if g_res.found and g_res.bbox is not None:
                self._catch_up_from_grounding(req_idx, g_res.bbox)
            elif self.status != "TRACKING":
                self.status = "LOST"
                self.prev_bbox = None
                self.prev_centroid = None
                self.prev_pts = None

        # 2. Trigger async grounding if needed (skip in manual ROI mode)
        if not self.manual_roi_mode:
            need_ground = (
                not self.model_ready
                or self.status in ("LOST", "REACQUIRING")
                or (timestamp_ms - self.last_ground_req_ms >= self.reground_interval_ms)
            )
            if need_ground and not self.async_grounder.is_busy():
                if timestamp_ms - self.last_ground_req_ms >= 250.0 or self.last_ground_req_ms < 0:
                    self.async_grounder.submit(frame, description, cur_idx, timestamp_ms)
                    self.last_ground_req_ms = timestamp_ms
        elif not self.model_ready:
            # In manual ROI mode before user selects, propose foreground/moving objects in the scene
            fg_motion = self.bg_subtractor.apply(frame, learningRate=0.02)
            if self.frame_idx > 10:
                self.last_proposals = detect_object_proposals(frame, motion_mask=fg_motion)
            else:
                self.last_proposals = detect_object_proposals(frame)

        # 3. Fast local tracking: FB optical flow + online BG-updated Lab posterior + target lock verification
        mask = np.zeros((fh, fw), dtype=np.uint8)
        if self.model_ready and self.prev_bbox is not None:
            lab_frame = self._to_norm_lab(frame)
            if self.manual_roi_mode and self.status == "LOST":
                reacq = self._reacquire_from_proposals(frame, lab_frame)
                if reacq is not None:
                    r_box, r_mask = reacq
                    r_geom = extract_mask_geometry(r_mask, fw, fh)
                    mask = r_mask
                    self.prev_bbox = r_box
                    self.prev_centroid = tuple(r_geom["centroid_px"])
                    self.velocity = (0.0, 0.0)
                    self.prev_pts = self._sample_flow_points(gray, mask)
                    self.miss_streak = 0
                    self.status = "TRACKING"
            else:
                dx, dy, flow_n = self._predict_flow_shift(gray)
                px, py, pw, ph = self.prev_bbox
                pred_x = int(round(px + dx))
                pred_y = int(round(py + dy))
                pred_box = (pred_x, pred_y, pw, ph)
                pred_c = (
                    (self.prev_centroid[0] + dx, self.prev_centroid[1] + dy)
                    if self.prev_centroid
                    else None
                )
                pad_x = max(14, int(pw * 0.30))
                pad_y = max(14, int(ph * 0.30))
                roi = (pred_x - pad_x, pred_y - pad_y, pw + 2 * pad_x, ph + 2 * pad_y)
                cand_mask = self._segment_roi(frame, roi, pred_box, pred_c, lab_frame=lab_frame)
                cand_geom = extract_mask_geometry(cand_mask, fw, fh)

                valid = cand_geom["area_px"] >= self.min_area_px and cand_geom["centroid_px"] is not None
                if valid and self.prev_centroid is not None:
                    jump = math.hypot(
                        cand_geom["centroid_px"][0] - self.prev_centroid[0],
                        cand_geom["centroid_px"][1] - self.prev_centroid[1],
                    )
                    if jump > math.hypot(fw, fh) * self.max_jump_frac:
                        valid = False
                if valid and cand_geom["bbox"] is not None:
                    if not _candidate_matches_prediction(tuple(cand_geom["bbox"]), pred_box):
                        valid = False
                if valid and self.ema_area is not None:
                    if cand_geom["area_px"] < 0.20 * self.ema_area or cand_geom["area_px"] > 3.2 * self.ema_area:
                        valid = False
                sim = 1.0
                if valid and cand_geom["bbox"] is not None:
                    sim = self._verify_target_similarity(lab_frame, tuple(cand_geom["bbox"]), cand_mask)
                    # Reject drift onto false background/shirt/face lookalikes
                    if sim < 0.45 and flow_n < 4:
                        valid = False
                    elif sim < 0.32:
                        valid = False

                if valid:
                    mask = cand_mask
                    new_c = tuple(cand_geom["centroid_px"])
                    if self.prev_centroid is not None:
                        self.velocity = (
                            0.5 * dx + 0.5 * (new_c[0] - self.prev_centroid[0]),
                            0.5 * dy + 0.5 * (new_c[1] - self.prev_centroid[1]),
                        )
                    self.prev_centroid = new_c
                    self.prev_bbox = tuple(cand_geom["bbox"])
                    self.ema_area = (
                        cand_geom["area_px"]
                        if self.ema_area is None
                        else 0.8 * self.ema_area + 0.2 * cand_geom["area_px"]
                    )
                    if sim >= 0.72 and flow_n >= 8:
                        self._update_bg_histograms(lab_frame, self.prev_bbox)
                        self._update_fg_histograms(lab_frame, mask)
                    self.prev_pts = self._sample_flow_points(gray, mask)
                    self.miss_streak = 0
                    self.status = "TRACKING"
                else:
                    self.miss_streak += 1
                    self.prev_pts = None
                    if self.miss_streak >= 2:
                        self.status = "LOST"
                        self.velocity = (0.0, 0.0)
                    else:
                        self.status = "REACQUIRING"

        self.prev_gray = gray

        geom = extract_mask_geometry(mask, fw, fh)
        if self.status == "LOST":
            mask.fill(0)
            geom = extract_mask_geometry(mask, fw, fh)

        dt_s = max(1e-6, time.perf_counter() - t0)
        fps_instant = round(1.0 / dt_s, 2)
        vlm_sync_age_ms = (
            round(timestamp_ms - self.last_ground_sync_ms, 2)
            if self.last_ground_sync_ms is not None
            else None
        )

        return {
            "frame_idx": cur_idx,
            "timestamp_ms": round(timestamp_ms, 2),
            "status": self.status,
            "centroid_px": geom["centroid_px"],
            "centroid_norm": geom["centroid_norm"],
            "bbox": geom["bbox"],
            "orientation_deg": geom["orientation_deg"],
            "area_px": geom["area_px"],
            "area_pct": geom["area_pct"],
            "displacement_px": [round(self.velocity[0], 2), round(self.velocity[1], 2)],
            "velocity_px_per_frame": [round(self.velocity[0], 2), round(self.velocity[1], 2)],
            "fps_instant": fps_instant,
            "vlm_sync_age_ms": vlm_sync_age_ms,
            "mask": mask,
            "obb_points": geom["obb_points"],
            "proposals": self.last_proposals if not self.model_ready else [],
        }
