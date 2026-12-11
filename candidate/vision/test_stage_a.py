"""
Stage (a) verification: MockGrounder, box format normalization, mask cleaning,
and synthetic rotated-shape geometry test.
"""

import math
import numpy as np
import cv2

from grounder import MockGrounder, normalize_bbox
from segmenter_tracker import (
    _candidate_matches_prediction,
    clean_mask,
    extract_mask_geometry,
)


def test_box_normalization():
    # Gemini [ymin, xmin, ymax, xmax] in 0-1000 on 640x480
    assert normalize_bbox([250, 100, 750, 600], 640, 480, "yx_1000") == (64, 120, 320, 240)
    # Normalized [x1, y1, x2, y2]
    assert normalize_bbox([0.1, 0.2, 0.6, 0.7], 640, 480, "auto") == (64, 96, 320, 240)
    # Pixel [x, y, w, h]
    assert normalize_bbox([10, 20, 100, 50], 640, 480, "xywh_px") == (10, 20, 100, 50)
    print("[PASS] test_box_normalization")


def test_rotated_shape_geometry():
    w, h = 640, 480
    true_cx, true_cy = 310.0, 230.0
    rect_w, rect_h = 140.0, 50.0
    true_angle_deg = 32.0

    # Draw rotated rectangle onto clean synthetic mask + noisy BGR image
    mask_raw = np.zeros((h, w), dtype=np.uint8)
    box = cv2.boxPoints(((true_cx, true_cy), (rect_w, rect_h), true_angle_deg))
    cv2.fillPoly(mask_raw, [np.int32(np.round(box))], 255)

    # Inject salt-and-pepper noise speckles to verify morphological cleaning
    rng = np.random.default_rng(42)
    noise_y = rng.integers(0, h, size=80)
    noise_x = rng.integers(0, w, size=80)
    mask_noisy = mask_raw.copy()
    mask_noisy[noise_y, noise_x] = 255

    cleaned = clean_mask(mask_noisy, min_area_px=30)
    geom = extract_mask_geometry(cleaned, w, h)

    err_cx = abs(geom["centroid_px"][0] - true_cx)
    err_cy = abs(geom["centroid_px"][1] - true_cy)
    true_area = rect_w * rect_h
    rel_area_err = abs(geom["area_px"] - true_area) / true_area
    # Angle mod 180 check
    ang_diff = abs(((geom["orientation_deg"] - true_angle_deg + 90) % 180) - 90)

    print(
        f"Rotated shape: centroid_err=({err_cx:.2f}, {err_cy:.2f})px | "
        f"area={geom['area_px']} (true={true_area:.0f}, rel_err={rel_area_err:.3f}) | "
        f"angle={geom['orientation_deg']:.2f}deg (true={true_angle_deg:.2f}deg, err={ang_diff:.2f}deg)"
    )
    assert err_cx < 1.5 and err_cy < 1.5
    assert rel_area_err < 0.03
    assert ang_diff < 1.5
    print("[PASS] test_rotated_shape_geometry")


def test_mock_grounder():
    w, h = 640, 480
    frame = np.full((h, w, 3), 230, dtype=np.uint8)
    cv2.rectangle(frame, (120, 150), (220, 270), (20, 20, 220), -1)  # BGR red box
    grounder = MockGrounder()
    res = grounder.ground(frame, "the red coffee mug near the left edge")
    assert res.found and res.bbox is not None
    x, y, bw, bh = res.bbox
    assert abs(x - 120) <= 3 and abs(y - 150) <= 3 and abs(bw - 100) <= 5 and abs(bh - 120) <= 5

    empty = np.full((h, w, 3), 230, dtype=np.uint8)
    res_empty = grounder.ground(empty, "the red coffee mug")
    assert not res_empty.found and res_empty.bbox is None
    print("[PASS] test_mock_grounder")


def test_prediction_guard_rejects_nearby_lookalike():
    predicted = (100, 100, 60, 40)
    glare_shrunk_target = (110, 106, 36, 26)
    nearby_lookalike = (150, 100, 60, 40)
    assert _candidate_matches_prediction(glare_shrunk_target, predicted)
    assert not _candidate_matches_prediction(nearby_lookalike, predicted)
    print("[PASS] test_prediction_guard_rejects_nearby_lookalike")


if __name__ == "__main__":
    test_box_normalization()
    test_rotated_shape_geometry()
    test_mock_grounder()
    test_prediction_guard_rejects_nearby_lookalike()
