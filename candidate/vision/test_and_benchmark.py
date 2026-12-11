"""
Comprehensive verification and CPU FPS benchmark for Level 3:
  a. Synthetic rotated-shape mask geometry test
  b. Dual input modes (--video and --live frame_dir) sharing process_frame()
  c. State transitions: TRACKING -> LOST (area_px=0) -> REACQUIRING -> TRACKING
  d. tracks.jsonl, annotated.mp4, and sustained CPU FPS benchmark (avg & p95 latency)
  e. Async API adapter: env vars, non-blocking loop, "not found", catch-up, box formats
"""

import json
import os
import subprocess
import sys
import tempfile
import time
import cv2
import numpy as np

from grounder import AsyncGrounderWorker, MockGrounder, VisionGrounder
from runner import run_pipeline
from segmenter_tracker import SegmenterTracker, clean_mask, extract_mask_geometry


def make_scene_frame(w: int, h: int, red_pos: tuple | None, angle_deg: float = 15.0) -> np.ndarray:
    frame = np.full((h, w, 3), 215, dtype=np.uint8)
    # Static blue & green distractor shapes
    cv2.rectangle(frame, (40, 40), (110, 110), (200, 60, 40), -1)
    cv2.circle(frame, (540, 380), 38, (40, 170, 50), -1)
    if red_pos is not None:
        cx, cy = red_pos
        box = cv2.boxPoints(((float(cx), float(cy)), (90.0, 55.0), angle_deg))
        cv2.fillPoly(frame, [np.int32(np.round(box))], (25, 25, 220))
    return frame


def test_rotated_shape():
    w, h = 640, 480
    mask = np.zeros((h, w), dtype=np.uint8)
    box = cv2.boxPoints(((310.0, 230.0), (140.0, 50.0), 32.0))
    cv2.fillPoly(mask, [np.int32(np.round(box))], 255)
    cleaned = clean_mask(mask, min_area_px=30)
    geom = extract_mask_geometry(cleaned, w, h)
    assert abs(geom["centroid_px"][0] - 310.0) < 1.5
    assert abs(geom["centroid_px"][1] - 230.0) < 1.5
    assert abs(((geom["orientation_deg"] - 32.0 + 90) % 180) - 90) < 1.5
    print("[PASS] Stage (a): synthetic rotated-shape geometry")


def test_video_and_live_with_state_transitions():
    out_dir = os.path.join(os.path.dirname(__file__), "out")
    os.makedirs(out_dir, exist_ok=True)
    sample_vid = os.path.join(out_dir, "sample_input.mp4")

    w, h = 640, 480
    writer = cv2.VideoWriter(sample_vid, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
    frames_seq = []
    # 0..24: moving red object (TRACKING)
    for i in range(25):
        f = make_scene_frame(w, h, (160 + i * 8, 180 + i * 3), angle_deg=10.0 + i * 1.5)
        frames_seq.append(f)
        writer.write(f)
    # 25..44: absent (LOST)
    for i in range(20):
        f = make_scene_frame(w, h, None)
        frames_seq.append(f)
        writer.write(f)
    # 45..74: re-enters at new position (REACQUIRING -> TRACKING)
    for i in range(30):
        f = make_scene_frame(w, h, (420 - i * 4, 290 - i * 2), angle_deg=-25.0)
        frames_seq.append(f)
        writer.write(f)
    writer.release()

    # Run via CLI --video
    runner_py = os.path.join(os.path.dirname(__file__), "runner.py")
    subprocess.run(
        [sys.executable, runner_py, "--video", sample_vid, "--prompt", "the red target box", "--out-dir", out_dir, "--mock"],
        check=True,
    )
    tracks_path = os.path.join(out_dir, "tracks.jsonl")
    annotated_path = os.path.join(out_dir, "annotated.mp4")
    assert os.path.exists(tracks_path) and os.path.getsize(tracks_path) > 0
    assert os.path.exists(annotated_path) and os.path.getsize(annotated_path) > 0

    with open(tracks_path, "r", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    assert len(rows) == 75
    required_fields = {
        "frame_idx", "timestamp_ms", "status", "centroid_px", "centroid_norm",
        "bbox", "orientation_deg", "area_px", "area_pct", "displacement_px",
        "velocity_px_per_frame", "fps_instant", "vlm_sync_age_ms",
    }
    assert all(required_fields.issubset(row) for row in rows)
    early_statuses = {r["status"] for r in rows[5:25]}
    absent_rows = rows[28:45]
    reacq_statuses = {r["status"] for r in rows[50:75]}
    assert "TRACKING" in early_statuses
    assert all(r["status"] in ("LOST", "REACQUIRING") and r["area_px"] == 0 for r in absent_rows), "Must not hallucinate mask when absent"
    assert any(r["status"] == "LOST" for r in absent_rows)
    assert "TRACKING" in reacq_statuses
    print("[PASS] Stage (b,c,d): --video CLI produced tracks.jsonl & annotated.mp4 with TRACKING -> LOST -> REACQUIRING -> TRACKING")

    # Run via CLI --live (frame directory) sharing process_frame()
    with tempfile.TemporaryDirectory() as tmp_dir:
        for idx, f in enumerate(frames_seq[:15]):
            cv2.imwrite(os.path.join(tmp_dir, f"frame_{idx:04d}.png"), f)
        live_out = os.path.join(tmp_dir, "out")
        subprocess.run(
            [sys.executable, runner_py, "--live", tmp_dir, "--prompt", "the red target box", "--out-dir", live_out, "--mock"],
            check=True,
        )
        assert os.path.exists(os.path.join(live_out, "tracks.jsonl"))
    print("[PASS] Stage (b): --live frame_dir CLI verified")


def test_async_adapter_and_catchup():
    # 1. Env var config + box formats + "not found"
    os.environ["VISION_API_URL"] = "https://example.invalid/v1/chat/completions"
    os.environ["VISION_API_KEY"] = "test-key"
    os.environ["VISION_MODEL"] = "test-vlm"
    vg = VisionGrounder()
    assert vg.is_configured()

    r_gemini = vg.parse_provider_payload('{"found": true, "box_2d": [250, 100, 750, 600], "confidence": 0.92}', 640, 480)
    assert r_gemini.found and r_gemini.bbox == (64, 120, 320, 240)

    r_xy = vg.parse_provider_payload('{"found": true, "bbox": [100, 250, 600, 750], "box_format": "xy_1000"}', 640, 480)
    assert r_xy.found and r_xy.bbox == (64, 240 * 0 + 120, 320, 240)

    r_px = vg.parse_provider_payload('{"found": true, "bbox": [50, 60, 100, 80], "box_format": "xywh_px"}', 640, 480)
    assert r_px.found and r_px.bbox == (50, 60, 100, 80)

    r_missing = vg.parse_provider_payload('{"found": false, "bbox": null, "label": "not found"}', 640, 480)
    assert not r_missing.found and r_missing.bbox is None

    # 2. Non-blocking loop + catch-up from request frame with 120 ms simulated VLM delay
    tracker = SegmenterTracker(AsyncGrounderWorker(MockGrounder(latency_s=0.12)))
    frame_times_ms = []
    tracked_after_catchup = False
    for i in range(18):
        f = make_scene_frame(640, 480, (150 + i * 10, 220))
        t0 = time.perf_counter()
        res = tracker.process_frame(f, i * 33.3, "the red target box")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        frame_times_ms.append(dt_ms)
        if res["status"] == "TRACKING":
            tracked_after_catchup = True
        time.sleep(0.02)  # allow background worker to finish by ~frame 6

    max_dt = max(frame_times_ms)
    med_dt = float(np.median(frame_times_ms))
    assert med_dt < 40.0, f"Frame loop too slow! median={med_dt:.2f}ms"
    assert tracked_after_catchup, "Tracker failed to catch up after async grounding"
    print(f"[PASS] Stage (e): async non-blocking (median={med_dt:.2f}ms, max_catchup={max_dt:.2f}ms) + catch-up + box formats")


def test_watch_tracking_under_glare():
    def make_frame(watch_x: int, glare: bool) -> np.ndarray:
        frame = np.full((480, 640, 3), 205, dtype=np.uint8)
        cv2.ellipse(frame, (340, 240), (155, 62), 0, 0, 360, (130, 165, 190), -1)
        cv2.rectangle(frame, (watch_x - 28, 220), (watch_x + 28, 260), (18, 20, 24), -1)
        cv2.rectangle(frame, (watch_x - 38, 233), (watch_x - 28, 247), (30, 32, 35), -1)
        cv2.rectangle(frame, (watch_x + 28, 233), (watch_x + 38, 247), (30, 32, 35), -1)
        cv2.rectangle(frame, (420, 220), (476, 260), (22, 23, 26), -1)
        if glare:
            cv2.ellipse(frame, (watch_x, 230), (15, 8), -25, 0, 360, (245, 245, 245), -1)
        return frame

    tracker = SegmenterTracker(
        AsyncGrounderWorker(MockGrounder()),
        reground_interval_ms=1e9,
    )
    tracker.manual_roi_mode = True
    tracker.process_frame(make_frame(290, False), 0.0, "black watch")
    tracker._catch_up_from_grounding(0, (252, 210, 76, 60))

    centroid_errors = []
    for idx in range(1, 22):
        target_x = 290 + idx * 4
        result = tracker.process_frame(
            make_frame(target_x, idx >= 4),
            idx * 33.3,
            "black watch",
        )
        if result["centroid_px"] is not None:
            centroid_errors.append(abs(result["centroid_px"][0] - target_x))

    assert len(centroid_errors) == 21
    assert max(centroid_errors) < 8.0
    print("[PASS] Glare sequence kept the selected watch locked")


def run_fps_benchmark():
    w, h = 640, 480
    frames = [(make_scene_frame(w, h, (160 + (i % 60) * 5, 220)), i * 33.3) for i in range(120)]
    tracker = SegmenterTracker(AsyncGrounderWorker(MockGrounder(latency_s=0.0)))
    # Warmup first 5 frames so grounding is locked
    for f, ts in frames[:5]:
        tracker.process_frame(f, ts, "the red target box")

    latencies = []
    for f, ts in frames[5:]:
        t0 = time.perf_counter()
        tracker.process_frame(f, ts, "the red target box")
        latencies.append((time.perf_counter() - t0) * 1000.0)

    avg_ms = float(np.mean(latencies))
    p95_ms = float(np.percentile(latencies, 95))
    fps = 1000.0 / avg_ms
    print(f"[BENCHMARK] 640x480 CPU: avg={avg_ms:.2f} ms ({fps:.1f} FPS) | p95={p95_ms:.2f} ms")
    assert fps >= 15.0, f"FPS {fps:.1f} below 15 FPS target"
    print("[PASS] Stage (d): CPU FPS benchmark >= 15 FPS")


if __name__ == "__main__":
    test_rotated_shape()
    test_video_and_live_with_state_transitions()
    test_async_adapter_and_catchup()
    test_watch_tracking_under_glare()
    run_fps_benchmark()
