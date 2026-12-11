# Level 3 Engineering Questionnaire Answers

1. **Hybrid Architecture & Sampling Rate**:
   Semantic plain-English grounding runs asynchronously in a background `AsyncGrounderWorker` thread (`candidate/vision/grounder.py`), while `SegmenterTracker.process_frame` never blocks and tracks locally using CIE Lab appearance models and optical flow. Candidates are constrained around the motion-predicted box, and foreground/background models only adapt when similarity and flow confidence are high. Verified on `640×480` CPU-only synthetic frames: **42.6 FPS** (`avg=23.48 ms`, `p95=34.59 ms`) for the sustained pure benchmark, and **45.94 FPS** (`avg=21.766 ms`, `p95=40.747 ms`) end-to-end for the 75-frame video test with JSON/overlay output.

2. **Mask Image Processing**:
   Each ROI mask is denoised with `3×3` morphological opening and `5×5` closing, followed by 8-connected component selection (`clean_mask`) weighted toward `prev_centroid`. Centroid, tight `bbox`, `area_px`, `area_pct`, and principal-axis `orientation_deg` (`0.5 * atan2(2*mu11, mu20 - mu02)`) are computed directly from `cv2.moments` on the cleaned mask. It was verified on a synthetic 32°-rotated rectangle with `centroid_err=(0.03, 0.02)px`, `angle_err=0.23°`, and `rel_area_err=0.023`.

3. **Failure & Re-Acquisition Handling**:
   `SegmenterTracker` rejects masks below `min_area_px`, outside `20%`–`320%` of EMA area, too far from the motion-predicted box, or jumping beyond `25%` of the frame diagonal. It transitions `TRACKING -> REACQUIRING -> LOST` after 2 missed frames and zeros the mask (`area_px=0`) when `LOST`. During re-acquisition, the background grounder rechecks the target and `_catch_up_from_grounding` propagates the grounded box forward through the buffered frame history.

4. **Live API Readiness**:
   Set `VISION_API_URL`, `VISION_API_KEY`, and `VISION_MODEL` (plus optional `VISION_API_PROVIDER` and `VISION_BOX_FORMAT` as shown in `candidate/vision/.env.example`), then run `py candidate/vision/runner.py --video <file> --prompt "<description>"` or `--live <cam|dir>`. An edge case that could still challenge the pipeline is a target whose HSV hue/saturation closely matches the background under rapid lighting shifts, where periodic VLM re-grounding (`reground_interval_ms`) is needed to refresh the histogram.
