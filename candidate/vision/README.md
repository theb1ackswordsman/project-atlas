# Level 3 — Live Prompt-Driven Object Segmentation & Localization

Hybrid async-VLM + high-FPS OpenCV pipeline under `candidate/vision/`.

## Setup
```bash
py -m pip install -r candidate/vision/requirements.txt
```

## Live API Configuration
Set environment variables (see `.env.example`, never commit real keys):
- `VISION_API_URL` (OpenAI-compatible `/v1/chat/completions` or Gemini `:generateContent`)
- `VISION_API_KEY`
- `VISION_MODEL`
- Optional: `VISION_API_PROVIDER` (`auto` | `openai` | `gemini`), `VISION_BOX_FORMAT` (`auto` | `xywh_px` | `xyxy_px` | `xywh_norm` | `xyxy_norm` | `xy_1000` | `yx_1000`)

The runner also reads `candidate/vision/.env` automatically. Exported shell variables take precedence.

## Run
```bash
# Complete video file (uses live API if VISION_API_URL & VISION_API_KEY are set, else --mock)
py candidate/vision/runner.py --video path/to/video.mp4 --prompt "the red coffee mug"

# Live stream (webcam index 0 with multi-object discovery & click/key selection)
py candidate/vision/runner.py --live 0 --prompt "held object" --show
py candidate/vision/runner.py --live path/to/frames/ --prompt "the red box" --mock

# HTTP/RTSP stream accepted by OpenCV (when supported by the installed build)
py candidate/vision/runner.py --live "http://camera.example/video" --prompt "the person" --show
```

Outputs are written to `candidate/vision/out/tracks.jsonl` and `candidate/vision/out/annotated.mp4`.

## Test & Benchmark
```bash
py candidate/vision/test_and_benchmark.py
```
