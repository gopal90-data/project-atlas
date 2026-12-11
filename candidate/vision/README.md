# Level 3 — Live Prompt-Driven Object Segmentation & Localization

## Architecture
- `grounder.py` (`VisionGrounder`): Non-blocking background thread adapter supporting OpenAI-compatible `/chat/completions`, Gemini REST `generateContent`, and an offline `--mock` color/saliency mode.
- `segmenter_tracker.py` (`SegmenterTracker`): Fast CPU local segmentation (Lab chromaticity distance + HSV backprojection + velocity-predicted ROI), morphological open/close + connected-component cleaning (`clean_binary_mask`), and moment-based geometry extraction (`extract_mask_geometry`).
- `runner.py`: Unified CLI supporting `--video <file>` and `--live <camera_index | frame_dir>`, writing `out/tracks.jsonl` and `out/annotated.mp4`.
- `verify_and_benchmark.py`: Unit test for rotated-mask geometry, end-to-end `TRACKING -> LOST -> TRACKING` video test, and sustained CPU FPS benchmark.

## Quick Setup & Run
```bash
pip install -r candidate/vision/requirements.txt
cp candidate/vision/.env.example .env   # Fill VISION_API_URL, VISION_API_KEY, VISION_MODEL

# Offline verification & FPS benchmark (no API key required):
python3 candidate/vision/verify_and_benchmark.py

# Run on a video file:
python3 candidate/vision/runner.py --prompt "the red coffee mug" --video path/to/video.mp4

# Run on a live webcam (index 0) or frame directory:
python3 candidate/vision/runner.py --prompt "the silver wrench" --live 0
```
