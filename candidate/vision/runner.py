"""Unified CLI runner for Level 3 live & video prompt-driven object segmentation."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from grounder import VisionGrounder
from segmenter_tracker import SegmenterTracker


def draw_overlay(frame_bgr: np.ndarray, result: dict) -> np.ndarray:
    """Draw semi-transparent mask, contour, centroid crosshair, orientation arrow, status & FPS."""
    vis = frame_bgr.copy()
    mask = result["mask"]
    status = result["status"]

    if result["area_px"] > 0 and mask is not None:
        overlay = vis.copy()
        overlay[mask > 0] = (0, 220, 120)
        vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (0, 255, 180), 2)

        bx, by, bw, bh = result["bbox"]
        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (255, 200, 0), 2)

        cx, cy = int(round(result["centroid_px"][0])), int(round(result["centroid_px"][1]))
        cv2.drawMarker(vis, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)

        if result["orientation_deg"] is not None:
            rad = math.radians(result["orientation_deg"])
            length = max(25, int(0.45 * max(bw, bh)))
            ex = int(round(cx + length * math.cos(rad)))
            ey = int(round(cy + length * math.sin(rad)))
            cv2.arrowedLine(vis, (cx, cy), (ex, ey), (255, 0, 255), 2, tipLength=0.25)

    badge_color = (40, 180, 60) if status == "TRACKING" else ((0, 180, 255) if status == "REACQUIRING" else (0, 60, 220))
    cv2.rectangle(vis, (10, 10), (340, 64), (20, 20, 20), -1)
    cv2.putText(vis, f"STATUS: {status}", (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, badge_color, 2)
    cv2.putText(
        vis,
        f"FPS: {result['fps_instant']:.1f} | Area: {result['area_px']} px",
        (18, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (240, 240, 240),
        1,
    )
    return vis


def iter_video_frames(video_path: str) -> Iterator[tuple[np.ndarray, float]]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video file: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts_ms = (idx * 1000.0) / fps
            yield frame, ts_ms
            idx += 1
    finally:
        cap.release()


def iter_live_frames(live_source: str, max_frames: int = 0) -> Iterator[tuple[np.ndarray, float]]:
    # Supports directory of sequential frames OR integer webcam index
    if os.path.isdir(live_source):
        files = sorted(
            f for f in os.listdir(live_source) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
        )
        t_start = time.perf_counter()
        for i, fname in enumerate(files):
            if max_frames and i >= max_frames:
                break
            frame = cv2.imread(os.path.join(live_source, fname))
            if frame is not None:
                yield frame, (time.perf_counter() - t_start) * 1000.0
        return

    cam_idx = int(live_source)
    cap = cv2.VideoCapture(cam_idx)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open live camera index: {cam_idx}")
    t_start = time.perf_counter()
    count = 0
    try:
        while True:
            if max_frames and count >= max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break
            yield frame, (time.perf_counter() - t_start) * 1000.0
            count += 1
    finally:
        cap.release()


def run_pipeline(
    prompt: str,
    video: str | None = None,
    live: str | None = None,
    out_dir: str = "candidate/vision/out",
    force_mock: bool = False,
    write_video: bool = True,
    max_frames: int = 0,
) -> list[dict]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tracks_file = out_path / "tracks.jsonl"
    video_out_file = out_path / "annotated.mp4"

    grounder = VisionGrounder(force_mock=force_mock)
    tracker = SegmenterTracker(grounder=grounder)

    frames_iter = iter_video_frames(video) if video else iter_live_frames(live or "0", max_frames=max_frames)

    writer = None
    records: list[dict] = []

    with tracks_file.open("w", encoding="utf-8") as f_out:
        for frame, ts_ms in frames_iter:
            res = tracker.process_frame(frame, ts_ms, prompt)
            json_rec = {k: v for k, v in res.items() if k != "mask"}
            f_out.write(json.dumps(json_rec) + "\n")
            records.append(json_rec)

            if write_video:
                vis = draw_overlay(frame, res)
                if writer is None:
                    h, w = vis.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(video_out_file), fourcc, 30.0, (w, h))
                writer.write(vis)

    if writer is not None:
        writer.release()

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="PROJECT ATLAS Level 3 — Live Prompt-Driven Object Segmentation")
    parser.add_argument("--prompt", required=True, help="Plain-English description of target object")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--video", help="Path to input video file (.mp4/.avi)")
    group.add_argument("--live", help="Webcam index (e.g. 0) or directory of sequential frames")
    parser.add_argument("--out-dir", default="candidate/vision/out", help="Output directory for tracks.jsonl & annotated.mp4")
    parser.add_argument("--mock", action="store_true", help="Force offline mock grounder (no API key needed)")
    parser.add_argument("--no-video-out", action="store_true", help="Skip writing annotated.mp4")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional frame limit for live mode")
    args = parser.parse_args()

    records = run_pipeline(
        prompt=args.prompt,
        video=args.video,
        live=args.live,
        out_dir=args.out_dir,
        force_mock=args.mock,
        write_video=not args.no_video_out,
        max_frames=args.max_frames,
    )
    latencies = [r["latency_ms"] for r in records]
    avg_ms = sum(latencies) / max(1, len(latencies))
    print(f"Processed {len(records)} frames | Avg CPU FPS: {1000.0 / max(avg_ms, 0.01):.1f} | Output: {args.out_dir}")


if __name__ == "__main__":
    main()
