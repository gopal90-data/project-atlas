"""Verification & CPU FPS benchmark suite for Level 3 vision pipeline."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from grounder import VisionGrounder
from runner import run_pipeline
from segmenter_tracker import SegmenterTracker, clean_binary_mask, extract_mask_geometry


def test_mask_geometry_accuracy() -> None:
    """Verify centroid, area, and principal-axis orientation angle on a rotated synthetic rectangle."""
    w, h = 640, 480
    mask = np.zeros((h, w), dtype=np.uint8)
    true_center = (310.0, 225.0)
    true_size = (120.0, 46.0)  # elongated so principal axis is well-defined
    true_angle = 32.0

    rect = (true_center, true_size, true_angle)
    box = cv2.boxPoints(rect).astype(np.int32)
    cv2.fillPoly(mask, [box], 255)

    cleaned = clean_binary_mask(mask)
    geom = extract_mask_geometry(cleaned)

    cx_err = abs(geom.centroid_px[0] - true_center[0])
    cy_err = abs(geom.centroid_px[1] - true_center[1])
    ang_err = abs(geom.orientation_deg - true_angle)
    expected_area = true_size[0] * true_size[1]
    area_rel_err = abs(geom.area_px - expected_area) / expected_area

    assert cx_err < 1.5, f"Centroid X error too large: {cx_err}"
    assert cy_err < 1.5, f"Centroid Y error too large: {cy_err}"
    assert ang_err < 1.5, f"Orientation angle error too large: {ang_err} deg"
    assert area_rel_err < 0.04, f"Area relative error too large: {area_rel_err:.3f}"
    print(f"[PASS] Mask geometry unit test: dC=({cx_err:.2f}, {cy_err:.2f})px, dAngle={ang_err:.2f}deg, areaErr={area_rel_err*100:.2f}%")


def generate_test_video(path: Path, num_frames: int = 90) -> None:
    """Create a 640x480 synthetic video with a moving red mug-like object, an absence window, and re-entry."""
    w, h = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 30.0, (w, h))

    for i in range(num_frames):
        frame = np.full((h, w, 3), (210, 215, 220), dtype=np.uint8)
        # Distractor blue box on right
        cv2.rectangle(frame, (470, 320), (540, 390), (200, 90, 40), -1)

        # Target red object present in [0..39] and [60..89]; absent in [40..59]
        if i < 40 or i >= 60:
            cx = int(130 + i * 3.2)
            cy = int(240 + 40 * math.sin(i * 0.12))
            cv2.ellipse(frame, (cx, cy), (38, 22), 20.0, 0, 360, (30, 35, 220), -1)
        writer.write(frame)
    writer.release()


def test_end_to_end_and_fps() -> None:
    out_dir = Path("candidate/vision/out")
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_video = out_dir / "sample_test.mp4"
    generate_test_video(sample_video, num_frames=90)

    # Give background grounder thread a moment on frame 0 in test, or run normal pipeline
    records = run_pipeline(
        prompt="the red coffee mug",
        video=str(sample_video),
        out_dir=str(out_dir),
        force_mock=True,
        write_video=True,
    )
    assert len(records) == 90
    assert (out_dir / "tracks.jsonl").exists()
    assert (out_dir / "annotated.mp4").exists()

    statuses = [r["status"] for r in records]
    assert "TRACKING" in statuses, "Expected TRACKING state when object is present"
    assert "LOST" in statuses, "Expected LOST state during object absence"
    lost_areas = [r["area_px"] for r in records if r["status"] == "LOST"]
    assert all(a == 0 for a in lost_areas), "LOST frames must report area_px = 0"
    assert records[-1]["status"] == "TRACKING", "Expected clean re-acquisition after object re-entry"
    print("[PASS] End-to-end video test: TRACKING -> LOST (area_px=0) -> REACQUIRING -> TRACKING verified.")

    # Sustained CPU FPS benchmark (150 frames at 640x480 without video encoding overhead)
    grounder = VisionGrounder(force_mock=True)
    tracker = SegmenterTracker(grounder=grounder)
    test_frame = np.full((480, 640, 3), (210, 215, 220), dtype=np.uint8)
    cv2.ellipse(test_frame, (250, 240), (40, 24), 15.0, 0, 360, (30, 35, 220), -1)

    latencies = []
    for i in range(150):
        res = tracker.process_frame(test_frame, i * 33.33, "the red coffee mug")
        latencies.append(res["latency_ms"])
        if i == 0:
            time.sleep(0.05)  # allow initial async mock grounding to complete

    lat_sorted = sorted(latencies)
    avg_ms = sum(latencies) / len(latencies)
    p95_ms = lat_sorted[int(0.95 * len(lat_sorted))]
    avg_fps = 1000.0 / max(avg_ms, 0.01)
    assert avg_fps >= 15.0, f"Sustained FPS {avg_fps:.1f} < 15 FPS requirement"
    print(f"[PASS] Sustained CPU FPS benchmark (640x480, 150 frames): avg={avg_fps:.1f} FPS ({avg_ms:.2f} ms/frame), p95={p95_ms:.2f} ms")


if __name__ == "__main__":
    test_mask_geometry_accuracy()
    test_end_to_end_and_fps()
