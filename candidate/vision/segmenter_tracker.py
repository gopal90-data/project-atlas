"""High-FPS local object segmentation, mask cleaning, and spatial geometry tracker."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Optional

import cv2
import numpy as np

from grounder import GroundingResult, VisionGrounder


@dataclass
class MaskGeometry:
    area_px: int
    area_pct: float
    centroid_px: Optional[list[float]]
    centroid_norm: Optional[list[float]]
    bbox: Optional[list[int]]
    orientation_deg: Optional[float]


def clean_binary_mask(
    raw_mask: np.ndarray,
    expected_center: Optional[tuple[float, float]] = None,
    min_area_px: int = 80,
) -> np.ndarray:
    """Apply morphological open/close and select the best connected component."""
    if raw_mask.dtype != np.uint8:
        mask = (raw_mask > 0).astype(np.uint8) * 255
    else:
        mask = np.where(raw_mask > 0, 255, 0).astype(np.uint8)

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

    num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num <= 1:
        return np.zeros_like(mask)

    best_idx = -1
    best_score = -1e18
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue
        if expected_center is not None:
            dx = centroids[i][0] - expected_center[0]
            dy = centroids[i][1] - expected_center[1]
            dist = math.hypot(dx, dy)
            score = area - 8.0 * dist
        else:
            score = float(area)
        if score > best_score:
            best_score = score
            best_idx = i

    if best_idx == -1:
        return np.zeros_like(mask)

    cleaned = np.zeros_like(mask)
    cleaned[labels == best_idx] = 255
    return cleaned


def extract_mask_geometry(mask: np.ndarray) -> MaskGeometry:
    """Compute area, centroid, tight AABB, and principal-axis angle directly from binary mask."""
    h, w = mask.shape[:2]
    binary = (mask > 0).astype(np.uint8)
    area_px = int(np.count_nonzero(binary))
    if area_px == 0:
        return MaskGeometry(
            area_px=0,
            area_pct=0.0,
            centroid_px=None,
            centroid_norm=None,
            bbox=None,
            orientation_deg=None,
        )

    moments = cv2.moments(binary, binaryImage=True)
    m00 = moments["m00"]
    if m00 <= 1e-6:
        return MaskGeometry(0, 0.0, None, None, None, None)

    cx = moments["m10"] / m00
    cy = moments["m01"] / m00
    bx, by, bw, bh = cv2.boundingRect(binary)

    # Principal axis orientation from second-order central moments
    mu20 = moments["mu20"] / m00
    mu02 = moments["mu02"] / m00
    mu11 = moments["mu11"] / m00
    angle_rad = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
    orientation_deg = math.degrees(angle_rad)

    return MaskGeometry(
        area_px=area_px,
        area_pct=round(100.0 * area_px / float(h * w), 4),
        centroid_px=[round(cx, 2), round(cy, 2)],
        centroid_norm=[round(cx / w, 5), round(cy / h, 5)],
        bbox=[int(bx), int(by), int(bw), int(bh)],
        orientation_deg=round(orientation_deg, 2),
    )


class SegmenterTracker:
    """Fast local segmentation + mask-tracking pipeline decoupled from async VLM grounding."""

    def __init__(
        self,
        grounder: VisionGrounder,
        keyframe_interval_ms: float = 2000.0,
        max_jump_norm: float = 0.28,
        lost_patience_frames: int = 3,
    ) -> None:
        self.grounder = grounder
        self.keyframe_interval_ms = keyframe_interval_ms
        self.max_jump_norm = max_jump_norm
        self.lost_patience_frames = lost_patience_frames

        self.status = "REACQUIRING"
        self.frame_idx = 0
        self.last_vlm_sync_ms: Optional[float] = None

        self._target_lab_mean: Optional[np.ndarray] = None
        self._target_lab_std: Optional[np.ndarray] = None
        self._target_hsv_hist: Optional[np.ndarray] = None
        self._last_bbox: Optional[list[int]] = None
        self._last_centroid: Optional[tuple[float, float]] = None
        self._velocity_px_s: tuple[float, float] = (0.0, 0.0)
        self._last_ts_ms: Optional[float] = None
        self._last_area_px: Optional[int] = None
        self._miss_streak = 0

    def _init_appearance_from_bbox(self, frame_bgr: np.ndarray, bbox_norm: list[float]) -> None:
        h, w = frame_bgr.shape[:2]
        x1 = int(np.clip(bbox_norm[0] * w, 0, w - 2))
        y1 = int(np.clip(bbox_norm[1] * h, 0, h - 2))
        x2 = int(np.clip(bbox_norm[2] * w, x1 + 2, w))
        y2 = int(np.clip(bbox_norm[3] * h, y1 + 2, h))

        # Focus on inner 60% of bbox to avoid background border contamination
        bw, bh = x2 - x1, y2 - y1
        ix1 = x1 + int(0.2 * bw)
        iy1 = y1 + int(0.2 * bh)
        ix2 = max(ix1 + 2, x2 - int(0.2 * bw))
        iy2 = max(iy1 + 2, y2 - int(0.2 * bh))

        roi_bgr = frame_bgr[iy1:iy2, ix1:ix2]
        roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        self._target_lab_mean = np.median(roi_lab.reshape(-1, 3), axis=0)
        self._target_lab_std = np.maximum(np.std(roi_lab.reshape(-1, 3), axis=0), np.array([12.0, 8.0, 8.0]))

        roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([roi_hsv], [0, 1], None, [24, 24], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
        self._target_hsv_hist = hist

        self._last_bbox = [x1, y1, bw, bh]
        self._last_centroid = (x1 + bw * 0.5, y1 + bh * 0.5)
        self._miss_streak = 0

    def _segment_local(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Segment target inside predicted search window using Lab distance + HSV backprojection."""
        h, w = frame_bgr.shape[:2]
        if self._target_lab_mean is None or self._last_bbox is None or self._last_centroid is None:
            return np.zeros((h, w), dtype=np.uint8)

        _, _, bw, bh = self._last_bbox
        cx, cy = self._last_centroid
        pad_x = max(48, int(bw * 1.4))
        pad_y = max(48, int(bh * 1.4))
        sx1 = max(0, int(cx - pad_x))
        sy1 = max(0, int(cy - pad_y))
        sx2 = min(w, int(cx + pad_x))
        sy2 = min(h, int(cy + pad_y))

        crop_bgr = frame_bgr[sy1:sy2, sx1:sx2]
        if crop_bgr.size == 0:
            return np.zeros((h, w), dtype=np.uint8)

        crop_lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        # Weight chromaticity (a, b) higher than luminance (L) for lighting invariance
        diff = (crop_lab - self._target_lab_mean) / (self._target_lab_std * np.array([2.2, 1.4, 1.4]))
        lab_dist = np.sqrt(np.sum(diff * diff, axis=2))
        lab_mask = (lab_dist < 2.2).astype(np.uint8) * 255

        crop_hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        bp = cv2.calcBackProject([crop_hsv], [0, 1], self._target_hsv_hist, [0, 180, 0, 256], 1)
        bp_mask = (bp > 35).astype(np.uint8) * 255

        combined_crop = cv2.bitwise_and(lab_mask, bp_mask)
        if np.count_nonzero(combined_crop) < 40:
            combined_crop = lab_mask

        full_mask = np.zeros((h, w), dtype=np.uint8)
        full_mask[sy1:sy2, sx1:sx2] = combined_crop

        expected_local = (cx, cy)
        return clean_binary_mask(full_mask, expected_center=expected_local, min_area_px=max(60, int(0.0005 * h * w)))

    def process_frame(self, frame_bgr: np.ndarray, timestamp_ms: float, description: str) -> dict[str, Any]:
        """Unified frame-processing API for both video file and live stream modes."""
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]

        # 1. Check for completed async VLM grounding without blocking
        vlm_res: Optional[GroundingResult] = self.grounder.pop_latest()
        if vlm_res is not None:
            self.last_vlm_sync_ms = vlm_res.timestamp_ms
            if vlm_res.found and vlm_res.bbox_norm is not None:
                self._init_appearance_from_bbox(frame_bgr, vlm_res.bbox_norm)
                self.status = "TRACKING"
            elif self.status != "TRACKING":
                self.status = "LOST"

        # 2. Trigger async VLM grounding on startup, lost track, or periodic keyframe
        need_sync = (
            self.last_vlm_sync_ms is None
            or self.status in ("REACQUIRING", "LOST")
            or (timestamp_ms - self.last_vlm_sync_ms) >= self.keyframe_interval_ms
        )
        if need_sync:
            self.grounder.request_grounding(frame_bgr, description, timestamp_ms)

        # 3. Predict centroid using velocity & run fast local segmentation
        dt_s = max(1e-3, (timestamp_ms - self._last_ts_ms) / 1000.0) if self._last_ts_ms is not None else 0.033
        if self._last_centroid is not None and self.status == "TRACKING":
            pred_x = np.clip(self._last_centroid[0] + self._velocity_px_s[0] * dt_s, 0, w - 1)
            pred_y = np.clip(self._last_centroid[1] + self._velocity_px_s[1] * dt_s, 0, h - 1)
            self._last_centroid = (float(pred_x), float(pred_y))

        mask = self._segment_local(frame_bgr)
        geom = extract_mask_geometry(mask)

        # 4. Temporal sanity check (reject impossible teleports or area collapses)
        valid_detection = geom.area_px > 0 and geom.centroid_px is not None
        if valid_detection and self._last_centroid is not None and self.status == "TRACKING":
            jump = math.hypot(geom.centroid_px[0] - self._last_centroid[0], geom.centroid_px[1] - self._last_centroid[1])
            if jump > self.max_jump_norm * math.hypot(w, h):
                valid_detection = False
            elif self._last_area_px and (geom.area_px > 4.5 * self._last_area_px or geom.area_px < 0.15 * self._last_area_px):
                valid_detection = False

        if valid_detection:
            if self._last_centroid is not None and self._last_ts_ms is not None:
                vx = (geom.centroid_px[0] - self._last_centroid[0]) / dt_s
                vy = (geom.centroid_px[1] - self._last_centroid[1]) / dt_s
                self._velocity_px_s = (0.6 * vx + 0.4 * self._velocity_px_s[0], 0.6 * vy + 0.4 * self._velocity_px_s[1])
            self._last_centroid = (geom.centroid_px[0], geom.centroid_px[1])
            self._last_bbox = geom.bbox
            self._last_area_px = geom.area_px
            self._miss_streak = 0
            self.status = "TRACKING"
        else:
            mask = np.zeros((h, w), dtype=np.uint8)
            geom = MaskGeometry(0, 0.0, None, None, None, None)
            self._miss_streak += 1
            if self._miss_streak >= self.lost_patience_frames:
                self.status = "LOST"
                self._velocity_px_s = (0.0, 0.0)
            else:
                self.status = "REACQUIRING"

        self._last_ts_ms = timestamp_ms
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        fps_instant = round(1000.0 / max(elapsed_ms, 0.05), 2)
        vlm_age = round(timestamp_ms - self.last_vlm_sync_ms, 2) if self.last_vlm_sync_ms is not None else None

        record = {
            "frame_idx": self.frame_idx,
            "timestamp_ms": round(timestamp_ms, 2),
            "status": self.status,
            "centroid_px": geom.centroid_px,
            "centroid_norm": geom.centroid_norm,
            "bbox": geom.bbox,
            "orientation_deg": geom.orientation_deg,
            "area_px": geom.area_px,
            "area_pct": geom.area_pct,
            "fps_instant": fps_instant,
            "vlm_sync_age_ms": vlm_age,
            "latency_ms": round(elapsed_ms, 3),
            "mask": mask,
        }
        self.frame_idx += 1
        return record
