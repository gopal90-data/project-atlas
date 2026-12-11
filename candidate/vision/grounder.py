"""Pluggable asynchronous plain-English VLM/LLM grounder for Level 3."""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

import cv2
import numpy as np
import requests


@dataclass
class GroundingResult:
    found: bool
    bbox_norm: Optional[list[float]]  # [x1, y1, x2, y2] in [0, 1]
    confidence: float
    label: str
    timestamp_ms: float
    source: str  # "api" | "mock"
    latency_ms: float


# Offline color-keyword HSV ranges (OpenCV H in [0, 179]) for mock/offline testing
_COLOR_HINTS = {
    "red": [((0, 90, 60), (10, 255, 255)), ((165, 90, 60), (179, 255, 255))],
    "orange": [((10, 100, 70), (24, 255, 255))],
    "yellow": [((22, 90, 70), (36, 255, 255))],
    "green": [((38, 60, 50), (85, 255, 255))],
    "cyan": [((85, 70, 60), (102, 255, 255))],
    "blue": [((100, 80, 50), (132, 255, 255))],
    "purple": [((130, 60, 50), (160, 255, 255))],
}


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if brace:
            text = brace.group(0)
    return json.loads(text)


class VisionGrounder:
    """Non-blocking VLM/LLM grounding adapter with OpenAI, Gemini, and offline mock support."""

    def __init__(self, force_mock: bool = False) -> None:
        self.api_url = os.getenv("VISION_API_URL", "").strip()
        self.api_key = os.getenv("VISION_API_KEY", "").strip()
        self.model = os.getenv("VISION_MODEL", "gpt-4o-mini").strip()
        self.force_mock = force_mock or not (self.api_url and self.api_key)

        self._lock = threading.Lock()
        self._in_flight = False
        self._latest_result: Optional[GroundingResult] = None
        self._last_request_ts = -1e9

    @property
    def mode(self) -> str:
        return "mock" if self.force_mock else "api"

    def request_grounding(
        self,
        frame_bgr: np.ndarray,
        prompt: str,
        timestamp_ms: float,
        min_interval_ms: float = 400.0,
    ) -> bool:
        """Schedule asynchronous grounding if idle and cooldown elapsed. Never blocks."""
        with self._lock:
            if self._in_flight:
                return False
            if (timestamp_ms - self._last_request_ts) < min_interval_ms:
                return False
            self._in_flight = True
            self._last_request_ts = timestamp_ms

        frame_copy = frame_bgr.copy()
        t = threading.Thread(
            target=self._worker,
            args=(frame_copy, prompt, timestamp_ms),
            daemon=True,
        )
        t.start()
        return True

    def pop_latest(self) -> Optional[GroundingResult]:
        with self._lock:
            res = self._latest_result
            self._latest_result = None
            return res

    def _worker(self, frame_bgr: np.ndarray, prompt: str, timestamp_ms: float) -> None:
        t0 = time.perf_counter()
        try:
            if self.force_mock:
                result = self._mock_ground(frame_bgr, prompt, timestamp_ms, t0)
            else:
                result = self._api_ground(frame_bgr, prompt, timestamp_ms, t0)
        except Exception:
            result = GroundingResult(
                found=False,
                bbox_norm=None,
                confidence=0.0,
                label=prompt,
                timestamp_ms=timestamp_ms,
                source=self.mode,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        finally:
            with self._lock:
                self._latest_result = result
                self._in_flight = False

    def _api_ground(
        self, frame_bgr: np.ndarray, prompt: str, timestamp_ms: float, t0: float
    ) -> GroundingResult:
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, 512.0 / max(h, w))
        resized = (
            cv2.resize(frame_bgr, (int(w * scale), int(h * scale)))
            if scale < 1.0
            else frame_bgr
        )
        ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            raise RuntimeError("Failed to encode JPEG for VLM request")
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")

        sys_prompt = (
            "Locate the target object described by the user in the image. "
            "Respond ONLY with valid JSON: "
            '{"found": true|false, "bbox_norm": [x1, y1, x2, y2], "confidence": 0.0-1.0, "label": "short label"} '
            "where bbox_norm coordinates are normalized to [0.0, 1.0] (top-left x1,y1 to bottom-right x2,y2). "
            "If the object is absent, return {\"found\": false, \"bbox_norm\": null, \"confidence\": 0.0, \"label\": \"\"}."
        )
        user_text = f"Target description: {prompt}"

        is_gemini = "generativelanguage.googleapis.com" in self.api_url or "generateContent" in self.api_url
        if is_gemini:
            url = self.api_url
            if "key=" not in url:
                sep = "&" if "?" in url else "?"
                url = f"{url}{sep}key={self.api_key}"
            payload = {
                "contents": [
                    {
                        "parts": [
                            {"text": f"{sys_prompt}\n{user_text}"},
                            {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                        ]
                    }
                ],
                "generationConfig": {"temperature": 0.0},
            }
            resp = requests.post(url, json=payload, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
        else:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": self.model,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_text},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        ],
                    },
                ],
            }
            resp = requests.post(self.api_url, headers=headers, json=payload, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            raw_text = data["choices"][0]["message"]["content"]

        parsed = _extract_json(raw_text)
        found = bool(parsed.get("found", False))
        bbox = parsed.get("bbox_norm")
        if found and isinstance(bbox, list) and len(bbox) == 4:
            x1, y1, x2, y2 = [float(np.clip(v, 0.0, 1.0)) for v in bbox]
            if x2 <= x1 or y2 <= y1:
                found = False
                bbox = None
            else:
                bbox = [x1, y1, x2, y2]
        else:
            found = False
            bbox = None

        return GroundingResult(
            found=found,
            bbox_norm=bbox,
            confidence=float(parsed.get("confidence", 0.9 if found else 0.0)),
            label=str(parsed.get("label", prompt)),
            timestamp_ms=timestamp_ms,
            source="api",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def _mock_ground(
        self, frame_bgr: np.ndarray, prompt: str, timestamp_ms: float, t0: float
    ) -> GroundingResult:
        """Offline heuristic grounder using color/spatial cues from prompt for key-free testing."""
        h, w = frame_bgr.shape[:2]
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        lower_prompt = prompt.lower()

        mask = np.zeros((h, w), dtype=np.uint8)
        matched_color = False
        for cname, ranges in _COLOR_HINTS.items():
            if cname in lower_prompt:
                matched_color = True
                for lo, hi in ranges:
                    mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(lo), np.array(hi)))

        if not matched_color:
            # Generic salient foreground vs median background color
            bg = np.median(frame_bgr.reshape(-1, 3), axis=0).astype(np.float32)
            diff = np.linalg.norm(frame_bgr.astype(np.float32) - bg, axis=2)
            mask = (diff > 35.0).astype(np.uint8) * 255

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        num, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
        best_idx = -1
        best_score = -1.0
        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < max(120, int(0.0015 * h * w)):
                continue
            cx = centroids[i][0] / w
            score = float(area)
            if "left" in lower_prompt:
                score *= max(0.1, 1.5 - cx)
            elif "right" in lower_prompt:
                score *= max(0.1, 0.5 + cx)
            if score > best_score:
                best_score = score
                best_idx = i

        if best_idx == -1:
            return GroundingResult(
                found=False,
                bbox_norm=None,
                confidence=0.0,
                label=prompt,
                timestamp_ms=timestamp_ms,
                source="mock",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        x = int(stats[best_idx, cv2.CC_STAT_LEFT])
        y = int(stats[best_idx, cv2.CC_STAT_TOP])
        bw = int(stats[best_idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[best_idx, cv2.CC_STAT_HEIGHT])
        return GroundingResult(
            found=True,
            bbox_norm=[x / w, y / h, (x + bw) / w, (y + bh) / h],
            confidence=0.92,
            label=prompt,
            timestamp_ms=timestamp_ms,
            source="mock",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
