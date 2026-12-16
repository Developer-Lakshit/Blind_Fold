"""OpenCV webcam capture and edge-optimized frame preprocessing.

Supports two modes matching Phase 2 Android CameraX behavior:
- SCENE: Aspect-preserving resize + center pad to target_size x target_size (e.g. 448x448).
- READ_TEXT: 1:1 pixel center crop of target_size x target_size from the high-res frame
  so small text (medicine bottles, expiry dates) remains sharp without extra visual tokens.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from enum import Enum
from typing import Iterable

import cv2
import numpy as np

from config import READ_TEXT_KEYWORDS, VisionConfig


class FrameMode(str, Enum):
    """Frame preprocessing strategy."""

    SCENE = "scene"
    READ_TEXT = "read_text"


@dataclass(frozen=True)
class ProcessedFrame:
    """Preprocessed frame ready for VLM inference."""

    image_bgr: np.ndarray
    jpeg_bytes: bytes
    base64_jpeg: str
    mode: FrameMode


def select_frame_mode(
    question: str,
    keywords: Iterable[str] = READ_TEXT_KEYWORDS,
) -> FrameMode:
    """Choose READ_TEXT center-crop when the query asks to read labels/text."""
    normalized = question.lower()
    if any(kw in normalized for kw in keywords):
        return FrameMode.READ_TEXT
    return FrameMode.SCENE


def resize_with_pad(image_bgr: np.ndarray, target_size: int) -> np.ndarray:
    """Resize preserving aspect ratio and pad to target_size x target_size."""
    if image_bgr.size == 0:
        raise ValueError("Input image is empty.")
    if target_size <= 0:
        raise ValueError("target_size must be positive.")

    h, w = image_bgr.shape[:2]
    scale = min(target_size / w, target_size / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=interp)

    canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    x_offset = (target_size - new_w) // 2
    y_offset = (target_size - new_h) // 2
    canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized
    return canvas


def center_crop_roi(image_bgr: np.ndarray, target_size: int) -> np.ndarray:
    """Extract a 1:1 center crop of target_size x target_size (falls back to resize_with_pad if smaller)."""
    if image_bgr.size == 0:
        raise ValueError("Input image is empty.")
    if target_size <= 0:
        raise ValueError("target_size must be positive.")

    h, w = image_bgr.shape[:2]
    if h < target_size or w < target_size:
        return resize_with_pad(image_bgr, target_size)

    x_start = (w - target_size) // 2
    y_start = (h - target_size) // 2
    return image_bgr[y_start : y_start + target_size, x_start : x_start + target_size].copy()


class FrameProcessor:
    """Manages webcam capture and converts frames for SmolVLM2-2.2B."""

    def __init__(self, config: VisionConfig) -> None:
        self.config = config
        self._cap: cv2.VideoCapture | None = None

    def open_camera(self) -> None:
        """Open the configured webcam and request HD resolution for crisp center crops."""
        cap = cv2.VideoCapture(self.config.camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open webcam at index {self.config.camera_index}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.capture_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.capture_height)
        self._cap = cap

    def read_raw_frame(self) -> np.ndarray:
        """Grab the latest frame from the open webcam."""
        if self._cap is None or not self._cap.isOpened():
            raise RuntimeError("Camera is not open. Call open_camera() first.")
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise RuntimeError("Failed to read frame from webcam.")
        return frame

    def close_camera(self) -> None:
        """Release the webcam handle."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def preprocess(self, frame_bgr: np.ndarray, mode: FrameMode) -> ProcessedFrame:
        """Resize or center-crop and encode to JPEG + base64."""
        if mode == FrameMode.READ_TEXT:
            processed = center_crop_roi(frame_bgr, self.config.target_size)
        else:
            processed = resize_with_pad(frame_bgr, self.config.target_size)

        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), self.config.jpeg_quality]
        ok, buf = cv2.imencode(".jpg", processed, encode_params)
        if not ok:
            raise RuntimeError("Failed to encode frame to JPEG.")

        jpeg_bytes = buf.tobytes()
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        return ProcessedFrame(
            image_bgr=processed,
            jpeg_bytes=jpeg_bytes,
            base64_jpeg=b64,
            mode=mode,
        )

    def __enter__(self) -> FrameProcessor:
        self.open_camera()
        return self

    def __exit__(self, *_: object) -> None:
        self.close_camera()
