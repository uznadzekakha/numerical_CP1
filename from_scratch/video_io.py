"""
Basic video I/O utilities for the from-scratch pipeline.

The only external dependency is OpenCV (cv2), which we treat as a low-level
decoder to avoid dealing with container formats manually. All subsequent
processing (smoothing, thresholding, connected components, etc.) is implemented
from scratch inside this directory.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Generator, Optional, Tuple

import cv2
import numpy as np


@dataclass
class VideoConfig:
    """Configuration for reading frames."""

    path: str
    resize_factor: float = 1.0
    max_frames: Optional[int] = None


class VideoReader:
    """
    Lightweight video reader yielding grayscale frames.

    Attributes
    ----------
    config: VideoConfig
        Controls path, resizing, and optional truncation.
    fps: float
        Detected frames-per-second (falls back to config if the caller supplies
        it manually).
    frame_size: Tuple[int, int]
        Height and width of the produced grayscale frames.
    """

    def __init__(self, config: VideoConfig):
        self.config = config
        self.cap = cv2.VideoCapture(config.path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Unable to open video file: {config.path}")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        ret, frame = self.cap.read()
        if not ret:
            raise RuntimeError("Video appears to be empty.")
        gray = self._prepare_frame(frame)
        self.frame_size = gray.shape
        self.buffered_frame = gray
        self.frame_idx = 0

    def _prepare_frame(self, frame: np.ndarray) -> np.ndarray:
        """Convert to grayscale and optionally resize."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.config.resize_factor != 1.0:
            gray = cv2.resize(
                gray,
                None,
                fx=self.config.resize_factor,
                fy=self.config.resize_factor,
                interpolation=cv2.INTER_AREA,
            )
        return gray.astype(np.float32)

    def __iter__(self) -> Generator[np.ndarray, None, None]:
        """Yield prepared frames up to max_frames if specified."""
        if self.buffered_frame is not None:
            yield self.buffered_frame
            self.buffered_frame = None
            self.frame_idx += 1
        while True:
            if self.config.max_frames and self.frame_idx >= self.config.max_frames:
                break
            ret, frame = self.cap.read()
            if not ret:
                break
            yield self._prepare_frame(frame)
            self.frame_idx += 1

    def release(self) -> None:
        """Release the underlying OpenCV capture."""
        self.cap.release()


def read_video(path: str, resize_factor: float = 1.0, max_frames: Optional[int] = None) -> Tuple[VideoReader, float]:
    """
    Helper factory that returns a VideoReader and its FPS.

    The FPS reported by the capture is occasionally zero for some codecs; in
    that case, callers must override it via the configuration file.
    """
    reader = VideoReader(VideoConfig(path=path, resize_factor=resize_factor, max_frames=max_frames))
    return reader, reader.fps



