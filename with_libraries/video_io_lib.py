"""
Video IO helpers using OpenCV utilities (library-friendly version).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Generator, Optional, Tuple

import cv2
import numpy as np


@dataclass
class VideoConfig:
    path: str
    resize_factor: float = 1.0
    max_frames: Optional[int] = None


class VideoReader:
    def __init__(self, config: VideoConfig):
        self.config = config
        self.cap = cv2.VideoCapture(config.path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Cannot open video {config.path}")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)

    def __iter__(self) -> Generator[np.ndarray, None, None]:
        count = 0
        while True:
            if self.config.max_frames and count >= self.config.max_frames:
                break
            ret, frame = self.cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if self.config.resize_factor != 1.0:
                gray = cv2.resize(gray, None, fx=self.config.resize_factor, fy=self.config.resize_factor, interpolation=cv2.INTER_AREA)
            yield gray.astype(np.float32)
            count += 1

    def release(self) -> None:
        self.cap.release()


def read_video(path: str, resize_factor: float = 1.0, max_frames: Optional[int] = None) -> Tuple[VideoReader, float]:
    reader = VideoReader(VideoConfig(path=path, resize_factor=resize_factor, max_frames=max_frames))
    return reader, reader.fps

