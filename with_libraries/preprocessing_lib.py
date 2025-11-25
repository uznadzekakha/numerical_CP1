"""
Preprocessing pipeline using OpenCV/NumPy functions.
"""
from __future__ import annotations

import cv2
import numpy as np


def preprocess_frame(frame: np.ndarray, kernel_size: int = 5, sigma: float = 1.0) -> np.ndarray:
    blurred = cv2.GaussianBlur(frame, (kernel_size, kernel_size), sigmaX=sigma)
    normalised = cv2.normalize(blurred, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return normalised

