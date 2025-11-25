"""
Frame preprocessing for the from-scratch pipeline.

Only uses NumPy arrays and explicit loops to emphasise how box filtering and
normalisation work numerically.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def pad_image(frame: np.ndarray, pad: int) -> np.ndarray:
    """Zero-pad the image to simplify convolution-style loops."""
    return np.pad(frame, pad_width=pad, mode="edge")


def mean_filter(frame: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """
    Apply a mean (box) filter using explicit loops.

    Parameters
    ----------
    frame : np.ndarray
        Grayscale frame.
    kernel_size : int
        Odd positive integer controlling the smoothing window.
    """
    if kernel_size % 2 == 0 or kernel_size <= 0:
        raise ValueError("kernel_size must be a positive odd integer.")
    pad = kernel_size // 2
    padded = pad_image(frame, pad)
    smoothed = np.zeros_like(frame)
    normaliser = kernel_size * kernel_size
    height, width = frame.shape
    for i in range(height):
        for j in range(width):
            window = padded[i : i + kernel_size, j : j + kernel_size]
            smoothed[i, j] = float(np.sum(window) / normaliser)
    return smoothed


def normalise_frame(frame: np.ndarray) -> np.ndarray:
    """Scale intensities into [0, 1] for easier threshold selection."""
    min_val, max_val = float(np.min(frame)), float(np.max(frame))
    if max_val - min_val < 1e-6:
        return np.zeros_like(frame)
    return (frame - min_val) / (max_val - min_val)


def preprocess_frame(frame: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """
    Convenience wrapper: smooth followed by normalisation.
    """
    smoothed = mean_filter(frame, kernel_size=kernel_size)
    return normalise_frame(smoothed)



