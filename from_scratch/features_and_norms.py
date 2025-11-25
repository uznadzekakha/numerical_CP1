"""
Feature extraction and custom norms for clustering motion trajectories.
"""
from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np


def build_frame_features(
    positions: np.ndarray,
    derivatives: Dict[str, Dict[str, np.ndarray]],
    include_components: bool = True,
) -> np.ndarray:
    """
    Construct frame-level feature vectors that include derivatives.

    Parameters
    ----------
    positions : np.ndarray shape (N, 2)
    derivatives : dict
        Output of derivatives_from_positions.
    include_components : bool
        If True, include x/y components; otherwise include magnitudes only.
    """
    feats = [positions]
    for name in ["velocity", "acceleration", "jerk", "jounce"]:
        data = derivatives[name]
        if include_components:
            feats.append(data["components"])
        feats.append(data["magnitude"][:, None])
    return np.concatenate(feats, axis=1)


def l2_norm(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    return float(np.linalg.norm(vec_a - vec_b, ord=2))


def l1_norm(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    return float(np.linalg.norm(vec_a - vec_b, ord=1))


def linf_norm(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    return float(np.linalg.norm(vec_a - vec_b, ord=np.inf))


def derivative_weighted_norm(weights: Dict[str, float]) -> Callable[[np.ndarray, np.ndarray], float]:
    """
    Create a norm that emphasises derivatives using provided weights.

    The feature vector is assumed to be arranged as:
    [pos_y, pos_x, vel_y, vel_x, vel_mag, acc_y, acc_x, acc_mag, ...]
    """

    def norm(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        diff = vec_a - vec_b
        idx = 0
        total = 0.0
        groups = [
            ("position", 2),
            ("velocity", 3),
            ("acceleration", 3),
            ("jerk", 3),
            ("jounce", 3),
        ]
        for name, length in groups:
            group_diff = diff[idx : idx + length]
            total += weights.get(name, 1.0) * float(np.dot(group_diff, group_diff))
            idx += length
        return float(np.sqrt(total))

    return norm

