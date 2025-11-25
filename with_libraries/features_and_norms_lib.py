"""
Library-backed feature and norm utilities (mirrors from-scratch version).
"""
from __future__ import annotations

from typing import Callable, Dict

import numpy as np


def build_frame_features(
    positions: np.ndarray,
    derivatives: Dict[str, Dict[str, np.ndarray]],
    include_components: bool = True,
) -> np.ndarray:
    feats = [positions]
    for name in ["velocity", "acceleration", "jerk", "jounce"]:
        data = derivatives[name]
        if include_components:
            feats.append(data["components"])
        feats.append(data["magnitude"][:, None])
    return np.concatenate(feats, axis=1)


def norm_factory(name: str, weights: Dict[str, float] | None = None) -> Callable[[np.ndarray, np.ndarray], float]:
    if name == "l2":
        return lambda a, b: float(np.linalg.norm(a - b))
    if name == "l1":
        return lambda a, b: float(np.linalg.norm(a - b, ord=1))
    if name == "linf":
        return lambda a, b: float(np.linalg.norm(a - b, ord=np.inf))
    if name == "derivative_weighted":
        if weights is None:
            weights = {"position": 1.0, "velocity": 2.0, "acceleration": 3.0, "jerk": 4.0, "jounce": 5.0}

        def weighted(a: np.ndarray, b: np.ndarray) -> float:
            diff = a - b
            idx = 0
            total = 0.0
            for key, length in [("position", 2), ("velocity", 3), ("acceleration", 3), ("jerk", 3), ("jounce", 3)]:
                segment = diff[idx : idx + length]
                total += weights.get(key, 1.0) * float(np.dot(segment, segment))
                idx += length
            return float(np.sqrt(total))

        return weighted
    raise ValueError(f"Unknown norm {name}")

