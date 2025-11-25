"""
Derivative utilities using numpy.gradient for concise implementations.
"""
from __future__ import annotations

from typing import Dict

import numpy as np


def derivatives_from_positions(times: np.ndarray, positions: np.ndarray) -> Dict[str, Dict[str, np.ndarray]]:
    dt = float(np.mean(np.diff(times)))
    vel = np.gradient(positions, dt, axis=0)
    acc = np.gradient(vel, dt, axis=0)
    jerk = np.gradient(acc, dt, axis=0)
    jounce = np.gradient(jerk, dt, axis=0)
    results = {}
    for name, data in [
        ("velocity", vel),
        ("acceleration", acc),
        ("jerk", jerk),
        ("jounce", jounce),
    ]:
        magnitude = np.linalg.norm(data, axis=1)
        results[name] = {"components": data, "magnitude": magnitude}
    return results

