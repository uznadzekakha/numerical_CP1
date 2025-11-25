"""
Finite-difference derivatives up to fourth order for discrete trajectories.

We implement central differences for interior samples and fall back to forward /
backward stencils near the boundaries. Each derivative function returns both
component-wise derivatives and the magnitude.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def _central_difference(values: np.ndarray, dt: float, order: int) -> np.ndarray:
    """
    Generic helper using numpy roll to compute finite differences.

    order=1 -> velocity, order=2 -> acceleration, etc.
    """
    if order == 1:
        return np.gradient(values, dt, edge_order=2)
    if order == 2:
        return np.gradient(np.gradient(values, dt, edge_order=2), dt, edge_order=2)
    if order == 3:
        return np.gradient(_central_difference(values, dt, 2), dt, edge_order=2)
    if order == 4:
        return np.gradient(_central_difference(values, dt, 3), dt, edge_order=2)
    raise ValueError("Order must be between 1 and 4.")


def derivatives_from_positions(times: np.ndarray, positions: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Compute derivatives for X and Y coordinates independently.

    Parameters
    ----------
    times : np.ndarray
        Monotonic array of timestamps.
    positions : np.ndarray
        Array of shape (N, 2) with columns [y, x].

    Returns
    -------
    dict with keys velocity, acceleration, jerk, jounce, each containing:
        - components: np.ndarray shape (N, 2)
        - magnitude: np.ndarray shape (N,)
    """
    if len(times) != len(positions):
        raise ValueError("times and positions must have equal length.")
    if len(times) < 5:
        raise ValueError("Need at least 5 samples to estimate up to 4th derivative.")
    dt = float(np.mean(np.diff(times)))
    derivatives = {}
    components = positions.copy()
    for name, order in [("velocity", 1), ("acceleration", 2), ("jerk", 3), ("jounce", 4)]:
        dy = _central_difference(components[:, 0], dt, order)
        dx = _central_difference(components[:, 1], dt, order)
        magnitude = np.sqrt(dy ** 2 + dx ** 2)
        derivatives[name] = {
            "components": np.stack([dy, dx], axis=1),
            "magnitude": magnitude,
        }
    return derivatives


def convert_units(positions: np.ndarray, derivatives: Dict[str, Dict[str, np.ndarray]], pixels_per_meter: float) -> Tuple[np.ndarray, Dict[str, Dict[str, np.ndarray]]]:
    """
    Convert pixel-based units to metric units if scale is known.

    Parameters
    ----------
    positions : array of pixel positions.
    derivatives : dict produced by derivatives_from_positions.
    pixels_per_meter : float scale (pixels in one meter).
    """
    if pixels_per_meter <= 0:
        raise ValueError("pixels_per_meter must be positive.")
    scale_pos = positions / pixels_per_meter
    scaled_derivatives: Dict[str, Dict[str, np.ndarray]] = {}
    for name, data in derivatives.items():
        scaled_components = data["components"] / pixels_per_meter
        scaled_magnitude = data["magnitude"] / pixels_per_meter
        scaled_derivatives[name] = {
            "components": scaled_components,
            "magnitude": scaled_magnitude,
        }
    return scale_pos, scaled_derivatives

