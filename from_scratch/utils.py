"""
Utility functions shared across from-scratch entrypoints.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict

import numpy as np


def save_time_series_csv(
    path: Path,
    trajectory: np.ndarray,
    times: np.ndarray,
    derivatives: Dict[str, Dict[str, np.ndarray]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "frame_idx",
        "time_s",
        "pos_y",
        "pos_x",
        "vel_y",
        "vel_x",
        "vel_mag",
        "acc_y",
        "acc_x",
        "acc_mag",
        "jerk_y",
        "jerk_x",
        "jerk_mag",
        "jounce_y",
        "jounce_x",
        "jounce_mag",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for idx, (pos, t) in enumerate(zip(trajectory, times)):
            row = [
                idx,
                float(t),
                float(pos[0]),
                float(pos[1]),
                float(derivatives["velocity"]["components"][idx, 0]),
                float(derivatives["velocity"]["components"][idx, 1]),
                float(derivatives["velocity"]["magnitude"][idx]),
                float(derivatives["acceleration"]["components"][idx, 0]),
                float(derivatives["acceleration"]["components"][idx, 1]),
                float(derivatives["acceleration"]["magnitude"][idx]),
                float(derivatives["jerk"]["components"][idx, 0]),
                float(derivatives["jerk"]["components"][idx, 1]),
                float(derivatives["jerk"]["magnitude"][idx]),
                float(derivatives["jounce"]["components"][idx, 0]),
                float(derivatives["jounce"]["components"][idx, 1]),
                float(derivatives["jounce"]["magnitude"][idx]),
            ]
            writer.writerow(row)

