"""
Matplotlib-based visualisation helpers for trajectories and derivatives.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


def plot_time_series(times: np.ndarray, values: np.ndarray, title: str, ylabel: str, output_path: Path) -> None:
    plt.figure(figsize=(6, 4))
    plt.plot(times, values)
    plt.title(title)
    plt.xlabel("Time (s)")
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()


def plot_clusters(features: np.ndarray, labels: np.ndarray, output_path: Path, title: str = "Clusters") -> None:
    """
    Plot the first two principal components for quick inspection.
    """
    from numpy.linalg import svd

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mean = features.mean(axis=0)
    centered = features - mean
    u, s, vh = svd(centered, full_matrices=False)
    projected = centered @ vh[:2].T
    plt.figure(figsize=(5, 5))
    scatter = plt.scatter(projected[:, 0], projected[:, 1], c=labels, cmap="tab10", s=10)
    plt.title(title)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.colorbar(scatter, label="Cluster")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

