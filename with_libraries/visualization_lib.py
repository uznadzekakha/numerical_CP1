"""
Visualization helpers using matplotlib and OpenCV overlays.
"""
from __future__ import annotations

from pathlib import Path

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


def plot_clusters(features: np.ndarray, labels: np.ndarray, output_path: Path, title: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    from sklearn.decomposition import PCA

    pca = PCA(n_components=2)
    projected = pca.fit_transform(features)
    plt.figure(figsize=(5, 5))
    scatter = plt.scatter(projected[:, 0], projected[:, 1], c=labels, cmap="tab10", s=15)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(title)
    plt.colorbar(scatter)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

