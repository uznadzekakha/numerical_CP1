"""
Custom k-means clustering supporting arbitrary distance norms.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np

DistanceFn = Callable[[np.ndarray, np.ndarray], float]


@dataclass
class KMeansResult:
    centroids: np.ndarray
    labels: np.ndarray
    inertia: float


def initialise_centroids(data: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(data), size=k, replace=False)
    return data[indices].copy()


def assign_clusters(data: np.ndarray, centroids: np.ndarray, distance_fn: DistanceFn) -> Tuple[np.ndarray, float]:
    labels = np.zeros(len(data), dtype=int)
    inertia = 0.0
    for i, point in enumerate(data):
        distances = [distance_fn(point, centroid) ** 2 for centroid in centroids]
        labels[i] = int(np.argmin(distances))
        inertia += float(np.min(distances))
    return labels, inertia


def update_centroids(data: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    centroids = np.zeros((k, data.shape[1]), dtype=float)
    for cluster in range(k):
        members = data[labels == cluster]
        if len(members) == 0:
            centroids[cluster] = data[np.random.randint(0, len(data))]
        else:
            centroids[cluster] = members.mean(axis=0)
    return centroids


def kmeans(
    data: np.ndarray,
    k: int,
    distance_fn: DistanceFn,
    max_iter: int = 100,
    tol: float = 1e-3,
    seed: int = 0,
) -> KMeansResult:
    """
    Run k-means with a custom distance function.
    """
    centroids = initialise_centroids(data, k, seed=seed)
    previous_inertia = float("inf")
    for _ in range(max_iter):
        labels, inertia = assign_clusters(data, centroids, distance_fn)
        centroids = update_centroids(data, labels, k)
        if abs(previous_inertia - inertia) < tol:
            break
        previous_inertia = inertia
    return KMeansResult(centroids=centroids, labels=labels, inertia=inertia)

