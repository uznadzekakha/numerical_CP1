"""
K-means wrapper leveraging scikit-learn for Euclidean norm and custom routines for other norms.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.cluster import KMeans


def kmeans_l2(data: np.ndarray, k: int, seed: int = 0):
    model = KMeans(n_clusters=k, random_state=seed, n_init="auto")
    model.fit(data)
    return model.cluster_centers_, model.labels_, float(model.inertia_)


def kmeans_custom(data: np.ndarray, k: int, distance_fn: Callable[[np.ndarray, np.ndarray], float], max_iter: int = 100, seed: int = 0):
    rng = np.random.default_rng(seed)
    centroids = data[rng.choice(len(data), k, replace=False)]
    previous_inertia = float("inf")
    for _ in range(max_iter):
        labels = np.zeros(len(data), dtype=int)
        inertia = 0.0
        for idx, point in enumerate(data):
            dists = [distance_fn(point, centroid) ** 2 for centroid in centroids]
            labels[idx] = int(np.argmin(dists))
            inertia += float(np.min(dists))
        new_centroids = np.zeros_like(centroids)
        for cluster in range(k):
            members = data[labels == cluster]
            if len(members) == 0:
                new_centroids[cluster] = data[rng.integers(0, len(data))]
            else:
                new_centroids[cluster] = members.mean(axis=0)
        centroids = new_centroids
        if abs(previous_inertia - inertia) < 1e-4:
            break
        previous_inertia = inertia
    return centroids, labels, inertia

