"""
Motion detection and lightweight multi-object tracking implemented from scratch.

This module purposely avoids relying on OpenCV helpers beyond the video reader
defined elsewhere, so that the numerical methods (frame differencing,
thresholding, morphological filtering, connected components, and greedy data
association) are explicit and easy to inspect.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


def frame_difference(current: np.ndarray, previous: np.ndarray) -> np.ndarray:
    """Absolute difference between consecutive frames."""
    return np.abs(current - previous)


def adaptive_threshold(diff: np.ndarray, k: float = 1.5) -> float:
    """
    Compute a threshold as mean + k * std to balance sensitivity and noise.
    """
    mean = float(np.mean(diff))
    std = float(np.std(diff))
    return mean + k * std


def apply_threshold(diff: np.ndarray, thresh: float) -> np.ndarray:
    """Return a binary mask (dtype uint8) with values {0, 1}."""
    return (diff > thresh).astype(np.uint8)


def binary_dilation(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    """Simple dilation using a 3x3 structuring element."""
    result = mask.copy()
    for _ in range(iterations):
        padded = np.pad(result, 1, mode="constant")
        dilated = np.zeros_like(result)
        for i in range(result.shape[0]):
            for j in range(result.shape[1]):
                window = padded[i : i + 3, j : j + 3]
                dilated[i, j] = 1 if np.any(window) else 0
        result = dilated
    return result


def binary_erosion(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    """Simple erosion using a 3x3 structuring element."""
    result = mask.copy()
    for _ in range(iterations):
        padded = np.pad(result, 1, mode="constant")
        eroded = np.zeros_like(result)
        for i in range(result.shape[0]):
            for j in range(result.shape[1]):
                window = padded[i : i + 3, j : j + 3]
                eroded[i, j] = 1 if np.all(window) else 0
        result = eroded
    return result


def clean_mask(mask: np.ndarray, dilate_iters: int = 1, erode_iters: int = 1) -> np.ndarray:
    """
    Apply erosion followed by dilation (opening) to suppress noise speckles.
    """
    if erode_iters > 0:
        mask = binary_erosion(mask, iterations=erode_iters)
    if dilate_iters > 0:
        mask = binary_dilation(mask, iterations=dilate_iters)
    return mask


def connected_components(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    Label connected components using BFS. Connectivity is 8-neighbourhood.
    """
    height, width = mask.shape
    labels = np.zeros_like(mask, dtype=np.int32)
    component_id = 0
    visited = np.zeros_like(mask, dtype=bool)
    neighbours = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    for i in range(height):
        for j in range(width):
            if mask[i, j] == 0 or visited[i, j]:
                continue
            component_id += 1
            queue = deque([(i, j)])
            visited[i, j] = True
            labels[i, j] = component_id
            while queue:
                x, y = queue.popleft()
                for dx, dy in neighbours:
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < height and 0 <= ny < width:
                        if mask[nx, ny] == 1 and not visited[nx, ny]:
                            visited[nx, ny] = True
                            labels[nx, ny] = component_id
                            queue.append((nx, ny))
    return labels, component_id


def compute_centroids(labels: np.ndarray, count: int) -> List[Tuple[float, float, float]]:
    """
    Compute (component_id, y, x) centroids weighted by pixel counts.
    """
    centroids: List[Tuple[float, float, float]] = []
    for comp in range(1, count + 1):
        ys, xs = np.where(labels == comp)
        if len(xs) == 0:
            continue
        centroid_y = float(np.mean(ys))
        centroid_x = float(np.mean(xs))
        centroids.append((float(comp), centroid_y, centroid_x))
    return centroids


@dataclass
class TrackedObject:
    object_id: int
    last_position: Tuple[float, float]
    last_seen: int
    trajectory: List[Tuple[int, float, float]]


class NearestNeighborTracker:
    """
    Greedy tracker associating centroids frame-to-frame via nearest neighbour.
    """

    def __init__(self, max_distance: float = 30.0, max_frames_lost: int = 5):
        self.max_distance = max_distance
        self.max_frames_lost = max_frames_lost
        self.next_id = 1
        self.objects: Dict[int, TrackedObject] = {}

    @staticmethod
    def _distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
        return float(np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2))

    def _create_object(self, frame_idx: int, position: Tuple[float, float]) -> None:
        obj = TrackedObject(
            object_id=self.next_id,
            last_position=position,
            last_seen=frame_idx,
            trajectory=[(frame_idx, position[0], position[1])],
        )
        self.objects[self.next_id] = obj
        self.next_id += 1

    def update(self, frame_idx: int, detections: List[Tuple[float, float]]) -> Dict[int, Tuple[float, float]]:
        """
        Update tracker with new centroid detections.

        Returns a dict mapping object_id -> (y, x) for reporting.
        """
        assigned = set()
        results: Dict[int, Tuple[float, float]] = {}

        for det in detections:
            best_id = None
            best_dist = float("inf")
            for obj_id, obj in self.objects.items():
                dist = self._distance(obj.last_position, det)
                if dist < best_dist and dist <= self.max_distance:
                    best_dist = dist
                    best_id = obj_id
            if best_id is not None:
                obj = self.objects[best_id]
                obj.last_position = det
                obj.last_seen = frame_idx
                obj.trajectory.append((frame_idx, det[0], det[1]))
                assigned.add(best_id)
                results[best_id] = det
            else:
                self._create_object(frame_idx, det)

        # remove stale objects
        to_delete = [obj_id for obj_id, obj in self.objects.items() if frame_idx - obj.last_seen > self.max_frames_lost]
        for obj_id in to_delete:
            del self.objects[obj_id]

        # any unassigned existing objects still counted with last position
        for obj_id, obj in self.objects.items():
            if obj_id not in assigned and obj.last_seen == frame_idx:
                results[obj_id] = obj.last_position
        return results

    def get_trajectories(self) -> Dict[int, List[Tuple[int, float, float]]]:
        """Return stored trajectories."""
        return {obj_id: obj.trajectory for obj_id, obj in self.objects.items()}


def detect_and_track(frames: List[np.ndarray], params: Dict[str, float]) -> Dict[int, List[Tuple[int, float, float]]]:
    """
    High-level helper that processes preprocessed grayscale frames.

    Returns
    -------
    dict
        object_id -> list of (frame_idx, y, x)
    """
    tracker = NearestNeighborTracker(
        max_distance=params.get("max_tracking_distance", 40.0),
        max_frames_lost=int(params.get("max_frames_lost", 5)),
    )
    if len(frames) < 2:
        return {}
    previous = frames[0]
    for frame_idx, frame in enumerate(frames[1:], start=1):
        diff = frame_difference(frame, previous)
        thresh_value = params.get("threshold_value") or adaptive_threshold(diff, k=params.get("threshold_k", 1.5))
        binary = apply_threshold(diff, thresh_value)
        binary = clean_mask(
            binary,
            dilate_iters=int(params.get("dilate_iters", 1)),
            erode_iters=int(params.get("erode_iters", 1)),
        )
        labels, count = connected_components(binary)
        centroids = compute_centroids(labels, count)
        detections = [(c[1], c[2]) for c in centroids]
        tracker.update(frame_idx, detections)
        previous = frame
    return tracker.get_trajectories()

