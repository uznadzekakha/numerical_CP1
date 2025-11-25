"""
Motion detection and tracking using OpenCV and SciPy helpers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np
from scipy.spatial.distance import cdist


def compute_motion_mask(current: np.ndarray, previous: np.ndarray, threshold: float) -> np.ndarray:
    diff = cv2.absdiff(current, previous)
    _, binary = cv2.threshold(diff, threshold, 1, cv2.THRESH_BINARY)
    binary = binary.astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return binary


def extract_centroids(mask: np.ndarray) -> List[Tuple[float, float]]:
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    results = []
    for idx in range(1, num_labels):
        if stats[idx, cv2.CC_STAT_AREA] < 5:
            continue
        cy, cx = centroids[idx]
        results.append((float(cy), float(cx)))
    return results


@dataclass
class Track:
    object_id: int
    positions: List[Tuple[int, float, float]]


class Tracker:
    def __init__(self, max_distance: float = 40.0):
        self.max_distance = max_distance
        self.tracks: Dict[int, Track] = {}
        self.next_id = 1

    def update(self, frame_idx: int, detections: List[Tuple[float, float]]) -> None:
        if not self.tracks:
            for det in detections:
                self.tracks[self.next_id] = Track(self.next_id, [(frame_idx, det[0], det[1])])
                self.next_id += 1
            return
        existing_positions = np.array([[track.positions[-1][1], track.positions[-1][2]] for track in self.tracks.values()])
        if len(detections) == 0:
            return
        det_array = np.array([[d[0], d[1]] for d in detections])
        distances = cdist(existing_positions, det_array)
        assigned_tracks = set()
        assigned_detections = set()
        for track_idx, track in enumerate(self.tracks.values()):
            det_idx = np.argmin(distances[track_idx])
            if distances[track_idx, det_idx] <= self.max_distance:
                track.positions.append((frame_idx, detections[det_idx][0], detections[det_idx][1]))
                assigned_tracks.add(track.object_id)
                assigned_detections.add(det_idx)
        for idx, det in enumerate(detections):
            if idx not in assigned_detections:
                self.tracks[self.next_id] = Track(self.next_id, [(frame_idx, det[0], det[1])])
                self.next_id += 1

    def trajectories(self) -> Dict[int, List[Tuple[int, float, float]]]:
        return {track_id: track.positions for track_id, track in self.tracks.items()}


def detect_and_track(frames: List[np.ndarray], threshold: float = 0.1, max_distance: float = 40.0) -> Dict[int, List[Tuple[int, float, float]]]:
    if len(frames) < 2:
        return {}
    tracker = Tracker(max_distance=max_distance)
    prev = frames[0]
    for idx, frame in enumerate(frames[1:], start=1):
        mask = compute_motion_mask(frame, prev, threshold=threshold)
        centroids = extract_centroids(mask)
        tracker.update(idx, centroids)
        prev = frame
    return tracker.trajectories()

