"""
Library-based pipeline for multi-object analysis.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from config_utils import load_config
from from_scratch.utils import save_time_series_csv
from with_libraries import (
    detection_and_tracking_lib,
    derivatives_lib,
    features_and_norms_lib,
    preprocessing_lib,
    video_io_lib,
    visualization_lib,
)
from with_libraries.clustering_lib import kmeans_custom, kmeans_l2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Library-based multi-object analysis.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output_dir", default="outputs/lib_multi")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    processing_cfg = config.get("processing", {})
    multi_cfg = config["videos"]["multi"]
    reader, detected_fps = video_io_lib.read_video(
        multi_cfg["path"],
        resize_factor=processing_cfg.get("resize_factor", 1.0),
        max_frames=processing_cfg.get("max_frames"),
    )
    frames = [preprocessing_lib.preprocess_frame(frame, kernel_size=processing_cfg.get("kernel_size", 5), sigma=processing_cfg.get("gaussian_sigma", 1.0)) for frame in reader]
    reader.release()
    fps = multi_cfg.get("frame_rate", detected_fps)
    if not fps or fps <= 0:
        raise ValueError("Frame rate missing; provide it in config.")
    trajectories = detection_and_tracking_lib.detect_and_track(
        frames,
        threshold=processing_cfg.get("library_threshold", 10),
        max_distance=config.get("detection", {}).get("max_tracking_distance", 40.0),
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_features = []
    object_ids = []
    for obj_id, traj in trajectories.items():
        trajectory = np.array([[entry[1], entry[2]] for entry in traj], dtype=float)
        times = np.array([entry[0] for entry in traj], dtype=float) / fps
        if len(times) < 5:
            continue
        derivatives = derivatives_lib.derivatives_from_positions(times, trajectory)
        save_time_series_csv(output_dir / f"object_{obj_id}_timeseries.csv", trajectory, times, derivatives)
        features = features_and_norms_lib.build_frame_features(trajectory, derivatives, include_components=True)
        all_features.append(features.mean(axis=0))
        object_ids.append(obj_id)
    if not all_features:
        print("No valid trajectories for clustering.")
        return
    all_features = np.stack(all_features)
    k = config.get("clustering", {}).get("multi_k", 3)
    centers, labels, _ = kmeans_l2(all_features, k=k, seed=config.get("random_seed", 0))
    visualization_lib.plot_clusters(all_features, labels, output_dir / "multi_clusters_l2.png", "Multi-object clusters (L2)")
    for norm_name in ["l1", "linf", "derivative_weighted"]:
        norm_fn = features_and_norms_lib.norm_factory(norm_name)
        _, labels_custom, _ = kmeans_custom(all_features, k=k, distance_fn=norm_fn, seed=config.get("random_seed", 0))
        visualization_lib.plot_clusters(all_features, labels_custom, output_dir / f"multi_clusters_{norm_name}.png", f"Multi-object clusters ({norm_name})")
    print(f"Library multi-object pipeline finished. Results in {output_dir}")


if __name__ == "__main__":
    main()

