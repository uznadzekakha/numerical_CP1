"""
Library-based pipeline for single-object video analysis.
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
    parser = argparse.ArgumentParser(description="Library-based single-object analysis.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output_dir", default="outputs/lib_single")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    processing_cfg = config.get("processing", {})
    single_cfg = config["videos"]["single"]
    reader, detected_fps = video_io_lib.read_video(
        single_cfg["path"],
        resize_factor=processing_cfg.get("resize_factor", 1.0),
        max_frames=processing_cfg.get("max_frames"),
    )
    frames = [preprocessing_lib.preprocess_frame(frame, kernel_size=processing_cfg.get("kernel_size", 5), sigma=processing_cfg.get("gaussian_sigma", 1.0)) for frame in reader]
    reader.release()
    fps = single_cfg.get("frame_rate", detected_fps)
    if not fps or fps <= 0:
        raise ValueError("Frame rate missing; provide it in config.")
    trajectories = detection_and_tracking_lib.detect_and_track(
        frames,
        threshold=processing_cfg.get("library_threshold", 10),
        max_distance=config.get("detection", {}).get("max_tracking_distance", 40.0),
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for obj_id, traj in trajectories.items():
        trajectory = np.array([[entry[1], entry[2]] for entry in traj], dtype=float)
        times = np.array([entry[0] for entry in traj], dtype=float) / fps
        if len(times) < 5:
            continue
        derivatives = derivatives_lib.derivatives_from_positions(times, trajectory)
        save_time_series_csv(output_dir / f"object_{obj_id}_timeseries.csv", trajectory, times, derivatives)
        features = features_and_norms_lib.build_frame_features(trajectory, derivatives, include_components=True)
        k = config.get("clustering", {}).get("single_k", 2)
        centers, labels, inertia = kmeans_l2(features, k=k, seed=config.get("random_seed", 0))
        visualization_lib.plot_clusters(features, labels, output_dir / f"clusters_obj{obj_id}_l2.png", f"L2 clusters obj {obj_id}")
        visualization_lib.plot_time_series(times, derivatives["velocity"]["magnitude"], f"Velocity obj {obj_id}", "pixels/s", output_dir / f"velocity_obj{obj_id}.png")
        # alternate norms
        for norm_name in ["l1", "linf", "derivative_weighted"]:
            norm_fn = features_and_norms_lib.norm_factory(norm_name)
            _, labels_custom, _ = kmeans_custom(features, k=k, distance_fn=norm_fn, seed=config.get("random_seed", 0))
            visualization_lib.plot_clusters(features, labels_custom, output_dir / f"clusters_obj{obj_id}_{norm_name}.png", f"{norm_name} clusters obj {obj_id}")
    print(f"Library pipeline complete. Results in {output_dir}")


if __name__ == "__main__":
    main()

