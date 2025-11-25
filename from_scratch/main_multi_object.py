"""
From-scratch pipeline for multi-object videos.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np

from config_utils import load_config
from from_scratch import (
    detection_and_tracking,
    derivatives as derivatives_module,
    features_and_norms,
    preprocessing,
    video_io,
    visualization,
)
from from_scratch.clustering import kmeans
from from_scratch.utils import save_time_series_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="From-scratch multi-object analysis.")
    parser.add_argument("--config", required=True, help="Path to YAML/JSON config file.")
    parser.add_argument("--output_dir", default="outputs/from_scratch_multi", help="Directory for outputs.")
    return parser.parse_args()


def load_frames(video_cfg: Dict, processing_cfg: Dict) -> List[np.ndarray]:
    reader, detected_fps = video_io.read_video(
        video_cfg["path"],
        resize_factor=processing_cfg.get("resize_factor", 1.0),
        max_frames=processing_cfg.get("max_frames"),
    )
    frames = []
    kernel_size = processing_cfg.get("kernel_size", 5)
    for frame in reader:
        frames.append(preprocessing.preprocess_frame(frame, kernel_size=kernel_size))
    reader.release()
    fps = video_cfg.get("frame_rate", detected_fps)
    if not fps or fps <= 0:
        raise ValueError("Frame rate must be provided in config or detectable from file.")
    return frames, fps


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    processing_cfg = config.get("processing", {})
    multi_cfg = config["videos"]["multi"]
    frames, fps = load_frames(multi_cfg, processing_cfg)
    detect_params = config.get("detection", {})
    trajectories = detection_and_tracking.detect_and_track(frames, detect_params)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_features = []
    object_ids = []
    for obj_id, traj in trajectories.items():
        trajectory = np.array([[entry[1], entry[2]] for entry in traj], dtype=float)
        times = np.array([entry[0] for entry in traj], dtype=float) / fps
        if len(times) < 5:
            continue
        derivatives = derivatives_module.derivatives_from_positions(times, trajectory)
        features = features_and_norms.build_frame_features(trajectory, derivatives, include_components=True)
        all_features.append(features.mean(axis=0))  # summary per object
        object_ids.append(obj_id)
        csv_path = output_dir / f"object_{obj_id}_timeseries.csv"
        save_time_series_csv(csv_path, trajectory, times, derivatives)
    if not all_features:
        print("No objects with sufficient trajectory length.")
        return
    all_features = np.stack(all_features)
    norms = {
        "l2": features_and_norms.l2_norm,
        "l1": features_and_norms.l1_norm,
        "linf": features_and_norms.linf_norm,
        "derivative_weighted": features_and_norms.derivative_weighted_norm({"position": 1.0, "velocity": 2.0, "acceleration": 3.0, "jerk": 4.0, "jounce": 5.0}),
    }
    k = config.get("clustering", {}).get("multi_k", 3)
    for norm_name, norm_fn in norms.items():
        result = kmeans(all_features, k=k, distance_fn=norm_fn, seed=config.get("random_seed", 0))
        csv_path = output_dir / f"multi_clusters_{norm_name}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["object_id", "cluster"])
            for obj_id, label in zip(object_ids, result.labels):
                writer.writerow([obj_id, label])
        visualization.plot_clusters(
            all_features,
            result.labels,
            output_path=output_dir / f"multi_clusters_{norm_name}.png",
            title=f"Multi-object clusters ({norm_name})",
        )
    print(f"Clustered {len(object_ids)} objects. Results saved to {output_dir}.")


if __name__ == "__main__":
    main()

