"""
Entry point for the from-scratch pipeline on a single-object video.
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
    parser = argparse.ArgumentParser(description="From-scratch single-object analysis.")
    parser.add_argument("--config", required=True, help="Path to YAML/JSON config file.")
    parser.add_argument("--output_dir", default="outputs/from_scratch_single", help="Directory for outputs.")
    return parser.parse_args()


def load_frames_single(video_cfg: Dict, processing_cfg: Dict) -> List[np.ndarray]:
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
    single_cfg = config["videos"]["single"]
    frames, fps = load_frames_single(single_cfg, processing_cfg)
    detect_params = config.get("detection", {})
    trajectories = detection_and_tracking.detect_and_track(frames, detect_params)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for obj_id, traj in trajectories.items():
        trajectory = np.array([[entry[1], entry[2]] for entry in traj], dtype=float)
        times = np.array([entry[0] for entry in traj], dtype=float) / fps
        derivatives = derivatives_module.derivatives_from_positions(times, trajectory)
        csv_path = output_dir / f"object_{obj_id}_timeseries.csv"
        save_time_series_csv(csv_path, trajectory, times, derivatives)
        for name in ["velocity", "acceleration", "jerk", "jounce"]:
            visualization.plot_time_series(
                times,
                derivatives[name]["magnitude"],
                title=f"{name.title()} magnitude (obj {obj_id})",
                ylabel=f"{name} (pixels/s^{['', '2', '3', '4'][['velocity','acceleration','jerk','jounce'].index(name)]})",
                output_path=output_dir / f"{name}_object_{obj_id}.png",
            )
        # clustering on frame-level features
        features = features_and_norms.build_frame_features(trajectory, derivatives, include_components=True)
        norms = {
            "l2": features_and_norms.l2_norm,
            "l1": features_and_norms.l1_norm,
            "linf": features_and_norms.linf_norm,
            "derivative_weighted": features_and_norms.derivative_weighted_norm({"position": 1.0, "velocity": 2.0, "acceleration": 3.0, "jerk": 4.0, "jounce": 5.0}),
        }
        k = config.get("clustering", {}).get("single_k", 2)
        for norm_name, norm_fn in norms.items():
            result = kmeans(features, k=k, distance_fn=norm_fn, seed=config.get("random_seed", 0))
            cluster_csv = output_dir / f"clusters_obj{obj_id}_{norm_name}.csv"
            with cluster_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["frame_idx", "cluster"])
                for idx, label in enumerate(result.labels):
                    writer.writerow([idx, label])
            visualization.plot_clusters(
                features,
                result.labels,
                output_path=output_dir / f"clusters_obj{obj_id}_{norm_name}.png",
                title=f"Object {obj_id} clusters ({norm_name})",
            )

    print(f"Processed {len(trajectories)} tracked objects. Results saved to {output_dir}.")


if __name__ == "__main__":
    main()

