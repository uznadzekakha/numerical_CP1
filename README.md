# Numerical Motion Analysis Project

A self-contained Python project that detects moving objects in videos, tracks their centroids, computes first-to-fourth order derivatives, converts motion measurements from pixels to physical units when calibration data are available, and clusters trajectories with different norms. Two independent implementations are provided:

- `from_scratch/`: numerical methods implemented manually (finite differences, connected components, basic k-means).
- `with_libraries/`: leverages standard scientific libraries (NumPy, SciPy, OpenCV, scikit-learn) for faster experimentation.

Both pipelines work on two scenarios:

1. **Single-object video** – used to segment motion regimes over time.
2. **Multi-object video** – used to cluster different moving entities.

## Requirements

- Python 3.9+
- Install dependencies:

```bash
pip install -r requirements.txt
```

Required packages: `numpy`, `opencv-python`, `matplotlib`, `PyYAML`, `scipy`, `scikit-learn`.

## Folder Structure

- `config_example.yaml` – template for all configurable parameters.
- `from_scratch/` – manual implementations:
  - `video_io.py` – grayscale frame iterator.
  - `preprocessing.py` – mean filter + normalisation.
  - `detection_and_tracking.py` – frame differencing, thresholding, morphology, connected components, greedy tracking.
  - `derivatives.py` – central finite differences (1st–4th order) and unit conversion helper.
  - `features_and_norms.py` – feature construction and custom norms with derivative weights.
  - `clustering.py` – k-means with arbitrary distance functions.
  - `visualization.py` – Matplotlib plots.
  - `utils.py` – shared CSV export.
  - `main_single_object.py`, `main_multi_object.py` – executable scripts.
- `with_libraries/` – analogous modules, but using OpenCV/SciPy/sklearn helpers.
- `figures/` – placeholder folder where generated plots are saved.
- `report.md` – 2–5 page paper.
- `video_script.md` – ~3 minute presentation script.
- `README.md` – this file.

## Configuration

Copy `config_example.yaml` to `config.yaml` and edit:

```yaml
videos:
  single:
    path: "data/my_single.mp4"
    frame_rate: 30.0
    pixels_per_meter: 42.0
  multi:
    path: "data/my_multi.mp4"
    frame_rate: 25.0
processing:
  resize_factor: 0.75
  kernel_size: 5
  gaussian_sigma: 1.0
detection:
  threshold_k: 1.8
  max_tracking_distance: 35.0
clustering:
  single_k: 2
  multi_k: 3
```

Key parameters:

- `videos.*.path`: video files for single/multi scenarios.
- `frame_rate`: override when metadata is missing.
- `pixels_per_meter`: optional conversion factor for physical units.
- `processing`: smoothing, resizing, frame limit.
- `detection`: thresholding and tracking tolerances.
- `clustering`: number of clusters for time segments (single) and objects (multi).
- `random_seed`: ensures reproducible k-means initialisation.

## Running the Pipelines

```bash
# From-scratch implementation
python from_scratch/main_single_object.py --config config.yaml --output_dir outputs/from_scratch_single
python from_scratch/main_multi_object.py --config config.yaml --output_dir outputs/from_scratch_multi

# Library-assisted implementation
python with_libraries/main_single_object_lib.py --config config.yaml --output_dir outputs/lib_single
python with_libraries/main_multi_object_lib.py --config config.yaml --output_dir outputs/lib_multi
```

Outputs are saved under the chosen directory:

- CSV files with per-object trajectories and derivatives.
- PNG plots for position/velocity/acceleration/jerk/jounce over time.
- Cluster visualisations for each norm (L2, L1, L∞, derivative-weighted).

## Reproducing Report Experiments

1. Prepare two videos (single and multi-object) filmed with a static camera.
2. Calibrate frame rate and pixel-to-meter scale if possible.
3. Fill in `config.yaml`.
4. Run all four commands above.
5. Copy generated figures (e.g., `outputs/from_scratch_single/velocity_object_1.png`) into `figures/` if you want them referenced in `report.md`.
6. Update the report placeholders with the filenames of your generated figures.

## Notes

- The TA can swap in their own videos by editing the config paths—no code changes required.
- All numerical derivatives are finite-difference based; no pretrained models or deep learning are used.
- Clustering supports multiple norms, including a derivative-aware weighted Euclidean distance to emphasise higher-order motion cues.

