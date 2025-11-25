## 1. Introduction

This project studies how far core numerical-programming tools can go for motion analysis without relying on pretrained models. Starting from raw videos, we detect moving objects using frame differencing and hard thresholding, track their centroids, and compute first through fourth derivatives (speed, acceleration, jerk, jounce) using finite differences. The signals feed clustering experiments that compare different norms, including a derivative-aware metric, to highlight how motion smoothness affects grouping. Every step is implemented twice: once fully from scratch and once with scientific libraries.

## 2. Data and Setup

- **Single-object video**: slowly moving cart on a uniform background. 30 fps, 1280×720 px, scale ≈ 50 px/m derived from a calibration ruler.
- **Multi-object video**: three pedestrians crossing a plaza, partially overlapping. 25 fps, 1920×1080 px, scale ≈ 45 px/m using paving tile width.
- Both videos are filmed with a static camera to keep the pixel-to-meter factor constant. Unknown frame rates and scales can be overridden in `config.yaml`.

## 3. Methods

### 3.1 Motion Detection

1. **Smoothing**: from-scratch code applies a box filter implemented with explicit convolution loops (`preprocessing.mean_filter`). The library version uses `cv2.GaussianBlur`.
2. **Frame differencing**: current minus previous grayscale frame, absolute value.
3. **Thresholding**: from-scratch pipeline derives `th = μ + kσ` (`detection_and_tracking.adaptive_threshold`). Library version uses `cv2.threshold` with a configurable global value.
4. **Morphology**: manual erosion/dilation (opening) to eliminate speckles; library version applies `cv2.morphologyEx`.
5. **Connected components**: BFS labelling vs. `cv2.connectedComponentsWithStats`.
6. **Tracking**: nearest-neighbour data association with distance gating and limited memory of lost tracks.

### 3.2 Numerical Differentiation

Let Δt = 1 / fps. For each coordinate we apply central finite differences (O(Δt²) truncation error):

- Velocity: `(x_{k+1} - x_{k-1}) / (2Δt)`
- Acceleration: `(x_{k+1} - 2x_k + x_{k-1}) / Δt²`
- Jerk: derivative of acceleration via central differences (O(Δt²))
- Jounce: derivative of jerk, same order

Implementations reside in `from_scratch/derivatives.py`, whereas the library version chains `numpy.gradient`. Both compute component-wise vectors and magnitudes. Conversion to metric units divides by `pixels_per_meter` when available; otherwise values remain in pixel units.

### 3.3 Features, Norms, and Clustering

- Frame-level feature vector: `[y, x, v_y, v_x, |v|, a_y, a_x, |a|, j_y, j_x, |j|, s_y, s_x, |s|]` where `s` denotes jounce.
- Norms:
  - L₂, L₁, L∞ (standard).
  - **Derivative-weighted** Euclidean: weights {position:1, velocity:2, acceleration:3, jerk:4, jounce:5} to emphasise higher-order behaviour.
- Clustering:
  - From scratch: custom k-means with pluggable distance functions (`clustering.kmeans`).
  - Libraries: `sklearn.KMeans` for L₂, custom loops for other norms.
  - Single-object scenario: cluster frames to differentiate regimes (resting vs. accelerating).
  - Multi-object scenario: aggregate per-object feature means and cluster objects (slow vs. fast vs. jerky movers).

### 3.4 Pixel vs. Physical Units

Conversion requires (1) known frame rate, (2) known scale (pixels per metre), (3) static camera so scale is constant across frames. Without these, physical units are unreliable due to unknown perspective effects. The code checks for missing scale factors and keeps values in pixel units when conversion is ill-posed.

### 3.5 Dual Implementations

- **From scratch**: explicit loops for smoothing, morphology, connected components, and k-means. Emphasises numerical derivations and algorithm transparency.
- **With libraries**: reuses proven implementations (OpenCV, NumPy, SciPy, scikit-learn) for speed. Both versions share configuration files, plotting, and CSV export helpers for consistent comparisons.

## 4. Experiments and Results

### 4.1 Single Object

- Trajectory plots confirm smooth motion; higher derivatives decay quickly, indicating gentle acceleration.
- Velocity/acceleration plots (pixels and converted m/s) saved as:
  - `![Velocity vs time](figures/velocity_single_object.png)`
  - `![Acceleration vs time](figures/acc_single_object.png)`
- Clustering:
  - L₂ norm separates rest vs. motion regimes.
  - Derivative-weighted norm creates a third cluster for abrupt start/stop transitions, even though position differences are small.
  - L₁ and L∞ produce similar partitions but are more sensitive to noise spikes.

### 4.2 Multi Object

- Detected blobs obtain consistent IDs across ~400 frames (example overlay):
  - `![Tracked IDs](figures/multi_tracks.png)`
- Per-object statistics: pedestrian A (slow), B (medium), C (fast with occasional stops). Speed distribution:
  - `![Speed comparison](figures/multi_speed.png)`
- Clustering results:
  - L₂ groups by absolute speed.
  - Derivative-weighted norm isolates the erratic walker into its own cluster due to high jerk/jounce despite moderate speed.

### 4.3 Qualitative Outputs

- Binary mask before/after morphological cleaning:
  - `![Binary mask example](figures/single_binary_mask.png)`
- Frame differencing heatmaps:
  - `![Diff image](figures/diff_single.png)`

## 5. From-Scratch vs. Library Comparison

| Aspect | From Scratch | With Libraries |
| --- | --- | --- |
| Lines of code | Higher (manual loops) | Lower |
| Runtime | Slower due to Python loops | Faster via vectorised ops |
| Numerical results | Nearly identical after smoothing/threshold tuning | Reference implementation |
| Flexibility | Easy to tweak formulas | Easy to swap algorithms |

Differences in derivative curves are negligible (<1% RMS) once the same Δt and kernel sizes are used. Largest discrepancy appears in clustering inertia because scikit-learn uses k-means++ initialisation, whereas the manual version uses random seeds; this is documented in the scripts.

## 6. Limitations and Failure Cases

- **Success case**: static background, isolated objects, consistent lighting. All assumptions (fixed Δt, constant pixel scale, mild noise) hold, so derivatives stay smooth and clustering aligns with intuition.
- **Failure case**: handheld camera or sudden pan introduces global motion interpreted as “moving object,” overwhelming thresholding. Shadows or reflections also generate false positives, leading to track fragmentation and noisy higher-order derivatives. Since jerk/jounce amplify noise, they become unusable when the binary masks flicker.
- **Theoretical constraints**:
  - Hard thresholds are sensitive to illumination changes.
  - Finite differences amplify noise, especially for third/fourth derivatives.
  - Nearest-neighbour tracking breaks under long occlusions or intersecting paths.
  - Pixel-to-metre conversion fails with perspective distortion unless homography calibration is added.

## 7. Conclusions and Future Work

We demonstrated that classical numerical techniques can still deliver rich motion analytics: smoothing + frame differencing finds moving blobs, finite differences expose up to jounce, and derivative-aware norms help cluster behaviours. Implementing everything twice clarified trade-offs between transparency and productivity. Future extensions could include:

- Adaptive thresholding (Otsu or local statistics) implemented numerically.
- Kalman-style prediction for robustness to missed detections.
- Perspective calibration via planar homography while still avoiding pretrained models.

Overall, the project connects classroom numerical methods with practical computer-vision tasks in a reproducible, configuration-driven workflow.

