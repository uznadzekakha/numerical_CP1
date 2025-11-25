## Video Script (~3 minutes)

**Intro (0:00 – 0:20)**  
Hi, I’m the author of this project. In the next few minutes I’ll walk you through how I take any video, detect moving objects, compute their speed, acceleration, jerk, and jounce, and then cluster their behaviours using only numerical-programming tools—no pretrained models.

**Pipeline Overview (0:20 – 1:10)**  
First, every frame is smoothed to reduce sensor noise. In the from-scratch version I coded a box filter manually; in the library version I call `cv2.GaussianBlur`.  
Next, I subtract consecutive frames, take the absolute difference, and apply a configurable threshold. This highlights the pixels that changed, which correspond to motion.  
After basic erosion/dilation to clean the mask, I run connected components to find blobs and compute their centroids. Those centroids are fed into a simple nearest-neighbour tracker so each moving object keeps the same ID over time.  
For each trajectory I know the timestamps, so I apply central finite differences to get velocity, acceleration, jerk, and jounce. The from-scratch code implements the formulas directly; the library code reuses `numpy.gradient`. If I know the pixel-to-metre scale and the frame rate, I convert the pixel derivatives into metres per second, per second squared, and so on.

**Results (1:10 – 2:10)**  
Here’s a sample frame from the single-object video and the corresponding binary mask showing only the moving cart:  
`![Binary mask example](figures/single_binary_mask.png)`  
This plot shows the cart’s velocity over time; you can see how it speeds up, maintains a constant rate, and slows down:  
`![Velocity vs time](figures/velocity_single_object.png)`  
For the multi-object case, here is a frame with the tracked IDs overlayed; each colour corresponds to a different pedestrian:  
`![Tracked IDs](figures/multi_tracks.png)`  
Once I have the derivative signals, I build feature vectors like `[position, velocity, acceleration, jerk, jounce]` and cluster them. Using L₂ norm separates fast vs. slow movers, while a derivative-weighted norm isolates the really jerky pedestrian into its own group:
`![Multi-object clusters](figures/multi_clusters_derivative.png)`

**Physical Units and Explanation (2:10 – 2:30)**  
Whenever the config file provides `pixels_per_meter` and the frame rate, the code automatically converts speeds to m/s, accelerations to m/s², etc. This only works when the camera is static and the scale is known; otherwise we stay in pixel units and explain the limitation in the report.

**Limitations (2:30 – 2:45)**  
The biggest weakness is that camera shake or changing shadows can fool the thresholding step, which then corrupts higher derivatives. Also, third and fourth derivatives are very sensitive to noise, so the videos need decent lighting and frame rate.

**Conclusion (2:45 – 3:00)**  
To wrap up, the project shows that finite differences, norms, and k-means—the same tools from our numerical programming class—are enough to build a reproducible motion-analysis system. The code runs both from scratch and with standard libraries, so you can study the algorithms directly or lean on optimised routines. Thanks for watching!

