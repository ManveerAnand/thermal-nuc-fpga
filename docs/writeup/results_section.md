## 3. Experimental Setup

### 3.1 Performance Analysis on Software

All tests in this section ran on a laptop, in Python. No FPGA was used. The laptop has an AMD Ryzen 7 7840HS processor and 16 GB of RAM, and the programs use Python 3.12, NumPy and OpenCV. The graphics card was not used.

**Data split.** The first 100 frames of the clip are used for calibration or warm-up. The scores come from 20 frames of the second half (every 5th frame), and they are the same 20 frames for every algorithm.

**Known-noise tests.** To measure an error, we need to know the correct image. We therefore take the recorded clip as the correct image, add a noise pattern that we know, and check how well each algorithm brings the clip back. The pattern is the same in every frame, like real fixed-pattern noise. There are three levels:
- **Low:** each pixel's gain is changed by up to ±5%, and its offset by a random amount with a standard deviation of about 22 counts. These are the low-noise values of Wang et al. [10].
- **High:** gain up to ±15%, offset standard deviation about 108 counts. These are the high-noise values of Wang et al. [10].
- **Stripes:** every column gets its own offset, between 0 and 165 counts. This is the stripe strength in the published code of Liu et al. [8].

**Real-clip test.** We also run every algorithm on the clip exactly as it was recorded. There is no correct image here, so we measure only how much fixed pattern is left.

**Algorithms tested.** We ran algorithms 1 to 6 using the Python code linked in Section 1.2. The Multi-Segment code gives one correction per row, so we ran it in a way that gives one per pixel. For Two-Point, pixels whose value hardly changes in the calibration frames get an offset correction only. Low-Rank Approximation is our own Python version of the authors' MATLAB code, and we have not yet checked it number by number against the original. Stripe-Aware Attention was not run, because we found no public code or trained model for it.

**Settings.** The default settings were not made for this clip. We therefore tried several values for each algorithm on the first 100 frames, with a different random noise pattern, and kept the best ones. The results below use these tuned settings.

**Scores.** PSNR measures the pixel error and SSIM measures how similar the structure of two images is. Higher is better for both. The algorithms give their output in different units, so each output is first brought to the same scale with a single gain and offset for the whole clip. We also measure the time per 256 × 256 frame.

**BPR test.** We make 0.5% of the pixels bad (328 pixels), the same share as in the HybrMamba tests [11]. There are two kinds: **stuck** pixels, fixed at 2,000 or 5,000 counts, and **weak** pixels, which still respond but are wrong by 55 to 220 counts. We compare three classic methods: a 3 × 3 median on every pixel, finding bad pixels again in each frame, and finding them once from 100 frames. In the last two, a pixel is called bad if it is too far from the median of its neighbours, and it is replaced by the mean of its good neighbours. The detection limit is chosen on the first 100 frames with a different set of bad pixels. The two neural networks of Section 1.3 were not run. HybrMamba has no public code that we could find. The code and trained model of Wang et al. are public, and running them is a possible next step.

## 4. Results

### 4.1 NUC Algorithms

Table 2 gives the scores for the three known-noise tests. Figures 11 and 12 show the same frame after each algorithm.

| Algorithm | Low noise | High noise | Stripes |
|---|---|---|---|
| No correction | 34.12 / 0.770 | 23.39 / 0.355 | 28.04 / 0.559 |
| Constant Statistics | 30.36 / 0.914 | 27.72 / 0.634 | 29.81 / 0.851 |
| Standard LMS | 39.06 / 0.958 | 37.11 / 0.951 | 36.40 / 0.945 |
| Adaptive LMS | 41.61 / 0.984 | 38.91 / 0.979 | 37.82 / 0.972 |
| Gated LMS | 41.15 / 0.981 | 37.99 / 0.958 | 38.86 / 0.976 |
| Real-Time Two-Point | 26.94 / 0.908 | 26.83 / 0.906 | 26.94 / 0.908 |
| Multi-Segment Statistical | 26.74 / 0.908 | 26.63 / 0.907 | 26.86 / 0.909 |
| Low-Rank Approximation | 35.35 / 0.942 | 27.90 / 0.603 | 33.81 / 0.967 |

*Table 2. PSNR (dB) / SSIM of each algorithm on the known-noise tests. Higher is better.*

![](../bench_software/nuc_high.png)

*Figure 11. High-noise test, frame 150. All images use the same brightness range.*

![](../bench_software/nuc_stripes.png)

*Figure 12. Stripe test, frame 150. All images use the same brightness range.*

**The LMS family gives the best result on this clip.** Adaptive LMS is best for low and high noise, and Gated LMS is best for stripes. Standard LMS is close behind, but it leaves dark trails behind the bats (Figure 11). This is the ghosting described in Section 1.2. The trails are much weaker with Adaptive and Gated LMS.

**Two-Point and Multi-Segment remove the noise but also flatten the sky.** Table 3 splits the error into parts. These two leave the least fixed noise (about 3.5 counts, against 20.9 before correction), but their background error is about 43 counts. They assume that every pixel sees the same range of values over time. Here the camera does not move, so the sky is always brighter at the bottom of the image, and the algorithms treat this as noise. On the low-noise test their PSNR is even lower than with no correction, and Constant Statistics has the same problem. We checked this by running Two-Point and Multi-Segment on the clip with no noise added: they still reached only about 26 to 27 dB. A moving camera or a more varied scene should help, but we have not tested this.

**Low-Rank Approximation works on stripes but not on strong pixel noise.** It brings the stripe test from 28.04 to 33.81 dB, but with high noise it leaves horizontal streaks (Figure 11). It uses one frame at a time, so it cannot use the fact that the noise stays the same from frame to frame. It also blurs some of the small bats.

| Algorithm | Fixed noise left | Sky background error | Error on the bats | Fixed pattern left, real clip | Time per frame |
|---|---|---|---|---|---|
| No correction | 20.9 | 2.1 | 29.7 | 2.71 | – |
| Constant Statistics | 8.3 | 31.5 | 38.2 | 2.68 | 2.6 ms |
| Standard LMS | 6.2 | 1.2 | 24.4 | 3.23 | 2.9 ms |
| Adaptive LMS | 4.0 | 4.2 | 16.0 | 1.56 | 5.3 ms |
| Gated LMS | 4.4 | 4.6 | 17.0 | 1.78 | 10.3 ms |
| Real-Time Two-Point | 3.5 | 43.2 | 104.4 | 0.88 | 0.2 ms (+ 0.6 s once) |
| Multi-Segment Statistical | 3.4 | 43.0 | 114.2 | 0.77 | 8.5 ms (+ 0.1 s once) |
| Low-Rank Approximation | 8.0 | 3.4 | 63.8 | 0.45 | 6,968 ms |

*Table 3. Where the error comes from (low-noise test, in raw counts), the fixed pattern left on the real clip (in raw counts), and the time per frame. Lower is better everywhere.*

**Real clip.** The recorded clip is already quite clean: its fixed pattern is only 2.71 counts. Low-Rank, Multi-Segment and Two-Point reduce it the most. Standard LMS makes it slightly worse (3.23), because its trails add a new pattern.

**Speed.** Two-Point is the fastest for each frame, because after one calibration it only does gain × raw + offset. This is the operation our FPGA design uses. The LMS algorithms take about 3 to 10 ms, and Low-Rank takes about 7 seconds per frame in our Python version. Times changed by up to about 1.5 times between runs, so they should be read as approximate.

### 4.2 Bad Pixel Replacement

| Method | Stuck pixels: PSNR | Stuck: found | Weak pixels: PSNR | Weak: found | Good pixels changed per frame |
|---|---|---|---|---|---|
| No correction | 20.24 dB | – | 40.36 dB | – | 0 |
| 3 × 3 median on every pixel | 35.41 dB | – | 35.45 dB | – | all |
| Detect in each frame, replace | 33.72 dB | 100.0% | 33.68 dB | 76.4% | 812 |
| Detect once from 100 frames, replace | 55.71 dB | 100.0% | 55.71 dB | 100.0% | 0 |

*Table 4. Results of the classic BPR methods with 328 bad pixels added. The last column is for the weak-pixel test.*

![](../bench_software/bpr.png)

*Figure 13. BPR test, frame 150. Top row: stuck pixels. Bottom row: weak pixels.*

**Finding bad pixels once from 100 frames works best.** It found all 328 bad pixels in both tests and changed no good pixel. A bad pixel stays in the same place while the bats move, so using many frames separates the two. Wang et al. use the same idea with seven frames [10].

**Working on one frame at a time damages the bats.** Small bright bats look like bad pixels in a single frame. The per-frame method changed about 800 good pixels in every frame and missed about a quarter of the weak bad pixels. The median on every pixel also blurs the image. For weak pixels, both of these methods gave a lower PSNR than no correction at all.

### 4.3 Limits of These Tests
- All results come from one clip with a camera that does not move. The order of the algorithms can change on other scenes.
- The noise and the bad pixels were added by us. A test on raw frames from the actual detector, with its bad-pixel map, would be stronger.
- Stripe-Aware Attention, the network of Wang et al. and HybrMamba were not run. Their own papers report results on other data, which cannot be compared directly with the tables above.
