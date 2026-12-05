# Phase A: NUC and BPR algorithms, software tests

Local copy of the TASK tab of the Google Doc.

## 1. NUC and BPR Algorithms

### 1.1 Why a thermal image needs correcting

A thermal camera's sensor is a grid of thousands of tiny detectors. Because of small differences in manufacturing, no two detectors respond to heat in exactly the same way. Each one has its own gain (how strongly it reacts) and offset (its starting level). Even when the camera looks at a perfectly even scene, the picture shows a fixed grainy or striped pattern, called fixed-pattern noise [10]. **Non-uniformity correction (NUC)** finds a gain and an offset for every detector so that all of them report the same value for the same temperature:

*corrected pixel = gain × raw pixel + offset*

There are two families of NUC [10]. **Calibration-based** methods point the camera at a reference of known temperature (a blackbody, or a shutter) and compute the gain and offset from it. **Scene-based** methods learn the correction from the normal video itself, so the camera never has to stop. All eight methods below are scene-based. Six of them use many frames, and two (Stripe-Aware Attention and Low-Rank Approximation) work on a single image.

Table 1 gives an overview.

| Algorithm | Frames used | Learns from | Type | Year |
|---|---|---|---|---|
| Constant Statistics | Many | Average and spread of each pixel over time | Statistical | 1999 |
| Standard LMS | Many | Smoothed version of each frame | Adaptive filter | 1991 |
| Adaptive LMS | Many | Same as LMS, with a per-pixel step size | Adaptive filter | 2005 |
| Gated LMS | Many | Same as LMS, only when the scene changes | Adaptive filter | 2009 |
| Real-Time Two-Point | Many | Sorted pixel values plus a lab prior | Statistical | 2026 |
| Multi-Segment Statistical | Many | Sorted pixel values, piece by piece | Statistical | 2024 |
| Stripe-Aware Attention | One | A trained neural network | Deep learning | 2025 |
| Low-Rank Approximation | One | Mathematical optimisation | Optimisation | 2026 |

*Table 1. The eight NUC algorithms at a glance.*

### 1.2 The Eight NUC Algorithms

#### 1.2.1 Constant Statistics

This method starts from a simple idea: over a long enough video, every detector sees roughly the same mix of hot and cold things, so every pixel should have the same average and the same spread over time [1]. If one pixel's average is higher than the others, that difference is its offset error. If its spread is larger, that is its gain error. The method keeps a running average and a running spread for each pixel and corrects the pixel with them, so it needs very little memory [1]. Its weak point is "ghosting": if the camera stops moving, the still scene gets learned as noise and a faint copy of it stays on later frames. The paper adds a deghosting step to reduce this [1].

Code (Python version used in our tests): [GitHub, cipherKT/NUC, constantStatisticsNUC.py](https://github.com/cipherKT/NUC/blob/3bae9605f357695f10b98055f0c30237f929f845/algorithms/constantStatisticsNUC.py#L4)

![](figures/01_constant_statistics.png)

*Figure 1. How Constant Statistics works: each pixel is normalised by its own running mean and spread.*

#### 1.2.2 Standard LMS (Least Mean Squares)

Here every pixel learns its own gain and offset step by step, like a tiny neural network [2]. For each new frame, the method makes a "desired" image by smoothing the current frame, which is roughly what each pixel's neighbours say its value should be. It then nudges that pixel's gain and offset a little so that the corrected pixel moves closer to the desired value [2]. Because it keeps learning, it can follow slow drift in the sensor. It needs the scene to keep moving. If the motion pauses, the still scene gets burned into the correction and leaves a ghost [4].

Code (Python version used in our tests): [GitHub, cipherKT/NUC, lmsSBNUC.py](https://github.com/cipherKT/NUC/blob/3bae9605f357695f10b98055f0c30237f929f845/algorithms/lmsSBNUC.py#L28)

![](figures/02_standard_lms.png)

*Figure 2. How Standard LMS works: the error between a smoothed frame and the corrected frame updates gain and offset.*

#### 1.2.3 Adaptive LMS

This is the LMS method with a smarter learning speed [3]. Instead of one fixed step size for every pixel, the step changes from pixel to pixel. Together with a shorter averaging window, this makes the correction converge faster and more reliably, and it adapts better when the scene changes [3]. In the version we benchmark, the step is made smaller where the image has strong local detail. Real edges are therefore less likely to be mistaken for noise.

Code (Python version used in our tests): [GitHub, cipherKT/NUC, lmsSBNUC.py](https://github.com/cipherKT/NUC/blob/3bae9605f357695f10b98055f0c30237f929f845/algorithms/lmsSBNUC.py#L80)

![](figures/03_adaptive_lms.png)

*Figure 3. How Adaptive LMS works: the same loop as LMS, with a step size chosen for each pixel.*

#### 1.2.4 Gated LMS

Gated LMS adds a "gate" that decides when a pixel is allowed to learn [4]. A pixel is updated only if its desired value has changed by more than a set threshold since its last update. In other words, a pixel learns only when it has actually seen something new. When the camera or the scene stops moving, learning pauses, so the still scene is not burned into the correction. This greatly reduces the ghosting that LMS and Constant Statistics suffer from. The price is that it takes a little longer to converge [4].

Code (Python version used in our tests): [GitHub, cipherKT/NUC, lmsSBNUC.py](https://github.com/cipherKT/NUC/blob/3bae9605f357695f10b98055f0c30237f929f845/algorithms/lmsSBNUC.py#L146)

![](figures/04_gated_lms.png)

*Figure 4. How Gated LMS works: gain and offset are updated only when the scene at that pixel has changed.*

#### 1.2.5 Real-Time Two-Point

Classic two-point correction needs two reference images at two known temperatures, and it has to be repeated as the sensor drifts. This method finds those two "points" inside the normal video instead [5]. It stacks many frames and sorts every pixel's values over time. It then splits the sorted data into uniform regions and picks the two best ones as the low and high reference. Prior knowledge from laboratory blackbody images helps it choose those two regions [5]. Because the sorting is done for all pixels at once, the gain and offset of the whole sensor come out in a single step [5]. Our existing code implements a two-point method of this kind, and we used it to compute the gain and offset tables for our FPGA designs.

Code (Python version used in our tests): [GitHub, cipherKT/NUC, twoPointNUC.py](https://github.com/cipherKT/NUC/blob/3bae9605f357695f10b98055f0c30237f929f845/algorithms/twoPointNUC.py#L5)

![](figures/05_two_point.png)

*Figure 5. How Real-Time Two-Point works: two reference levels are found inside the video itself.*

#### 1.2.6 Multi-Segment Statistical

A detector's response is not a perfect straight line, especially at very low and very high signal levels [6]. A single gain and offset per pixel cannot fix those ends. This method first sorts the values of every pixel across all images. It then finds several regions where the response is close to linear and fits a separate straight piece to each, like drawing a curve with short straight segments [6]. This gives each pixel a correction that also works near the ends of its range. It corrects both kinds of non-uniformity at once: the noise from the detectors themselves and the noise from the readout circuits [6].

Code (Python version used in our tests): [GitHub, cipherKT/NUC, multiSegmentNUC.py](https://github.com/cipherKT/NUC/blob/3bae9605f357695f10b98055f0c30237f929f845/algorithms/multiSegmentNUC.py#L6)

![](figures/06_multi_segment.png)

*Figure 6. How Multi-Segment Statistical works: each pixel gets a piecewise-linear correction.*

#### 1.2.7 Stripe-Aware Attention Network

Many sensors read out one column at a time, so their non-uniformity shows up as vertical stripes [7]. This deep-learning method removes them from a single image in two stages. First, one network removes the random grainy noise while keeping the stripes, so that the stripes become clear again. Then a second network uses "column-wise stripe attention": it looks along the whole length of a column to tell a real vertical object, such as a pole or a wall edge, from a stripe [7]. The authors report that the method works well across many different kinds of infrared scenes [7].

Code: no public code was found for this paper. Paper: [doi.org/10.1109/TMM.2025.3535366](https://doi.org/10.1109/TMM.2025.3535366)

![](figures/07_stripe_aware_attention.png)

*Figure 7. How the Stripe-Aware Attention Network works: denoise first, then remove stripes column by column.*

#### 1.2.8 Low-Rank Approximation

This method also works on a single image, but it uses mathematics instead of a trained network [8]. It runs in two stages. First, it removes stripes by solving an optimisation problem built on the fact that stripes run in one direction, while real image detail does not. The problem is solved step by step with the ADMM method. Second, it removes the remaining background noise with "low-rank" approximation [8]. Small patches of a real image look alike, so they can be described with only a few patterns, while noise cannot. Keeping only those few main patterns, found with a singular value decomposition, leaves the clean image behind [8]. The authors share their code and data online [8].

Code (by the authors, MATLAB): [GitHub, ImageVisioner/InfraredNUC](https://github.com/ImageVisioner/InfraredNUC)

![](figures/08_low_rank.png)

*Figure 8. How Low-Rank Approximation works: stripes are removed first, then the remaining noise.*

### 1.3 Bad Pixel Replacement (BPR)

A few detectors in every sensor are faulty: they are stuck dark, stuck bright, or respond very differently from their neighbours. These "bad" (or "blind") pixels show up as isolated dots that do not belong to the scene [11]. BPR finds them and replaces each one with a better estimate. We studied two recent algorithms, both published by IEEE.

#### 1.3.1 3-D Network for Non-Uniformity and Bad Pixel Correction (Wang et al., 2025)

This method treats a bad pixel as an extreme case of the same per-pixel error that NUC fixes, so it corrects both at once [10]. It looks at seven consecutive frames together. One 3-D neural network estimates every pixel's gain correction, and a second one then estimates the offset correction. A pixel's true correction is the same in every frame, while a small moving target sits in a different place in each frame. So, for every pixel, the method throws away the highest and lowest of the seven estimates and averages the rest [10]. This stops faint targets from being erased as noise. The final image is again raw × gain + offset, the same formula our FPGA uses. The network was trained on 35,000 simulated examples. On two real infrared videos (500 and 399 frames) it corrected the bad pixels while keeping dim targets visible [10]. The authors note one limit: bad pixels do not fully follow their noise model, so the averaging step makes bad-pixel correction slightly weaker than it could be [10].

Code (by the authors, Python, with the trained model): [GitHub, TeliangWang/BPNUC-OS3DNet](https://github.com/TeliangWang/BPNUC-OS3DNet)

![](figures/09_bpr_wang_3d_network.png)

*Figure 9. How the 3-D network of Wang et al. corrects non-uniformity and bad pixels over seven frames.*

#### 1.3.2 HybrMamba (Zhang et al., 2026)

HybrMamba is a neural network that cleans an infrared image of bad pixels, stripes and background noise in one pass [11]. Bad pixels are handled first, by a small block at the front called the "gated physical prior head". It runs a 3 × 3 median filter over the image, which wipes out isolated dots. A small learned "gate" then compares each pixel with that median-filtered version. Where the two differ strongly, which is typical of a bad pixel, the output takes the median value. Everywhere else it keeps the original pixel. The block therefore fixes bad pixels without blurring the whole image [11]. The rest of the network removes stripes, finding them with a Fourier transform, and restores fine detail. The model is small: 0.33 million parameters [11]. Trained on 10,742 images from the FLIR v2 dataset, it reaches a PSNR of 36.04 dB on FLIR v2 and 39.25 dB on CVC-14, a dataset it never saw during training. It also worked on 200 real images with no retraining [11].

Code: no public code was found for this paper. Paper: [doi.org/10.1109/JSEN.2026.3729000](https://doi.org/10.1109/JSEN.2026.3729000)

![](figures/10_bpr_hybrmamba_gph.png)

*Figure 10. How the gated physical prior head of HybrMamba replaces bad pixels with a median value.*

## 2. Dataset Description

We test on the **BU-TIV** (Thermal Infrared Video) benchmark from Boston University [9]. It is a public collection of real thermal videos recorded for tracking and counting tasks. All frames are stored as raw 16-bit PNG images [9]. We use the clip **Davis 2008, sequence 2, camera B**: bats flying against the evening sky. It has 200 frames of 640 × 512 pixels, and the raw values fall roughly between 3,200 and 5,000 counts. The large, plain sky makes leftover sensor noise easy to see. All our experiments use the 256 × 256 centre of each frame. A full frame and its correction tables do not fit in the FPGA's on-chip memory, and using the same part in software keeps the two comparable. The same clip is used for the NUC tests and for the BPR tests. Dataset link: [csr.bu.edu/BU-TIV/BUTIV.html](https://csr.bu.edu/BU-TIV/BUTIV.html)

## 3. Experimental Setup

### 3.1 Performance Analysis on Software

All tests in this section ran on a laptop, in Python. No FPGA was used. The laptop has an AMD Ryzen 7 7840HS processor and 16 GB of RAM, and the programs use Python 3.12, NumPy and OpenCV. The graphics card was not used.

**Data split.** The first 100 frames of the clip are used for calibration or warm-up. The scores come from 20 frames of the second half (every 5th frame), and they are the same 20 frames for every algorithm.

**Known-noise tests.** To measure an error, we need to know the correct image. We therefore take the recorded clip as the correct image, add a noise pattern that we know, and check how well each algorithm brings the clip back. The pattern is the same in every frame, like real fixed-pattern noise. There are three levels:

- **Low:** each pixel's gain is changed by up to ±5%, and its offset by a random amount with a standard deviation of about 22 counts. These are the low-noise values of Wang et al. [10].
- **High:** gain up to ±15%, offset standard deviation about 108 counts. These are the high-noise values of Wang et al. [10].
- **Stripes:** every column gets its own offset, between 0 and 165 counts. This is the stripe strength in the published code of Liu et al. [8].

**Real-clip test.** We also run every algorithm on the clip exactly as it was recorded. There is no correct image here, so we measure only how much fixed pattern is left.

**Algorithms tested.** We ran algorithms 1 to 6 using the Python code linked in Section 1.2. The Multi-Segment code gives one correction per row, so we ran it in a way that gives one per pixel. For Two-Points, pixels whose value hardly changes in the calibration frames get an offset correction only. Low-Rank Approximation is our own Python version of the authors' MATLAB code, and we have not yet checked it number by number against the original. Stripe-Aware Attention was not run, because we found no public code or trained model for it.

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

**The LMS family gives the best result on this clip.** Adaptive LMS is best for low and high noise, and Gated LMS is best for stripes. Standard LMS is close behind, but it leaves dark trails behind the bats (Figure 11). This is the ghosting described in Section 1.2. The trails are much weaker with Adaptive and Gated LMS.

**Two-Point and Multi-Segment remove the noise but also flatten the sky.** Table 3 splits the error into parts. These two leave the least fixed noise (about 3.5 counts, against 20.9 before correction), but their background error is about 43 counts. They assume that every pixel sees the same range of values over time. Here the camera does not move, so the sky is always brighter at the bottom of the image, and the algorithms treat this as noise. On the low-noise test their PSNR is even lower than with no correction, and Constant Statistics has the same problem. We checked this by running Two-Point and Multi-Segment on the clip with no noise added: they still reached only about 26 to 27 dB. A moving camera or a more varied scene should help, but we have not tested this.

![](../bench_software/nuc_high.png)

*Figure 11. High-noise test, frame 150. All images use the same brightness range.*

![](../bench_software/nuc_stripes.png)

*Figure 12. Stripe test, frame 150. All images use the same brightness range.*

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

*Table 4. Results of the classic BPR methods with 328 bad pixels added. The last column is for the weak-pixel test. A dash (–) means the method does not search for bad pixels, so there is nothing to count.*

![](../bench_software/bpr.png)

*Figure 13. BPR test, frame 150. Top row: stuck pixels. Bottom row: weak pixels.*

**Finding bad pixels once from 100 frames works best.** It found all 328 bad pixels in both tests and changed no good pixel. A bad pixel stays in the same place while the bats move, so using many frames separates the two. Wang et al. use the same idea with seven frames [10].

**Working on one frame at a time damages the bats.** Small bright bats look like bad pixels in a single frame. The per-frame method changed about 800 good pixels in every frame and missed about a quarter of the weak bad pixels. The median on every pixel also blurs the image. For weak pixels, both of these methods gave a lower PSNR than no correction at all.

### References

[1] J. G. Harris and Y.-M. Chiang, "Nonuniformity correction of infrared image sequences using the constant-statistics constraint," IEEE Trans. Image Process., vol. 8, no. 8, pp. 1148–1151, 1999, doi: 10.1109/83.777098.

[2] D. A. Scribner, K. A. Sarkady, M. R. Kruer, J. T. Caulfield, J. D. Hunt and C. Herman, "Adaptive nonuniformity correction for IR focal-plane arrays using neural networks," Proc. SPIE, vol. 1541, pp. 100–109, 1991, doi: 10.1117/12.49324.

[3] E. Vera and S. Torres, "Fast adaptive nonuniformity correction for infrared focal-plane array detectors," EURASIP J. Adv. Signal Process., vol. 2005, no. 13, Art. no. 560759, 2005, doi: 10.1155/ASP.2005.1994.

[4] R. C. Hardie, F. Baxley, B. Brys and P. Hytla, "Scene-based nonuniformity correction with reduced ghosting using a gated LMS algorithm," Opt. Express, vol. 17, no. 17, pp. 14918–14933, 2009, doi: 10.1364/OE.17.014918.

[5] L. Wang, J. Zhou, S. Liao, Y. Wang, S. Li and Y. Xia, "A real-time two-point non-uniformity correction method for infrared images based on prior knowledge," IEEE Photon. J., vol. 18, no. 1, Art. no. 7800209, 2026, doi: 10.1109/JPHOT.2025.3580104.

[6] L. Dandan, D. Xiang, C. Mengyang, M. Chao and S. Dexin, "Nonuniformity correction method of infrared detector based on statistical properties," IEEE Photon. J., vol. 16, no. 2, Art. no. 7800408, 2024, doi: 10.1109/JPHOT.2024.3367997.

[7] K. Wu, J. Huang, Y. Ma, F. Fan and J. Ma, "Universal infrared image nonuniformity correction via stripe-aware attention network," IEEE Trans. Multimedia, vol. 27, pp. 3383–3398, 2025, doi: 10.1109/TMM.2025.3535366.

[8] C. Liu, H. Li, M. Li, L. Deng, M. Dong and L. Zhu, "Multistage nonuniformity correction pipeline for single-frame infrared images based on hybrid high-order directional and low-rank prior information," IEEE Sensors J., vol. 26, no. 4, pp. 6201–6215, 2026, doi: 10.1109/JSEN.2025.3556728.

[9] Z. Wu, N. Fuller, D. Theriault and M. Betke, "A thermal infrared video benchmark for visual analysis," in Proc. 10th IEEE Workshop Perception Beyond the Visible Spectrum (PBVS), Columbus, OH, USA, 2014.

[10] T. Wang, W. An, Z. Lin, M. Li, K. Li, Q. Yin and W. Zhou, "Nonuniformity and bad pixel correction based on 3-D network with oversmoothing suppression," IEEE Trans. Geosci. Remote Sens., vol. 63, Art. no. 5608417, 2025, doi: 10.1109/TGRS.2025.3527237.

[11] M. Zhang, L. Zheng, T. Gao, J. Zhang and W. Xu, "HybrMamba: A frequency-aware spatial collaborative network with gated physical prior head for infrared image denoising," IEEE Sensors J., vol. 26, no. 20, pp. 30996–31012, 2026, doi: 10.1109/JSEN.2026.3729000.
