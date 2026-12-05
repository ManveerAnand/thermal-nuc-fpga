# Decisions log

Why things are the way they are, one entry per decision. Add new ones at the bottom.
Format: **what we chose**, why, and what we gave up.

---

### 1. Two-point NUC, with a safeguard (Nov 2026)
**Chose:** Kunj's two-point method to compute gain and offset per pixel. Pixels that barely change
(for example, plain sky) get offset only.
**Why:** It gave the lowest leftover noise of all 6 methods (0.133%, see `docs/`). Without the
safeguard, some sky pixels got gain up to 207, which creates bright spots.
**Gave up:** It needs many frames up front, so calibration runs on the laptop, not the FPGA (see 5).

### 2. 256×256 centre crop of the 640×512 frames
**Why:** A full frame plus its gain/offset tables does not fit in the FPGA's on-chip memory (BRAM).
**Gave up:** The full frame would need the board's DDR2 memory, which is more work.

### 3. Frames over USB (UART) instead of a monitor
**Why:** The VGA monitor was no longer available, and the professor asked whether data goes back to
the PC. Now the PC sends a frame, the FPGA corrects it, and the PC checks every pixel.
**Gave up:** The USB-UART link is slow (under 1 fps), so we time the FPGA with its own clock counter.

### 4. CLAHE matches OpenCV exactly
**Why:** "0 pixels differ from OpenCV" is easy to prove and easy to explain.
**Note:** On a 256×256 image the laptop's CPU is still faster. We say this openly in the reports.

### 5. Calibration still on the laptop (open)
The professor wants calibration on the FPGA. Options sent to him:
A = two-point using DDR2, B = constant-statistics, C = LMS. **Waiting for his choice.**

### 6. One git repository, private on GitHub (30 Nov 2026)
**Why:** Keeps all work in one place with history and a backup, so we can show what changed and when.
- Kunj's code is copied into `reference/` with credit and never edited there.
- The dataset, Python environment and Vivado build output stay out of git (too big, and they can be
  rebuilt).

### 7. Two BPR algorithms for the write-up: Wang (TGRS 2025) and HybrMamba (Sensors J. 2026) (2 Dec 2026)
**Chose:** These two papers, which the professor already has. Draft in `docs/writeup/PhaseA_NUC_BPR.md`.
**Why:** The professor asked for IEEE papers only. A wide search found only these two thermal-camera
BPR papers in IEEE for 2025-26.
**Gave up:** Both use neural networks, so neither is easy to put on the FPGA. For the FPGA BPR step
we will likely use a simpler classic method (find bad pixels with a 3σ rule, replace each with the
mean of its 3×3 neighbours). That method is not decided yet.

### 8. App stack: C++17 + OpenCV + Qt 6 (4 Dec 2026, proposed, waiting for the professor)
**Chose:** One C++ program that takes raw frames from a folder now and from the ERNEST 6 later. Plan in
`app/App_Plan.pdf`.
**Why:** The camera's SDK and Kunj's viewer are both C++. Our Python Adaptive LMS takes 44-50 ms per
640×480 frame, and 60 fps allows only 16.7 ms.
**Gave up:** Flutter (Kunj's plan), which would be better if a phone app is the main goal.
**Also proposed:** shutter NUC as the default. On the full 640×480 frame with a fixed camera, Adaptive LMS
blurred the still trees (45% of the fine detail left after 100 frames). The earlier 256×256 crop did not
show this.

### 9. C++ core is fast enough for 60 fps on the laptop (5 Dec 2026)
**Found:** BPR + Adaptive LMS + AGC takes 10.6-11.9 ms per 640×480 frame, 13.7-15.0 ms with every
display option on (budget 16.7 ms at 60 fps). It gives the same output as the Python code. Numbers in
`app/README.md`.
**How:** BPR fixes only the listed bad pixels instead of filtering the whole frame (6 ms to 1 ms), and
the LMS update is one pass over the frame instead of ten (16 ms to 9 ms).
**Still open:** the Qt window, the camera feed, and speed on the Jetson.
