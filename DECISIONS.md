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
