# thermal-nuc-fpga

**Cleaning up thermal-camera images on an FPGA board, and proving the board gets every pixel right.**

A thermal camera's raw picture is covered in stripes and blotches, because every pixel of its sensor
responds a little differently. This project fixes that (**NUC**), boosts the contrast (**CLAHE**), and
runs both on a **Digilent Nexys A7-100T** FPGA board. The board's output matches the PC's
calculation exactly, and the board does a frame in **0.655 ms** (NUC) or **1.642 ms** (NUC + CLAHE).

![Raw frame beside the FPGA's corrected frame](docs/stream/frame_100.png)
*Left: raw sensor frame (note the vertical stripes). Right: the same frame after NUC, computed by the FPGA.*

**Contents:**
[The problem](#1-the-problem-in-simple-words) ·
[Words used here](#2-words-used-in-this-repo) ·
[How it works](#3-how-it-works) ·
[The three FPGA designs](#4-the-three-fpga-designs) ·
[Results](#5-results) ·
[What is where](#6-what-is-where) ·
[How to run things](#7-how-to-run-things) ·
[Status](#8-status-done-and-open) ·
[Credits](#9-credits-and-history)

---

## 1. The problem in simple words

- **Thermal cameras see heat, not light.** Each pixel is a tiny heat sensor (a microbolometer).
- **No two pixels are identical.** Facing the same flat, even scene, some pixels read a bit high,
  some a bit low, and some react more strongly than others. The result is a fixed pattern of stripes
  and blotches over every image. This is **fixed-pattern noise (FPN)**.
- **The fix is per-pixel arithmetic.** For each pixel we learn two numbers, a **gain** (how strongly
  it reacts) and an **offset** (how far off it is), and correct every reading:

  ```
  corrected = gain × raw + offset
  ```

- **Finding gain and offset is the hard part (calibration).** Our method looks at 200 frames of the
  scene and compares how each pixel behaves against the others.
- **Why an FPGA?** A camera makes frames continuously. An FPGA is a chip whose circuits you design
  yourself, so it can correct pixels at a fixed, predictable speed, close to the sensor and without
  a PC. The professor's target was **1/30 s per frame (30 fps)**. The board is 20–50× faster than that.

## 2. Words used in this repo

| Word | Meaning |
|---|---|
| **NUC** | Non-uniformity correction: `gain × raw + offset` per pixel, removing fixed-pattern noise |
| **FPN** | Fixed-pattern noise: the stripes and blotches that stay in the same place in every frame |
| **Calibration** | Working out each pixel's gain and offset. Done on the laptop for now (see Status) |
| **Two-point NUC** | The calibration method we use (from Kunj's code). It compares each pixel's dark and bright readings with its neighbours' |
| **CLAHE** | Contrast Limited Adaptive Histogram Equalisation: boosts contrast region by region, so dark and bright areas both stay visible |
| **FPGA** | Field-Programmable Gate Array: a chip whose internal wiring you define. You describe a circuit and it becomes that circuit |
| **Verilog / RTL** | The language we describe the circuits in (`fpga/rtl/*.v`) |
| **Vivado** | AMD's tool that turns Verilog into a **bitstream** (`.bit`), the file loaded into the FPGA |
| **Simulation** | Running the Verilog on the PC (with Icarus Verilog) to check it before using the real board |
| **BRAM** | The FPGA's on-chip memory blocks (135 × 36 Kb on our chip). Frames and gain/offset tables live here |
| **DSP** | Ready-made multiplier blocks inside the FPGA; they do the `gain × raw` |
| **UART** | A simple serial link; it goes over the board's USB cable. We run it at 2 Mbaud |
| **Clock / cycle** | The board ticks 100 million times per second (100 MHz). 1 cycle = 10 ns. We time the designs by counting cycles |
| **Pipeline** | Splitting the work into steps, like an assembly line, so a new pixel can start every cycle |
| **Q2.15** | How a fractional gain is stored as an integer: value × 32768, 18 bits (range 0 to 4) |
| **fps** | Frames per second |

## 3. How it works

![System diagram](docs/img/system_diagram.png)

1. **Data.** 200 raw 16-bit frames (640×512) from the BU-TIV thermal dataset, clip
   `davis-2008 seq2 camB` (bats against the sky). We use the 256×256 centre, because a full frame plus
   its tables does not fit in BRAM.
2. **Calibration on the laptop.** `fpga/python/export_mem.py` runs Kunj's two-point NUC on the 200
   frames and gets gain and offset for every pixel. It converts them to the integer formats the
   hardware uses and writes them into `fpga/gen/` as `.mem` files.
3. **Build.** Vivado reads the Verilog, the pin file (`fpga/constraints/`) and the `.mem` tables, and
   makes a bitstream. The tables are built into the FPGA's memory.
4. **Run.** The PC programs the board over USB. Then either the board shows the result on a VGA
   monitor (first design), or the PC streams frames to the board and gets corrected frames back
   (later designs).
5. **Check.** The PC computes the same thing in Python (same integer arithmetic) and compares every
   pixel with what the board sent back.

![The board and the parts we use](docs/img/board_annotated.jpg)

## 4. The three FPGA designs

All three live in `fpga/rtl/` and were built and run on the real board.

| Design (file) | What goes in | What comes out | What it proved |
|---|---|---|---|
| **VGA demo** (`nuc_vga_top.v`) | One stored frame inside the FPGA | VGA monitor picture, 59.5 times a second. **SW0** switches raw / corrected. The 7-segment display shows the measured frame time | NUC works on the chip. But the input never changes: it is one still frame, not video |
| **Streaming NUC** (`nuc_uart_top.v`) | PC sends raw frames over USB | Corrected 16-bit frames + the FPGA's own cycle count, back to the PC | Real frame-by-frame processing, every pixel checked, exact timing |
| **Streaming NUC + CLAHE** (`nuc_clahe_top.v` + `uart.v`) | PC sends raw frames over USB | NUC → 8-bit → CLAHE frames + cycle counts | CLAHE on the FPGA, identical to OpenCV's `createCLAHE(clipLimit=2.0, tileGridSize=(8,8))` |

How a streamed frame travels: the PC sends byte `0xA5` and the frame. The FPGA stores it, processes
it and replies with `0x5A`, its cycle count and the result.

![NUC + CLAHE output from the board](docs/stream_clahe/frame_100.png)
*Left: raw frame. Middle: after NUC, scaled to 8 bits. Right: NUC + CLAHE output from the FPGA.*

## 5. Results

**On the board (200 frames of 256×256, 100 MHz clock):**

| Design | FPGA time per frame | Frames per second (FPGA alone) | Correctness | FPGA resources used |
|---|---|---|---|---|
| NUC | 65,540 cycles = **0.655 ms** | ~1,526 | 13,107,200 pixels, **0 wrong** | 242 LUTs, 92 of 135 BRAM, 1 DSP |
| NUC + CLAHE | 164,239 cycles = **1.642 ms** | ~609 | **0 pixels** differ from OpenCV | 667 LUTs, 114 of 135 BRAM, 5 DSP |

Two honest limits:
- **The USB link is the bottleneck.** Sending a frame each way takes much longer than processing it,
  so the full PC → board → PC loop runs below 1 fps. The FPGA times itself with its own counter, so the
  numbers above are the chip's real speed.
- **For CLAHE alone, the laptop is faster** at this small size (about 0.06 ms in OpenCV). The FPGA's
  advantage is a fixed, predictable time per frame next to the sensor, without a PC.

**The 6 NUC algorithms in Kunj's code, compared on the same frames** (lower = cleaner; raw is 0.414%):

| Algorithm | Leftover pattern noise | Column stripes |
|---|---|---|
| Two-point + our safeguard (**used on the FPGA**) | **0.133%** | **0.019%** |
| LMS standard / adaptive | 0.469% | 0.041% |
| Multi-segment | 0.452% | 0.412% |
| Two-point, original | 1.318% | 0.110% |
| LMS gated | 1.682% | 0.307% |
| Constant-statistics | 1.786% | 0.426% |

![All algorithms side by side](docs/img/bench_grid.png)

"Leftover pattern noise" is our own measure: the part of the image that stays the same over time
after a light blur is removed, as a % of the brightness range. Details are in the reports in `docs/`.

## 6. What is where

```
thermal-nuc-fpga/
├── README.md              this file
├── DECISIONS.md           why we chose what we chose (read this to explain the project)
├── requirements.txt       Python packages
│
├── fpga/                  everything for the board
│   ├── rtl/                  the circuits, in Verilog
│   │   ├── nuc_vga_top.v        design 1: NUC on one stored frame → VGA monitor + 7-segment timer
│   │   ├── nuc_uart_top.v       design 2: frames in/out over USB, NUC, cycle counter
│   │   ├── nuc_clahe_top.v      design 3: NUC → 8-bit → CLAHE, over USB
│   │   └── uart.v               serial send/receive blocks (used by design 3)
│   ├── constraints/          which FPGA pin connects to what (clock, switches, VGA, USB)
│   │   ├── nexys_a7.xdc         for design 1
│   │   └── nuc_uart_top.xdc     for designs 2 and 3
│   ├── gen/                  generated tables for the 100T board: raw.mem, gain.mem, offset.mem,
│   │                         params.vh (scaling constants), part.txt (chip name), expected_*.png
│   ├── gen_50t/              the same for the smaller Nexys A7-50T board (128×128)
│   ├── python/               PC-side tools
│   │   ├── export_mem.py        calibration: runs Kunj's two-point NUC, writes gen/
│   │   ├── stream_test.py       board test: streams frames, checks every pixel, writes results + video
│   │   ├── clahe_model.py       integer CLAHE that matches OpenCV exactly (used for checking)
│   │   └── bench_all.py         runs and scores all 6 NUC algorithms
│   ├── sim/                  simulation tests (run on the PC, no board)
│   │   ├── tb.v + check_sim.py                  design 1
│   │   ├── tb_uart.v + make_uart_test.py        design 2
│   │   └── tb_clahe.v + make_clahe_test.py      design 3
│   ├── build.tcl             Vivado: Verilog → bitstream
│   ├── program.tcl           Vivado: load a bitstream into the board
│   └── README.md             step-by-step guide for design 1 (VGA demo) for the person with Vivado
│
├── app/                   the PC application (next step, not started)
│
├── docs/                  everything we handed in, plus the results
│   ├── Thermal_NUC_on_FPGA_Report.pdf   main report for the professor (9 pages)
│   ├── WORK DONE TILL NOW .pdf          handover: the whole story, with a glossary (8 pages)
│   ├── NUC_FPGA_Report_2page.pdf        first 2-page report
│   ├── NUC_FPGA_Timing_Report.pdf, NUC_FPGA_Draft_All6.pdf, NUC_FPGA_Report.docx   other versions
│   ├── *.html                           sources of the PDFs (edit these, then print to PDF)
│   ├── img/                             figures: board photos, diagrams, screenshots
│   ├── stream/, stream_clahe/           board results: per-frame timing (json), frames, videos
│   ├── bench/                           results of the 6-algorithm comparison
│   └── annotate_board.py, annotate_pins.py   draw the labels on the board photos
│
├── reference/             Kunj's original code, unchanged copies (see reference/README.md)
│   ├── NUC/                  Python: the 6 NUC algorithms
│   └── Thermal_app/          C++/OpenCV viewer (Linux)
│
└── data/                  NOT in git: the thermal frames (download, see below)
```

## 7. How to run things

All commands are run from the repo folder in PowerShell, unless a step says otherwise.

**Setup (once per PC):**
```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```
Simulation needs [Icarus Verilog](https://bleyer.org/icarus/). Building and programming the board
needs Vivado (we use 2026.1 with the free licence).

**Data:** download the BU-TIV dataset from https://csr.bu.edu/BU-TIV/BUTIV.html and put the 200 raw
PNGs of `davis-2008 seq2 camB` in `data/davis_seq2_camB/camB/seq2/`. You only need this to
recalibrate or run the board test. The tables in `fpga/gen/` are already in the repo.

**Calibrate (rewrite `fpga/gen/`):**
```powershell
.venv\Scripts\python -I fpga\python\export_mem.py --data data\davis_seq2_camB\camB\seq2 --board 100t
```

**Simulate:**

Design 1, run from `fpga\gen`. Expect "0 mismatching pixels".
```powershell
iverilog -g2005 -I . -o ..\sim\tb.vvp ..\sim\tb.v ..\rtl\nuc_vga_top.v
vvp -n ..\sim\tb.vvp +sw=1
..\..\.venv\Scripts\python ..\sim\check_sim.py sim_frame.txt expected_sw1.png
```

Design 2. This makes a small test case in `fpga\out\t_uart` (`out\` is not in git). Every byte should match.
```powershell
.venv\Scripts\python fpga\sim\make_uart_test.py fpga\out\t_uart
cd fpga\out\t_uart
iverilog -g2005 -I . -o tb.vvp ..\..\sim\tb_uart.v ..\..\rtl\nuc_uart_top.v
vvp -n tb.vvp
```

Design 3, with the same pattern:
```powershell
.venv\Scripts\python fpga\sim\make_clahe_test.py fpga\out\t_clahe --bits 4
cd fpga\out\t_clahe
iverilog -g2005 -I . -o tb.vvp ..\..\sim\tb_clahe.v ..\..\rtl\nuc_clahe_top.v ..\..\rtl\uart.v
vvp -n tb.vvp
```

**Check the CLAHE model against OpenCV:**
```powershell
.venv\Scripts\python -I fpga\python\clahe_model.py --selftest
```

**Build a bitstream** (5–15 min). Run from `fpga\`; the output goes to `fpga\out\`.
```powershell
vivado -mode batch -source build.tcl -tclargs gen nuc_uart_top
```
Use `nuc_clahe_top` for design 3, or no arguments for design 1.

**Program the board.** Set jumper JP3 to USB, plug the cable into the PROG port, and switch the board on.
```powershell
vivado -mode batch -source program.tcl -tclargs out/nuc_uart_top/nuc_uart_top.bit
```

**Board test (designs 2 and 3).** Find the COM port in Device Manager; ours was COM12. Add `--clahe` for design 3.
```powershell
.venv\Scripts\python -I fpga\python\stream_test.py --port COM12 --data data\davis_seq2_camB\camB\seq2 --out docs\stream --frames 200
```

**Compare the 6 algorithms:**
```powershell
.venv\Scripts\python -I fpga\python\bench_all.py --data data\davis_seq2_camB\camB\seq2 --out docs\bench
```

## 8. Status: done and open

**Done (Nov 2026):**
- [x] NUC on the FPGA with a VGA monitor (design 1), shown to the professor
- [x] Frames streamed to the board and back, every pixel checked, timed on-chip (design 2)
- [x] CLAHE on the FPGA, identical to OpenCV (design 3)
- [x] All 6 algorithms compared; reports and handover written (`docs/`)

**Open:**
- [ ] **Calibration on the FPGA.** The professor wants this; it is currently done on the laptop.
      Options sent to him: A = two-point using the board's DDR2 memory, B = constant-statistics,
      C = LMS. Waiting for his choice.
- [ ] **PC application** (`app/`), working directly with the board.
- [ ] A faster link than UART, so the full loop can reach 30 fps.
- [ ] Rebuild design 1 with the memory fix found in design 2 (design 1 uses far more logic than
      it needs: 18,824 LUTs against 242 in design 2).
- [ ] Test on a second dataset.

## 9. Credits and history

- **Kunj Thakkar** ([cipherKT](https://github.com/cipherKT)) started the project: the 6 NUC
  algorithms in Python ([NUC](https://github.com/cipherKT/NUC)) and a C++ viewer
  ([Thermal_app](https://github.com/cipherKT/Thermal_app)). Exact copies are in `reference/`. His code
  had no FPGA part; everything in `fpga/` was built from scratch in November 2026.
- Dataset: **BU-TIV**, Boston University (https://csr.bu.edu/BU-TIV/BUTIV.html).
- Kunj's repositories have no licence file, so ask him before making this repository public.
- The full story of what was done and how: `docs/WORK DONE TILL NOW .pdf`. Reasons behind each choice:
  `DECISIONS.md`.
