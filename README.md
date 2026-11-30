# thermal-nuc-fpga

Cleaning up thermal-camera images on an FPGA board.

- A thermal camera's pixels each read a little differently, which shows up as stripes and fixed
  patterns. **NUC** (non-uniformity correction) fixes each pixel with `corrected = gain × raw + offset`.
- **CLAHE** then boosts contrast so the image is easier to see.
- Both run on a **Digilent Nexys A7-100T** FPGA board, and the results match the PC exactly.

The project started with Kunj Thakkar's Python and C++ code (see `reference/`).
`DECISIONS.md` explains why things are the way they are.

## Folders

| Folder | What is inside |
|---|---|
| `fpga/` | Everything for the board: Verilog circuits (`rtl/`), pin files (`constraints/`), tests (`sim/`), PC-side Python tools (`python/`), build scripts. Its own README has the commands. |
| `app/` | PC application (next step, not started) |
| `docs/` | Reports given to the professor, the handover PDF, images, board results, videos |
| `reference/` | Kunj's original code, unchanged |
| `data/` | Thermal video frames. **Not in git**: download from BU-TIV, https://csr.bu.edu/BU-TIV/BUTIV.html |

## Setup on a new PC

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

FPGA builds need Vivado (we use 2026.1 with the free licence); see `fpga/README.md`.

## Results so far (on the board, 200 frames, 256×256)

| Design | Time per frame on the FPGA | Correct? |
|---|---|---|
| NUC (`fpga/rtl/nuc_uart_top.v`) | 0.655 ms (~1,526 fps) | 0 wrong pixels |
| NUC + CLAHE (`fpga/rtl/nuc_clahe_top.v`) | 1.642 ms (~609 fps) | 0 pixels differ from OpenCV |

The USB link to the PC is much slower (under 1 fps) than the FPGA itself.
