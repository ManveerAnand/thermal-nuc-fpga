# Design 1: NUC demo on a VGA monitor (Nexys A7)

> This guide covers the first design only (`rtl/nuc_vga_top.v`). For the whole project, the streaming
> designs, results and all commands, see the main [README](../README.md).

The FPGA applies **non-uniformity correction** to a real thermal frame, live, pixel by pixel:

```
corrected = gain[pixel] x raw[pixel] + offset[pixel]
```

The frame plus per-pixel gain/offset live in the FPGA's block RAM. Every 1/60 s the
design reads them, does the multiply-add in DSP hardware and draws the result on a VGA monitor.
Gain/offset were computed offline by the senior's two-point scene-based NUC (`NUC_repo`) from
200 raw frames of BU-TIV `davis-2008 seq2 camB` (bats against the sky).

| Pane | Shows |
|---|---|
| Left | raw sensor frame (note the vertical streaks = fixed-pattern noise) |
| Right, **SW0 down** | the same raw frame |
| Right, **SW0 up** (LED0 on) | NUC-corrected frame: streaks and brightness gradient gone |

Exactly what the monitor should show: `gen/expected_sw0.png` and `gen/expected_sw1.png`.

---

## For the person with Vivado

**Bring:** the Nexys A7, its micro-USB cable, a VGA monitor + VGA cable (or an *active*
VGA→HDMI adapter), and this whole folder. Copy the folder to a path **without spaces**,
e.g. `C:\nuc_demo` (Vivado can trip over spaces).

### 0. Which chip? (decides one word below)
Read the big chip in the middle of the board: `XC7A100T…` → use **gen** (default).
`XC7A50T…` → use **gen_50t** (smaller 128x128 image shown 2x, because the 50T has less RAM).

### 1. Build the bitstream (about 5-15 min, no board needed)
Start menu → **Vivado 20xx Tcl Shell** (you are already inside Vivado there), then:
```
cd C:/nuc_demo
source build.tcl
```
(50T board: `set argc 1; set argv gen_50t; source build.tcl`.
From a normal command prompt instead: `vivado -mode batch -source build.tcl [-tclargs gen_50t]`.)
Afterwards, program from the same shell with `source C:/nuc_demo/program.tcl`.

Success = last line `### DONE: .../out/nuc_demo.bit`. If it prints `WARNING: timing NOT met`,
send us `out/timing.txt`; the bitstream will most likely still work, since each pixel has 4 clock cycles.

### 2. Set up the board
1. Jumper **JP3** (near the power jack) on **USB**.
2. Micro-USB into the port labelled **PROG** (J6) → PC.
3. VGA cable → monitor, monitor input set to VGA.
4. Power switch (**SW16**) ON. The JP1 mode jumper doesn't matter; JTAG works in any mode.

### 3. Program the FPGA
```
vivado -mode batch -source program.tcl
```
Or with the GUI: Vivado → **Open Hardware Manager** → **Open Target → Auto Connect** →
**Program Device** → choose `out/nuc_demo.bit` → Program.
The **DONE** LED lights when configured. (Needs Vivado 2020.1 or newer for program.tcl;
older versions: use the GUI route.)

### 4. Demo
Flip **SW0** up and down: LED0 follows it and the right pane switches between raw and corrected.

The **7-segment display** shows what the board itself measures (LED1 follows SW1):

| SW1 | Display | Meaning |
|---|---|---|
| down | `F  16800` | frame period in µs, timed with the 100 MHz clock between VGA_VS pulses (16.8 ms = 59.5 fps) |
| up | `P  65536` | pixels NUC-corrected in the last frame (`P 0` while SW0 is down) |

The design is lost at power-off (that's normal). Just program again.

**Troubleshooting:** "No signal" → check the monitor's input source and that the adapter is
*active* VGA→HDMI. Vivado can't see the board → try another USB cable/port; the cable driver
installs with Vivado ("Install Cable Drivers" option).

---

## For our team: regenerating the data

```
python -I fpga/python/export_mem.py --data <folder of raw 16-bit PNGs> --board 100t
```
`--board 50t` → write into `--out fpga/gen_50t`. Other options: `--frame N`, `--min-spread`.

Simulate (Icarus Verilog), run from `gen/`:
```
iverilog -g2005 -I . -o ../sim/tb.vvp ../sim/tb.v ../rtl/nuc_vga_top.v
vvp -n ../sim/tb.vvp +sw=1
python ../sim/check_sim.py sim_frame.txt expected_sw1.png     # expect 0 mismatching pixels
```

### What is verified, what isn't
- ✅ Pins: from Digilent's official `Nexys-A7-100T-Master.xdc`.
- ✅ Fixed-point hardware math vs the float NUC: max error 1.5 counts (out of ~3200-5000).
- ✅ RTL simulation, 100T and 50T, SW0 on and off: **0 mismatching pixels** against the expected
  screens, with the picture rebuilt only from HS/VS like a monitor does.
- ✅ Built in Vivado and shown working on the 100T board with a monitor (Nov 2026). The 50T variant
  was simulated but never built.
- ⚠️ **Change to the senior's algorithm:** on this clip, pixels that barely changed over the
  sequence (empty sky) got gains of up to 207, which ruined the 256x256 image. The exporter gives
  those pixels offset-only correction (gain = 1); 11,303 of 65,536 pixels for the 256 crop.
  `--min-spread 0` reproduces the original algorithm exactly. `NUC_repo` itself is unchanged.

### Design notes
- 100 MHz board clock, 25 MHz pixel enable, 640x480@60, 7-stage pipeline (`rtl/nuc_vga_top.v`).
- Gain: unsigned Q2.15 in 18 bits (range 0..4). Offset: signed 18-bit counts. Raw: 16-bit.
- Display: 4 bits per colour (the board's VGA DAC limit) → 16 grey levels; window = 1st..99th percentile.
- Only one frame fits in BRAM. Video needs the DDR2 or streaming over USB-UART (done in designs 2 and 3).
