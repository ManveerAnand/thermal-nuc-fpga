"""Make a small test case for sim/tb_uart.v: a 16x16 image, random gain/offset (incl. values that
force clamping to 0 and 65535), two frames to stream, and the exact bytes the FPGA must send back.
usage: python make_uart_test.py <out dir>"""
import os
import sys

import numpy as np

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(1)
BITS, FRAMES = 4, 2
n = 1 << (2 * BITS)
GAIN_FRAC = 15  # must match rtl/nuc_uart_top.v

gain = rng.integers(int(0.4 * 2**15), 2**17, n)  # 0.4 .. 4.0 in Q2.15
off = rng.integers(-40000, 40000, n)
frames = [rng.integers(0, 65536, n) for _ in range(FRAMES)]
frames[0][:4] = [0, 65535, 1, 32768]  # extremes

with open(os.path.join(out, "params.vh"), "w") as f:
    f.write(f"localparam IMG_BITS = {BITS};\n")
for name, arr in (("gain.mem", gain), ("offset.mem", off)):
    with open(os.path.join(out, name), "w") as f:
        f.write("\n".join(f"{int(v) & 0x3FFFF:05x}" for v in arr) + "\n")

tx, exp = [], []
clamped = 0
for fr in frames:
    tx += [0xA5] + [b for v in fr for b in (int(v) & 255, int(v) >> 8)]
    cor = ((fr * gain) >> GAIN_FRAC) + off
    clamped += int(((cor < 0) | (cor > 65535)).sum())
    cor = np.clip(cor, 0, 65535)
    exp += ["5a"] + ["xx"] * 4 + [f"{b:02x}" for v in cor for b in (int(v) & 255, int(v) >> 8)]
with open(os.path.join(out, "uart_in.mem"), "w") as f:
    f.write("\n".join(f"{b:02x}" for b in tx) + "\n")
with open(os.path.join(out, "uart_expected.mem"), "w") as f:
    f.write("\n".join(exp) + "\n")
print(f"{FRAMES} frames of {n} pixels, {len(tx)} bytes in, {len(exp)} bytes expected back, {clamped} clamped pixels")
