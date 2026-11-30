"""Test case for sim/tb_clahe.v (rtl/nuc_clahe_top.v): two frames to stream and the exact bytes the
FPGA must send back, the CLAHE part taken from OpenCV itself.
  small: python make_clahe_test.py <out> --bits 4                         (16x16, random NUC tables)
  real : python make_clahe_test.py <out> --gen ../gen --data <PNG folder>  (256x256, the real tables)
"""
import argparse
import os
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from clahe_model import nuc, to8  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("out")
ap.add_argument("--bits", type=int, default=4)
ap.add_argument("--gen", help="use this export folder's tables and window (256x256)")
ap.add_argument("--data", help="raw PNG folder, used with --gen")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(2)


def read_mem(path, bits, signed):
    v = np.array([int(l, 16) for l in open(path) if l.strip()], dtype=np.int64)
    return np.where(v >= 1 << (bits - 1), v - (1 << bits), v) if signed else v


if a.gen:
    for f in ("gain.mem", "offset.mem", "params.vh"):
        shutil.copy(os.path.join(a.gen, f), a.out)
    params = open(os.path.join(a.gen, "params.vh")).read()
    lo = int(params.split("CL_LO = ")[1].split(",")[0])
    mul = int(params.split("CL_MUL = ")[1].split(";")[0])
    g, o = read_mem(os.path.join(a.gen, "gain.mem"), 18, False), read_mem(os.path.join(a.gen, "offset.mem"), 18, True)
    n = int(round(np.sqrt(g.size)))
    files = sorted(f for f in os.listdir(a.data) if f.endswith(".png"))[:2]
    frames = []
    for fname in files:
        img = cv2.imread(os.path.join(a.data, fname), cv2.IMREAD_UNCHANGED)
        y0, x0 = (img.shape[0] - n) // 2, (img.shape[1] - n) // 2
        frames.append(img[y0:y0 + n, x0:x0 + n].astype(np.int64))
else:
    n = 1 << a.bits
    g = rng.integers(int(0.5 * 2**15), int(1.5 * 2**15), n * n)
    o = rng.integers(-3000, 3000, n * n)
    lo, mul = 2000, 30000
    with open(os.path.join(a.out, "params.vh"), "w") as f:
        f.write(f"localparam IMG_BITS = {a.bits};\nlocalparam integer CL_LO = {lo}, CL_MUL = {mul};\n")
    for name, arr in (("gain.mem", g), ("offset.mem", o)):
        with open(os.path.join(a.out, name), "w") as f:
            f.write("\n".join(f"{int(v) & 0x3FFFF:05x}" for v in arr) + "\n")
    frames = [rng.integers(1500, 4500, (n, n)) for _ in range(2)]
    frames[1][: n // 2] = 3000 + rng.integers(0, 3, (n // 2, n))  # a flat half: heavy clipping

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
tx, exp = [], []
for fr in frames:
    tx += [0xA5] + [b for v in fr.ravel() for b in (int(v) & 255, int(v) >> 8)]
    v8 = to8(nuc(fr.ravel(), g, o), lo, mul).reshape(n, n)
    exp += ["5a"] + ["xx"] * 12 + [f"{b:02x}" for b in clahe.apply(v8).ravel()]
with open(os.path.join(a.out, "uart_in.mem"), "w") as f:
    f.write("\n".join(f"{b:02x}" for b in tx) + "\n")
with open(os.path.join(a.out, "uart_expected.mem"), "w") as f:
    f.write("\n".join(exp) + "\n")
with open(os.path.join(a.out, "tb_params.vh"), "w") as f:
    f.write(f"localparam NIN = {len(tx)}, NOUT = {len(exp)};\n")
print(f"{len(frames)} frames of {n}x{n}: {len(tx)} bytes in, {len(exp)} bytes expected back")
