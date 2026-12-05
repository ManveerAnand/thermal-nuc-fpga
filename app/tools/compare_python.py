"""Checks the C++ core against the Python reference on the same clip.
usage: python compare_python.py <frame folder> <bench out folder>
Needs thermal_bench run first with an out folder (it writes lms_basic_corrected_100.f32)."""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "software"), str(ROOT / "reference/NUC/algorithms")]
from bench_bpr import detect, replace  # noqa: E402
from lmsSBNUC import AdaptiveLMSSBNUC  # noqa: E402

LO, HI = 3200.0, 4300.0
frames, out = Path(sys.argv[1]), Path(sys.argv[2])
paths = sorted(str(p) for p in frames.rglob("*") if p.suffix.lower() in (".png", ".tif", ".tiff"))[:101]
clip = np.stack([cv2.imread(p, cv2.IMREAD_UNCHANGED)[16:496].astype(np.float64) for p in paths])

bad = detect(np.median(clip[:100], 0), 10)
fixed = [replace(f, bad) for f in clip]
lms = AdaptiveLMSSBNUC(K=0.1, M_scale=10, sigma=5)
import contextlib, io  # noqa: E401,E402
with contextlib.redirect_stdout(io.StringIO()):  # the reference prints a line per frame
    py = lms.run([((f - LO) / (HI - LO)).astype(np.float32) for f in fixed])[100] * (HI - LO) + LO

cpp = np.fromfile(out / "lms_basic_corrected_100.f32", np.float32).reshape(py.shape)
diff = np.abs(cpp - py)
print(f"bad pixels (python, 10 sigma): {int(bad.sum())}")
print(f"frame 100 after BPR+LMS, raw counts: max diff {diff.max():.4f}, mean diff {diff.mean():.5f}, "
      f"signal std {py.std():.1f}")
assert diff.max() < 0.5, "C++ and Python disagree by more than half a count"
print("OK: C++ matches Python")
