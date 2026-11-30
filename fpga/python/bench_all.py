"""Run all six NUC_repo algorithms (plus the FPGA's two-point variant) on the same
crop, time them, and score them. Writes bench.json and bench_grid.png into --out.

Algorithms run with NUC_repo main.py defaults (no hyper-parameter search).
Quality is scored on percentile-normalised frames so algorithms with different
output units (raw counts, [0,1], z-score) are comparable.
"""
import argparse
import contextlib
import io
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from export_mem import two_point_calibration  # noqa: E402


def norm(f):
    lo, hi = np.percentile(f, [1, 99])
    return np.clip((f - lo) / max(hi - lo, 1e-12), 0, 1)


def residual_fpn(seq):
    """Residual fixed-pattern noise, % of dynamic range (lower is better).
    FPN is fixed in time while the scene (bats) moves, so the temporal median keeps the FPN and
    drops the scene; its high-pass part (minus a sigma-2 blur) is what NUC should have removed.
    Returns (total, column-stripe part)."""
    st = np.stack(seq).astype(np.float64)
    lo, hi = np.percentile(st, [1, 99])
    med = np.median((st - lo) / max(hi - lo, 1e-12), axis=0)
    hp = med - cv2.GaussianBlur(med, (0, 0), 2)
    return 100 * float(np.std(hp)), 100 * float(np.std(hp.mean(axis=0)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--nuc-repo", default=os.path.join(HERE, "..", "..", "reference", "NUC"))
    a = ap.parse_args()

    sys.path.insert(0, os.path.abspath(a.nuc_repo))
    from algorithms import (AdaptiveLMSSBNUC, ConstantStatsNUC, GatedAdaptiveLMSSBNUC, MultiSegmentNUC,
                            SceneBasedTwoPointNUC, StandardLMSSBNUC)
    from data import DataSetHandler
    from utils import col_mad, row_mad

    frames = DataSetHandler(a.data, ext="png").load()
    h, w = frames[0].shape
    s = a.size
    y0, x0 = (h - s) // 2, (w - s) // 2
    frames = [f[y0:y0 + s, x0:x0 + s] for f in frames]
    unit = [f / 65535.0 for f in frames]
    n = len(frames)

    def fpga_two_point(fr):
        g, o = two_point_calibration(fr, 0.5, SceneBasedTwoPointNUC)
        return [g * f + o for f in fr]

    # name, kind, callable -> list of corrected frames. Defaults = NUC_repo main.py METHOD_PARAMS.
    algos = [
        ("Two-point (repo)", "batch", lambda: SceneBasedTwoPointNUC(20, 5.0, 95.0, 0.8).run(frames)),
        ("Two-point + safeguard (on FPGA)", "batch", lambda: fpga_two_point(frames)),
        ("Multi-segment", "batch", lambda: MultiSegmentNUC(20, 5.0, 95.0, 0.8, None).run(frames)),
        ("Constant-statistics", "recursive", lambda: ConstantStatsNUC(0.97, 0.005, 1e-6).run(frames, normalize=True)),
        ("LMS standard", "recursive", lambda: StandardLMSSBNUC(0.05, 5.0, 21).run(unit)),
        ("LMS adaptive", "recursive", lambda: AdaptiveLMSSBNUC(0.05, 0.5, 5.0, 21, 5).run(unit)),
        ("LMS gated", "recursive", lambda: GatedAdaptiveLMSSBNUC(0.05, 0.5, 5.0, 21, 5, 0.002).run(unit)),
    ]

    eval_idx = range(n // 2, n)  # second half: recursive methods have converged
    show = n // 2
    def score(seq):
        fpn, col_fpn = residual_fpn([seq[i] for i in eval_idx])
        return {"fpn_pct": fpn, "col_fpn_pct": col_fpn,
                "col_mad": np.mean([col_mad(norm(seq[i])) for i in eval_idx]),
                "row_mad": np.mean([row_mad(norm(seq[i])) for i in eval_idx])}

    raw_score = score(frames)
    results = [{"name": "Raw (no NUC)", "kind": "-", **raw_score}]
    tiles = [("Raw (no NUC)", norm(frames[show]))]

    for name, kind, fn in algos:
        dt = float("inf")
        for _ in range(3):  # best of 3: laptop timings are noisy
            with contextlib.redirect_stdout(io.StringIO()):  # the repo prints per frame; keep it out of the timing
                t0 = time.perf_counter()
                out = fn()
                dt = min(dt, time.perf_counter() - t0)
        assert len(out) == n and out[0].shape == (s, s), name
        assert all(np.isfinite(o).all() for o in out), f"{name} produced NaN/inf"
        r = {
            "name": name, "kind": kind,
            "total_s": dt, "ms_per_frame": 1e3 * dt / n,
            **score(out),
        }
        results.append(r)
        tiles.append((name, norm(out[show])))
        print(f"{name:34s} {dt:7.2f} s  {r['ms_per_frame']:8.2f} ms/frame  "
              f"FPN {r['fpn_pct']:.3f}%  column FPN {r['col_fpn_pct']:.3f}%")

    print(f"{'Raw':34s} {'':28s} FPN {raw_score['fpn_pct']:.3f}%  column FPN {raw_score['col_fpn_pct']:.3f}%")

    os.makedirs(a.out, exist_ok=True)
    meta = {"frames": n, "size": s, "crop_xy": [x0, y0], "eval_frames": [eval_idx.start, eval_idx.stop - 1],
            "shown_frame": show}
    with open(os.path.join(a.out, "bench.json"), "w") as f:
        json.dump({"meta": meta, "results": results}, f, indent=1, default=float)

    # 4x2 grid of the shown frame, labelled
    cells = []
    for title, img in tiles:
        tile = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        tile = cv2.copyMakeBorder(tile, 30, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(tile, title, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        cells.append(tile)
    rows = [np.hstack(cells[i:i + 4]) for i in (0, 4)]
    cv2.imwrite(os.path.join(a.out, "bench_grid.png"), np.vstack(rows))


if __name__ == "__main__":
    main()
