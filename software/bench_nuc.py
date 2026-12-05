"""Software performance analysis of the NUC algorithms (laptop only, no FPGA).

Clip: BU-TIV Davis 2008 seq 2 camera B, centre 256x256, 200 frames. Frames 0-99 are for calibration /
warm-up, frames 100-199 are for scoring (every 5th frame, the same 20 frames for every method).

Tests
  real     the clip as recorded. No ground truth: score the fixed pattern left and the moving detail kept.
  low/high known per-pixel gain+offset noise (levels of Wang et al., TGRS 2025, Sec. IV)
  stripes  known column offsets (level of Liu et al.'s published simulation code)
           Ground truth = the recorded clip, so PSNR and SSIM can be computed.
  clean    no added noise, scored against the clip itself: shows what a method changes in a clean image

Every output is put on one scale with a single gain and offset per method and test, because the
algorithms return different units. Parameters are tuned on frames 0-99 with a different noise pattern.

Networks: Stripe-Aware Attention and HybrMamba are our implementations (train_dl.py); Wang et al. is the
authors' trained model, run from its own TensorFlow venv (run_wang.py). Known tests are run with 3 noise seeds.

Run: python bench_nuc.py   -> ../docs/bench_software/nuc.json + figures
"""
import contextlib
import functools
import io
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "reference/NUC"), str(ROOT / "fpga/python"), str(Path(__file__).parent)]
from algorithms import (AdaptiveLMSSBNUC, ConstantStatsNUC, GatedAdaptiveLMSSBNUC, MultiSegmentNUC,  # noqa: E402
                        SceneBasedTwoPointNUC, StandardLMSSBNUC)
from export_mem import two_point_calibration  # noqa: E402
from low_rank import low_rank_nuc  # noqa: E402

OUT = ROOT / "docs/bench_software"
LO, HI = 3200.0, 4300.0  # raw counts mapped to 0..1; the crop spans 3219-4286
TUNE_SEED, TEST_SEED = 1, 2
TEST_SEEDS = [2, 3, 4]  # three different noise patterns; results are the mean


def load_clip():
    files = sorted((ROOT / "data/davis_seq2_camB").rglob("*.png"))
    return np.stack([cv2.imread(str(f), cv2.IMREAD_UNCHANGED)[128:384, 192:448] for f in files]).astype(np.float64)


def degrade(clip, test, seed):
    """Add a fixed pattern (the same in every frame) and round to whole counts, like a real sensor."""
    if test == "real":
        return clip
    rng = np.random.default_rng(seed)
    x, shape = (clip - LO) / (HI - LO), clip.shape[1:]
    if test == "stripes":
        x = x + 0.15 * rng.random(shape[1])
    else:
        a, b = {"low": (0.05, 5 / 255), "high": (0.15, 25 / 255)}[test]
        x = x * rng.uniform(1 - a, 1 + a, shape) + rng.normal(0, b, shape)
    return np.rint(x * (HI - LO) + LO)


# ---- methods: (frames, number of calibration frames, parameters) -> (frames after calibration, calib s, ms/frame)
def recursive(cls, frames, ncal, unit="01", **p):
    f = [((y - LO) / (HI - LO) if unit == "01" else y / 65535.0) for y in frames]
    t = time.perf_counter()
    out = cls(**p).run(f)
    return np.stack(out[ncal:]), None, 1e3 * (time.perf_counter() - t) / len(f)


def two_point(frames, ncal, num_regions=20, min_spread=0.5):
    t = time.perf_counter()
    factory = lambda **k: SceneBasedTwoPointNUC(**{**k, "num_regions": num_regions})  # noqa: E731
    g, o = two_point_calibration(list(frames[:ncal]), min_spread, factory)
    cal = time.perf_counter() - t
    t = time.perf_counter()
    out = [g * y + o for y in frames[ncal:]]
    return np.stack(out), cal, 1e3 * (time.perf_counter() - t) / len(out)


def multi_segment(frames, ncal, num_regions=20, per_pixel=True):
    """The repo code finds one gain per ROW. Giving it one pixel per row makes it work per pixel."""
    n, h, w = frames.shape
    f = frames.reshape(n, -1, 1) if per_pixel else frames
    m = MultiSegmentNUC(num_regions=num_regions)
    t = time.perf_counter()
    sm = m.sort_matrix(m.build_temporal_matrix(list(f[:ncal])))
    reg = m.partition_regions(sm)
    T, Q = m.compute_region_means(sm, reg)
    seg = m.identify_linear_segments(T)
    cor = m.estimate_gain_offset_per_segment(sm, reg, seg, m.select_region_pair_per_segment(seg), T, Q)
    cal = time.perf_counter() - t
    t = time.perf_counter()
    out = m.apply_correction(list(f[ncal:]), cor, *f.shape[1:])
    ms = 1e3 * (time.perf_counter() - t) / len(out)
    return np.stack(out).reshape(-1, h, w), cal, ms


R = functools.partial
METHODS = {  # name: (function, repo/author defaults, values tried when tuning)
    "Constant Statistics": (R(recursive, ConstantStatsNUC), dict(unit="repo", alpha=0.97, T=0.005, eps=1e-6),
                            dict(alpha=[0.95, 0.97, 0.99], T=[0, 0.005, 0.02, 0.1], eps=[1e-6, 0.01, 0.1, 1.0, 10.0])),
    "Standard LMS": (R(recursive, StandardLMSSBNUC), dict(unit="repo", epsilon=0.05, sigma=5.0),
                     dict(epsilon=[0.02, 0.05, 0.1, 0.2, 0.5], sigma=[1.0, 2.0, 5.0, 10.0])),
    "Adaptive LMS": (R(recursive, AdaptiveLMSSBNUC), dict(unit="repo", K=0.05, M_scale=0.5, sigma=5.0),
                     dict(K=[0.05, 0.1, 0.2, 0.5], M_scale=[0.5, 10, 50], sigma=[1.0, 2.0, 5.0, 10.0])),
    "Gated LMS": (R(recursive, GatedAdaptiveLMSSBNUC), dict(unit="repo", K=0.05, M_scale=0.5, sigma=5.0, T=0.002),
                  dict(K=[0.05, 0.1, 0.2, 0.5], M_scale=[0.5, 10, 50], sigma=[1.0, 2.0, 5.0, 10.0],
                       T=[0.001, 0.005, 0.02])),
    "Real-Time Two-Point": (two_point, dict(num_regions=20, min_spread=0.5),
                            dict(num_regions=[5, 10, 20], min_spread=[0.5, 0.8, 1.5])),
    "Multi-Segment": (multi_segment, dict(num_regions=20, per_pixel=False),
                      dict(num_regions=[5, 10, 20], per_pixel=[True, False])),
}
LOW_RANK_SIGMAS = [1.0, 0.1, 0.05, 0.02, 0.01]  # first = authors' demo value


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


# ---- scores
def fit(out, ref):
    """One gain and one offset for the whole sequence, least squares."""
    o, r = out - out.mean(), ref - ref.mean()
    return o * (np.sum(o * r) / max(np.sum(o * o), 1e-30)) + ref.mean()


def psnr(a, b):
    return float(-10 * np.log10(np.mean((a - b) ** 2)))


def ssim(a, b):
    g = lambda v: cv2.GaussianBlur(v, (11, 11), 1.5)  # noqa: E731
    ma, mb = g(a), g(b)
    va, vb, cov = g(a * a) - ma ** 2, g(b * b) - mb ** 2, g(a * b) - ma * mb
    return float(np.mean((2 * ma * mb + 1e-4) * (2 * cov + 9e-4) / ((ma ** 2 + mb ** 2 + 1e-4) * (va + vb + 9e-4))))


def score_known(out, clean):
    """clean in 0..1. Returns scores and the scaled output.
    The error that stays the same in every frame is split in two (raw counts): fine = fixed noise left,
    background = smooth scene content (here the sky gradient) that the method removed or bent."""
    s = fit(out, clean)
    err = (s - clean) * (HI - LO)
    static = np.median(err, 0)
    smooth = cv2.GaussianBlur(static, (0, 0), 8)
    bats = clean - np.median(clean, 0) > 0.05
    return {"psnr": psnr(s, clean), "ssim": float(np.mean([ssim(a, b) for a, b in zip(s, clean)])),
            "fine_counts": float((static - smooth).std()), "background_counts": float(smooth.std()),
            "bats_rmse_counts": float(np.sqrt(np.mean(err[bats] ** 2)))}, s


def score_real(out, raw):
    """Fixed pattern left (raw counts) and how well the moving part (bats) matches the raw video.
    Scale: match the spread of the moving part, so a method cannot win by shrinking its output."""
    mo, mr = out - np.median(out, 0), raw - np.median(raw, 0)
    med = np.median(out, 0) * (mr.std() / max(mo.std(), 1e-30))
    hp = med - cv2.GaussianBlur(med, (0, 0), 2)
    return {"fpn_counts": float(hp.std()), "detail_corr": float(np.corrcoef(mo.ravel(), mr.ravel())[0, 1])}


def low_rank_frames(frames, sigma, pool):
    x = [np.clip((y - LO) / (HI - LO), 0, 1) for y in frames]  # the authors' code takes a [0, 1] image
    return np.stack(list(pool.map(low_rank_nuc, x, itertools.repeat(sigma))))


NETS = ["Stripe-Aware Attention", "HybrMamba"]  # ours, trained by train_dl.py; Wang's runs from its own venv
WANG = "Wang et al. 3D network"


def wang_outputs(stacks, tag):
    """stacks: {key: [n,7,H,W] raw counts} -> {key: [n,H,W] in 0..1}, ms. None if TensorFlow or the model is missing."""
    py = ROOT / ".venv-tf/Scripts/python.exe"
    if not (py.exists() and (ROOT / "external/BPNUC-OS3DNet/model").exists()):
        print("Wang et al.: .venv-tf or external/BPNUC-OS3DNet missing, skipped")
        return None
    cache = Path(__file__).parent / "cache"
    cache.mkdir(exist_ok=True)
    # their test code divides 8-bit images by 255, so the model expects 0..1: clip like an 8-bit image would
    src, dst = cache / f"wang_{tag}_in.npz", cache / f"wang_{tag}_out.npz"  # tag: two benches can run at once
    if dst.exists():  # shortcut: assumes the test inputs did not change since; delete cache/ after changing degrade()
        old = dict(np.load(dst))
        if all(k in old for k in stacks):
            print("Wang et al.: reusing", dst.name)
            return old
    np.savez(src, **{k: np.clip((v - LO) / (HI - LO), 0, 1) for k, v in stacks.items()})
    import subprocess
    subprocess.run([str(py), str(Path(__file__).with_name("run_wang.py")), str(src), str(dst)], check=True)
    return dict(np.load(dst))


def seven(frames, idx):
    return np.stack([frames[i - 3:i + 4] for i in idx])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    clip = load_clip()
    assert clip.shape == (200, 256, 256)
    unit = (clip - LO) / (HI - LO)
    known = ["low", "high", "stripes"]
    tune_in = {t: degrade(clip[:100], t, TUNE_SEED) for t in known}
    # seed-free tests once; known tests once per seed. "clean" = no added noise, scored against the clip itself
    cases = [("real", None), ("clean", None)] + [(t, s) for s in TEST_SEEDS for t in known]
    test_in = {(t, s): degrade(clip, "real" if t == "clean" else t, s) for t, s in cases}
    ev = np.arange(0, 100, 5)  # within the 100 scoring frames
    meta = {"crop": 256, "scored_frames": (100 + ev).tolist(), "lo_hi": [LO, HI], "test_seeds": TEST_SEEDS}
    acc = {}
    pics = {t: {"Clean (ground truth)": unit[150],
                "Noisy input": fit(test_in[(t, TEST_SEEDS[0])][100 + ev], unit[100 + ev])[10]} for t in known}

    def record(name, setting, case, out, **extra):
        t, seed = case
        if t == "real":
            s = score_real(out, clip[100 + ev])
        else:
            s, img = score_known(out, unit[100 + ev])
            if setting == "tuned" and seed == TEST_SEEDS[0] and t in pics:
                pics[t][name] = img[10]
        assert np.isfinite(list(s.values())).all(), (name, setting, case)
        acc.setdefault((name, setting, t), []).append({**s, **extra})

    for c in cases:
        record("No correction", "default", c, test_in[c][100 + ev])

    # progress is saved after every method, so a crash (e.g. out of memory) does not lose the finished ones
    import pickle
    ck, done, lr_ms = Path(__file__).parent / "cache/nuc_progress.pkl", set(), None
    if ck.exists():
        acc, pics, done, lr_ms = pickle.loads(ck.read_bytes())
        print("resuming after:", sorted(done), flush=True)

    def save(stage):
        done.add(stage)
        ck.parent.mkdir(exist_ok=True)
        ck.write_bytes(pickle.dumps((acc, pics, done, lr_ms)))

    for name, (fn, default, grid) in METHODS.items():
        if name in done:
            continue
        best = (-np.inf, None)
        for combo in itertools.product(*grid.values()):
            p = dict(zip(grid, combo))
            try:
                with np.errstate(all="ignore"):
                    v = np.mean([score_known(quiet(fn, tune_in[t], 50, **p)[0][::5], unit[50:100:5])[0]["psnr"]
                                 for t in known])
            except (RuntimeError, ValueError):
                continue  # too few frames for this setting
            if np.isfinite(v) and v > best[0]:
                best = (v, p)
        for setting, p in (("default", default), ("tuned", best[1])):
            for c in cases:
                timed = c == ("low", TEST_SEEDS[0])
                runs = [quiet(fn, test_in[c], 100, **p) for _ in range(5 if timed else 1)]  # best of 5 for timing
                extra = dict(ms=min(r[2] for r in runs), cal_s=None if runs[0][1] is None else min(r[1] for r in runs)) if timed else {}
                record(name, setting, c, runs[0][0][ev], **extra)
            acc[(name, setting, "params")] = p
        print(name, best[1], flush=True)
        save(name)

    name = "Low-Rank Approximation"
    if name not in done:
        with ProcessPoolExecutor(2) as pool:  # 2 workers: each needs ~1.5 GB of RAM
            tune_ev = np.arange(50, 100, 10)
            val = {s: np.mean([score_known(low_rank_frames(tune_in[t][tune_ev], s, pool), unit[tune_ev])[0]["psnr"]
                               for t in known]) for s in LOW_RANK_SIGMAS}
            best_s = max(val, key=val.get)
            for c in cases:  # tuned setting only; the default (sigma = 1) was clearly worse when tuning
                record(name, "tuned", c, low_rank_frames(test_in[c][100 + ev], best_s, pool))
            acc[(name, "tuned", "params")] = {"sigma": best_s, "tuning_psnr": {str(k): float(v) for k, v in val.items()}}
        x = np.clip((test_in[("low", TEST_SEEDS[0])][100] - LO) / (HI - LO), 0, 1)  # timed alone, after the pool closed
        dt = []
        for _ in range(3):
            t0 = time.perf_counter()
            low_rank_nuc(x, best_s)
            dt.append(time.perf_counter() - t0)
        lr_ms = 1e3 * min(dt)
        print(name, best_s, {k: round(v, 2) for k, v in val.items()}, flush=True)
        save(name)

    # networks: no settings to tune, trained on frames 0-99 (ours) or by the authors (Wang)
    try:
        import torch
        from train_dl import load, run_frames
        torch.set_num_threads(16)
        for name, key in zip(NETS, ("stripe_aware", "hybrmamba")):
            if name in done:
                continue
            net = load(key)
            for c in cases:
                out, ms = run_frames(net, test_in[c][100 + ev])
                record(name, "tuned", c, out, **({"ms": ms, "cal_s": None} if c == ("low", TEST_SEEDS[0]) else {}))
            print(name, "done", flush=True)
            save(name)
    except (ImportError, FileNotFoundError) as e:
        print("networks skipped:", e)
    w = None if WANG in done else wang_outputs({f"{t}_{s}": seven(test_in[(t, s)], 100 + ev) for t, s in cases}, "nuc")
    if w is not None:
        for t, s in cases:
            record(WANG, "tuned", (t, s), w[f"{t}_{s}"],
                   **({"ms": float(w[f"{t}_{s}__ms"]), "cal_s": None} if (t, s) == ("low", TEST_SEEDS[0]) else {}))
        save(WANG)

    runs = {}
    for (n, setting, t), v in acc.items():
        if t == "params":
            runs.setdefault(n, {}).setdefault(setting, {})["params"] = v
            continue
        mean = {k: float(np.mean([r[k] for r in v])) for k in v[0] if k not in ("ms", "cal_s")}
        if len(v) > 1:
            mean["psnr_std"] = float(np.std([r["psnr"] for r in v]))
        mean.update({k: x for r in v for k, x in r.items() if k in ("ms", "cal_s")})  # timing: one run only
        runs.setdefault(n, {}).setdefault(setting, {})[t] = mean
    runs["Low-Rank Approximation"]["tuned"]["low"].update(ms=lr_ms, cal_s=None)
    (OUT / "nuc.json").write_text(json.dumps({"meta": meta, "results": runs}, indent=1, default=float))

    tests = ["clean"] + known
    print(f"\n{'method':26s}{'set':9s}" + "".join(f"{t + ' PSNR/SSIM':>20s}" for t in tests) + f"{'fine/backgr/bats (low)':>24s}{'FPN':>8s}{'detail':>8s}{'ms':>10s}{'cal s':>7s}")
    for n, ss in runs.items():
        for s, r in ss.items():
            print(f"{n:26s}{s:9s}" + "".join(f"{r[t]['psnr']:13.2f}/{r[t]['ssim']:.3f} " for t in tests)
                  + f"{r['low']['fine_counts']:10.1f}/{r['low']['background_counts']:.1f}/{r['low']['bats_rmse_counts']:.1f} {r['real']['fpn_counts']:8.2f}{r['real']['detail_corr']:8.3f}{r['low'].get('ms') or 0:10.2f}{r['low'].get('cal_s') or 0:7.2f}")

    for t in known:  # 4 tiles a row, all with the same brightness window
        lo, hi = np.percentile(unit[150], [0.5, 99.5])
        tiles = []
        for title, img in pics[t].items():
            g = (np.clip((img - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
            g = cv2.copyMakeBorder(cv2.resize(g, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_NEAREST), 34, 4, 4, 4,
                                   cv2.BORDER_CONSTANT, value=255)
            cv2.putText(g, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 1, cv2.LINE_AA)
            tiles.append(g)
        tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % 4)
        cv2.imwrite(str(OUT / f"nuc_{t}.png"), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
    ck.unlink()  # finished: the next run starts fresh


if __name__ == "__main__":
    main()
