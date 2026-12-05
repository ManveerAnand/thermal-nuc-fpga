"""Bad pixel replacement test on the same clip, with bad pixels we add ourselves (so we know the answer).

0.5% of the pixels are made bad, the ratio used for testing in the HybrMamba paper (IEEE Sensors J. 2026):
  extreme  half stuck at 2000 counts, half stuck at 5000 (the scene spans 3219-4286)
  weak     the pixel still responds, but is off by a constant 55-220 counts (5-20% of the scene range)

Methods:
  median everywhere    3x3 median on every pixel
  detect, one frame    flag pixels far from their 3x3 median in that frame, replace by the mean of good neighbours
  detect, 100 frames   same, but detect once on the temporal median of frames 0-99, then reuse the map
  HybrMamba            our implementation of the paper (hybrmamba.py, trained by train_dl.py)
  Wang et al.          the authors' trained 3D network (run_wang.py); 7 frames in, middle frame out
Networks have no bad-pixel map, so "found" and "good pixels changed" are not given for them.
Every test is run with 3 different sets of bad pixels (TEST_SEEDS); the numbers are the mean.

Run: python bench_bpr.py   -> ../docs/bench_software/bpr.json + figure
"""
import json
import time

import cv2
import numpy as np

from bench_nuc import HI, LO, OUT, TEST_SEEDS, TUNE_SEED, WANG, load_clip, psnr, seven, wang_outputs

RATIO = 0.005


def add_bad(clip, kind, seed):
    rng = np.random.default_rng(seed)
    n = round(RATIO * clip[0].size)
    pos = rng.choice(clip[0].size, n, replace=False)
    flat = clip.reshape(len(clip), -1).copy()
    if kind == "extreme":
        flat[:, pos] = np.where(np.arange(n) < n // 2, 2000.0, 5000.0)
    else:
        flat[:, pos] += np.rint(rng.uniform(55, 220, n)) * rng.choice([-1, 1], n)
    mask = np.zeros(clip[0].size, bool)
    mask[pos] = True
    return flat.reshape(clip.shape), mask.reshape(clip[0].shape)


def med3(img):
    return cv2.medianBlur(img.astype(np.float32), 3).astype(np.float64)


def detect(img, k):
    """Pixels more than k robust standard deviations away from their 3x3 median."""
    d = img - med3(img)
    return np.abs(d) > k * 1.4826 * np.median(np.abs(d - np.median(d))) + 1e-9


def replace(img, bad):
    """Mean of the good 3x3 neighbours; 3x3 median if a pixel has none."""
    good = (~bad).astype(np.float64)
    kern = np.ones((3, 3))
    s = cv2.filter2D(img * good, -1, kern, borderType=cv2.BORDER_REFLECT_101)
    c = cv2.filter2D(good, -1, kern, borderType=cv2.BORDER_REFLECT_101)
    return np.where(bad, np.where(c > 0, s / np.maximum(c, 1), med3(img)), img)


def evaluate(name, k, noisy, clean, mask, ncal, ev):
    t = time.perf_counter()
    fixed = detect(np.median(noisy[:ncal], 0), k) if name == "detect, 100 frames" else None
    cal = time.perf_counter() - t
    out, maps = [], []
    t = time.perf_counter()
    for i in ev:
        if name == "median everywhere":
            out.append(med3(noisy[i]))
            maps.append(np.ones_like(mask))
        elif name == "no correction":
            out.append(noisy[i])
            maps.append(np.zeros_like(mask))
        else:
            m = fixed if fixed is not None else detect(noisy[i], k)
            out.append(replace(noisy[i], m))
            maps.append(m)
    ms = 1e3 * (time.perf_counter() - t) / len(ev)
    out, maps = np.stack(out), np.stack(maps)
    err = out - clean[ev]
    return {"k": k, "psnr": psnr(out / (HI - LO), clean[ev] / (HI - LO)),
            "found_pct": 100 * float(maps[:, mask].mean()),
            "good_px_changed_per_frame": float(maps[:, ~mask].sum() / len(ev)),
            "rmse_bad_px_counts": float(np.sqrt(np.mean(err[:, mask] ** 2))),
            "rmse_good_px_counts": float(np.sqrt(np.mean(err[:, ~mask] ** 2))),
            "ms": ms, "cal_s": cal if fixed is not None else None}, out


def score_net(out, clean, mask, ev, ms):
    err = out - clean[ev]
    return {"k": None, "psnr": psnr(out / (HI - LO), clean[ev] / (HI - LO)), "found_pct": None,
            "good_px_changed_per_frame": None, "rmse_bad_px_counts": float(np.sqrt(np.mean(err[:, mask] ** 2))),
            "rmse_good_px_counts": float(np.sqrt(np.mean(err[:, ~mask] ** 2))), "ms": ms, "cal_s": None}


def mean(runs):
    out = {k: (None if v is None else float(np.mean([r[k] for r in runs]))) for k, v in runs[0].items()}
    out["psnr_std"] = float(np.std([r["psnr"] for r in runs]))
    return out


def main():
    clip = load_clip()
    res, tiles, acc, noisy_all = {}, [], {}, {}
    ev = np.arange(100, 200, 5)
    classic = ("no correction", "median everywhere", "detect, one frame", "detect, 100 frames")
    for kind in ("extreme", "weak"):
        tn, tm = add_bad(clip[:100], kind, TUNE_SEED)
        res[kind] = {}
        ks = {name: max([3, 5, 7, 10, 15, 20, 30],  # threshold chosen on frames 0-99 with other bad pixels
                        key=lambda v: evaluate(name, v, tn, clip, tm, 50, np.arange(50, 100, 5))[0]["psnr"])
              for name in classic if name.startswith("detect")}
        for seed in TEST_SEEDS:
            noisy, mask = add_bad(clip, kind, seed)
            noisy_all[(kind, seed)] = (noisy, mask)
            res[kind]["bad_pixels"] = int(mask.sum())
            for name in classic:
                r, out = evaluate(name, ks.get(name), noisy, clip, mask, 100, ev)
                acc.setdefault((kind, name), []).append(r)
                if name in ks:
                    acc.setdefault((kind, name + " (3 sigma)"), []).append(evaluate(name, 3, noisy, clip, mask, 100, ev)[0])
                if seed == TEST_SEEDS[0]:
                    tiles.append((f"{kind}: {name}", out[10]))
    try:  # networks
        import torch
        from train_dl import load, run_frames
        torch.set_num_threads(8)
        net = load("hybrmamba")
        for (kind, seed), (noisy, mask) in noisy_all.items():
            out, ms = run_frames(net, noisy[ev])
            out = out * (HI - LO) + LO
            acc.setdefault((kind, "HybrMamba"), []).append(score_net(out, clip, mask, ev, ms))
            if seed == TEST_SEEDS[0]:
                tiles.append((f"{kind}: HybrMamba", out[10]))
    except (ImportError, FileNotFoundError) as e:
        print("HybrMamba skipped:", e)
    w = wang_outputs({f"{k}_{s}": seven(n, ev) for (k, s), (n, _) in noisy_all.items()}, "bpr")
    if w is not None:
        for (kind, seed), (noisy, mask) in noisy_all.items():
            out = w[f"{kind}_{seed}"] * (HI - LO) + LO
            acc.setdefault((kind, WANG), []).append(score_net(out, clip, mask, ev, float(w[f"{kind}_{seed}__ms"])))
            if seed == TEST_SEEDS[0]:
                tiles.append((f"{kind}: Wang et al.", out[10]))
    for (kind, name), runs in acc.items():
        res[kind][name] = mean(runs)
    natural = detect(np.median(clip[:100], 0), 10)
    res["flagged_in_recorded_clip_at_10_sigma"] = int(natural.sum())
    res["test_seeds"] = TEST_SEEDS
    assert res["extreme"]["detect, 100 frames"]["found_pct"] > 99  # stuck pixels are the easy case
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "bpr.json").write_text(json.dumps(res, indent=1))
    f = lambda v, p="{:.1f}": "-" if v is None else p.format(v)  # noqa: E731
    for kind in ("extreme", "weak"):
        print(kind, res[kind]["bad_pixels"], "bad pixels")
        for n, r in res[kind].items():
            if isinstance(r, dict):
                print(f"  {n:30s} k={r['k']} PSNR {r['psnr']:.2f}+-{r['psnr_std']:.2f}  found {f(r['found_pct'])}%  good changed {f(r['good_px_changed_per_frame'], '{:.0f}')}"
                      f"  rmse bad {r['rmse_bad_px_counts']:.1f} good {r['rmse_good_px_counts']:.1f}  {r['ms']:.2f} ms")
    print("flagged in the recorded clip:", res["flagged_in_recorded_clip_at_10_sigma"])

    lo, hi = np.percentile(clip[150], [0.5, 99.5])
    cells = []
    for title, img in tiles:
        g = (np.clip((img - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
        g = cv2.copyMakeBorder(cv2.resize(g, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_NEAREST), 34, 4, 4, 4,
                               cv2.BORDER_CONSTANT, value=255)
        cv2.putText(g, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 1, cv2.LINE_AA)
        cells.append(g)
    # one row per kind of bad pixel
    per = len(cells) // 2
    order = [c for k in ("extreme", "weak") for (t, _), c in zip(tiles, cells) if t.startswith(k)]
    cv2.imwrite(str(OUT / "bpr.png"), np.vstack([np.hstack(order[i:i + per]) for i in (0, per)]))


if __name__ == "__main__":
    main()
