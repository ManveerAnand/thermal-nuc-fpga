"""Train our implementations of the two network papers on the calibration part of the clip (frames 0-99).

The test frames (100-199) and the test noise seeds are never seen. Each training crop gets fresh random
damage drawn from wide ranges, so the networks are blind to the exact test levels:
  fixed pattern   per-pixel gain 1 +- U(0, 0.2), offset N(0, U(0, 30/255))       (covers low and high)
  stripes         column offsets U(0, 0.2) * rand                                  (covers stripes)
  bad pixels      0.5% stuck at 2000/5000 counts or off by 55-220 counts (HybrMamba only; the paper trains with them)
Stripe-Aware: paper loss L1(Dn, X+S) + L1(Ds, X), Adam. HybrMamba: L1 + 0.1 FFL + 0.05 TV, AdamW, warm-up.

Run: python train_dl.py stripe_aware|hybrmamba [iterations] [threads]   -> weights/<name>.pt
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from bench_nuc import HI, LO, load_clip
from hybrmamba import HybrMamba
from stripe_aware import StripeAware

WEIGHTS = Path(__file__).parent / "weights"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CONFIG = {  # Stripe-Aware reduced to train on a laptop CPU; HybrMamba at paper size, trained on a Colab GPU
    "stripe_aware": dict(make=lambda: StripeAware(c4=32, c=16), crop=64, batch=8, lr=2e-4, bad=False),
    "hybrmamba": dict(make=lambda: HybrMamba(c=60, blocks=6, n=8), crop=48, batch=8, lr=4e-4, bad=True)  # 8x64 nearly fills a 16 GB T4,
}


def damage(clean, rng, bad):
    """clean: [B,1,h,w] in 0..1 -> (noisy, stripes) ; stripes are the column part alone."""
    B, _, h, w = clean.shape
    a = rng.uniform(0, 0.2, (B, 1, 1, 1))
    b = rng.uniform(0, 30 / 255, (B, 1, 1, 1))
    kind = rng.integers(0, 3, (B, 1, 1, 1))  # 0 fixed pattern, 1 stripes, 2 both
    fp = (kind != 1)
    gain = 1 + fp * rng.uniform(-1, 1, clean.shape) * a
    off = fp * rng.normal(0, 1, clean.shape) * b
    stripes = (kind != 0) * rng.uniform(0, 0.2, (B, 1, 1, 1)) * rng.random((B, 1, 1, w))
    stripes = np.broadcast_to(stripes, clean.shape).copy()
    noisy = clean * gain + off + stripes
    if bad:
        for i in range(B):
            if rng.random() < 0.5:
                continue
            flat = noisy[i, 0].reshape(-1)
            pos = rng.choice(flat.size, max(1, round(0.005 * flat.size)), replace=False)
            if rng.random() < 0.5:
                flat[pos] = (rng.choice([2000.0, 5000.0], pos.size) - LO) / (HI - LO)
            else:
                flat[pos] += rng.uniform(55, 220, pos.size) * rng.choice([-1, 1], pos.size) / (HI - LO)
    noisy = np.rint(noisy * (HI - LO)) / (HI - LO)  # whole counts, like the test data
    return noisy, stripes


def ffl(pred, target):
    d = torch.fft.fft2(pred, norm="ortho") - torch.fft.fft2(target, norm="ortho")
    d2 = d.real ** 2 + d.imag ** 2
    w = d2.sqrt().detach()
    return (w / w.amax((-2, -1), keepdim=True).clamp_min(1e-12) * d2).mean()


def tv(x):
    return (x[..., 1:, :] - x[..., :-1, :]).abs().mean() + (x[..., 1:] - x[..., :-1]).abs().mean()


def train(name, iters):
    cfg = CONFIG[name]
    torch.manual_seed(0)
    rng = np.random.default_rng(100)  # not one of the test seeds
    frames = (load_clip()[:100] - LO) / (HI - LO)
    net = cfg["make"]().to(DEV)
    opt = (torch.optim.Adam if name == "stripe_aware" else torch.optim.AdamW)(net.parameters(), cfg["lr"])
    warm = int(0.3 * iters) if name == "hybrmamba" else 0
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: (i + 1) / warm if i < warm else 0.5 * (1 + math.cos(math.pi * (i - warm) / (iters - warm))))
    s, t0, run = cfg["crop"], time.time(), []
    for it in range(iters):
        idx, ys, xs = rng.integers(0, 100, cfg["batch"]), rng.integers(0, 256 - s, cfg["batch"]), rng.integers(0, 256 - s, cfg["batch"])
        clean = np.stack([frames[i, y:y + s, x:x + s] for i, y, x in zip(idx, ys, xs)])[:, None]
        if rng.random() < 0.5:
            clean = clean[..., ::-1]
        if rng.random() < 0.5:
            clean = clean[..., ::-1, :]  # flips keep stripes as columns, so no 90 degree turns
        clean = np.ascontiguousarray(clean)
        noisy, stripes = damage(clean, rng, cfg["bad"])
        y, x, st = (torch.from_numpy(v).float().to(DEV) for v in (noisy, clean, stripes))
        if name == "stripe_aware":
            loss = StripeAware.loss(net, y, x, st)
        else:
            out = net(y)
            loss = (out - x).abs().mean() + 0.1 * ffl(out, x) + 0.05 * tv(out)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        run.append(loss.item())
        if (it + 1) % 100 == 0:
            print(f"{name} {it + 1}/{iters} loss {np.mean(run[-100:]):.5f}  {time.time() - t0:.0f}s", flush=True)
        if (it + 1) % 1000 == 0 or it + 1 == iters:  # also mid-run, so a dropped Colab session keeps the last save
            WEIGHTS.mkdir(exist_ok=True)
            torch.save({k: v.cpu() for k, v in net.state_dict().items()}, WEIGHTS / f"{name}.pt")
    return net


def load(name):
    net = CONFIG[name]["make"]()
    net.load_state_dict(torch.load(WEIGHTS / f"{name}.pt", map_location="cpu"))
    return net.to(DEV).eval()


@torch.no_grad()
def run_frames(net, frames):
    """frames in raw counts [n,H,W] -> (output in 0..1 units, ms per frame)."""
    x = torch.from_numpy((frames - LO) / (HI - LO)).float()[:, None].to(DEV)
    out, t = [], []
    for f in x:
        t0 = time.perf_counter()
        out.append(net(f[None])[0, 0].cpu().numpy())  # .cpu() waits for the GPU, so the time is real
        t.append(time.perf_counter() - t0)
    return np.stack(out).astype(np.float64), 1e3 * min(t)


if __name__ == "__main__":
    torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 16)
    train(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3000)
