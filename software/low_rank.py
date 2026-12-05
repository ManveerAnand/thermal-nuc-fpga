"""Low-Rank Approximation NUC (Liu et al., IEEE Sensors J. 2026, doi 10.1109/JSEN.2025.3556728).

Our NumPy version, following the authors' published MATLAB code (github.com/ImageVisioner/InfraredNUC)
and the parameters of their demo script. NOT yet compared number-by-number with the original in MATLAB.
Input: one image scaled to [0, 1]. Run this file for a self-check.
"""
import numpy as np

EPS = np.finfo(np.float64).eps


def _gx(a):
    return np.roll(a, -1, axis=1) - a


def _gy(a):
    return np.roll(a, -1, axis=0) - a


def _shrink(a, t):
    return np.sign(a) * np.maximum(0, np.abs(a) - t)


def destripe(img, l1=5e-3, l2=1e-3, l3=2e-3, b1=0.05, b2=0.1, b3=0.08, tol=1e-4, max_iter=50):
    """Stage 1: ADMM split of the image into clean + vertical stripes. Returns the stripes."""
    h, w = img.shape
    ex = (2 - 2 * np.cos(2 * np.pi * np.arange(w) / w))[None, :]  # |FFT of [1 -1]|^2
    ey = (2 - 2 * np.cos(2 * np.pi * np.arange(h) / h))[:, None]
    den = b3 * ex + b2 + b1 * ey + EPS
    s, p1, p2, p3 = (np.zeros((h, w)) for _ in range(4))
    prev = None
    for _ in range(max_iter):
        x = _shrink(_gy(s) + p1 / b1, l2 / b1)
        r = s + p2 / b2
        n = np.linalg.norm(r, axis=0)
        y = r * np.maximum(n - l1 / b2, 0) / (n + EPS)
        z = _shrink(_gx(img - s) + p3 / b3, l3 / b3)
        tx = b3 * (_gx(img) - z) + p3
        ty = b1 * x - p1
        rhs = np.roll(tx, 1, axis=1) - tx + np.roll(ty, 1, axis=0) - ty + b2 * y - p2
        s = np.real(np.fft.ifft2(np.fft.fft2(rhs) / den))
        p1 += b1 * (_gy(s) - x)
        p2 += b2 * (s - y)
        p3 += b3 * (_gx(img - s) - z)
        clean = img - s
        if prev is not None and np.linalg.norm(clean - prev) <= tol * np.linalg.norm(clean):
            break
        prev = clean
    return s


def _grid(n, step):
    g = np.arange(0, n, step)
    return np.concatenate([g, np.arange(g[-1] + 1, n)])


def _match(X, n, m, step, nblk, S=21):
    """For each reference patch, the nblk most similar patches within +-S pixels (groups x nblk)."""
    c, r = (a.ravel() for a in np.meshgrid(_grid(m, step), _grid(n, step), indexing="ij"))
    ref = X[c * n + r]
    off = [(dc, dr) for dc in range(-S, S + 1) for dr in range(-S, S + 1)]
    D = np.full((len(r), len(off)), np.inf, np.float32)
    for k, (dc, dr) in enumerate(off):
        ok = (c + dc >= 0) & (c + dc < m) & (r + dr >= 0) & (r + dr < n)
        d = X[(c[ok] + dc) * n + r[ok] + dr] - ref[ok]
        D[ok, k] = np.einsum("ij,ij->i", d, d)
    best = np.argpartition(D, nblk - 1, axis=1)[:, :nblk]
    off = np.array(off)
    return (c[:, None] + off[best, 0]) * n + r[:, None] + off[best, 1]


def denoise(img, sigma=1.0, win=3, nblk=85, steps=(1, 0.5), lam=0.65):
    """Stage 2: group similar 3x3 patches, keep only the main patterns (SVD).
    win..lam are the authors' settings for sigma <= 15."""
    h, w = img.shape
    n, m = h - win + 1, w - win + 1
    out = img
    for it, st in enumerate(steps):
        out = out + st * (img - out)
        sig = np.sqrt(abs(sigma ** 2 - np.mean((out - img) ** 2))) * (lam if it else 1)
        # column-major patch order, as in the original: where groups overlap, the last one wins
        X = np.stack([out[i:i + n, j:j + m].T.ravel() for i in range(win) for j in range(win)], 1).astype(np.float32)
        idx = _match(X, n, m, min(6, win - 1), nblk)
        Y = X[idx].astype(np.float64).transpose(0, 2, 1)  # groups x 9 x nblk
        ev, U = np.linalg.eigh(Y @ Y.transpose(0, 2, 1))  # eigenvalues = squared singular values, ascending
        d = ev.shape[1]
        over = np.cumsum(np.maximum(ev, 0), axis=1) / (d * nblk) > sig ** 2
        rank = np.where(over.any(1), np.minimum(d - over.argmax(1) + 1, d), 1)
        keep = np.arange(d)[None, :] >= (d - rank)[:, None]  # the `rank` largest
        Z = (U * keep[:, None, :]) @ (U.transpose(0, 2, 1) @ Y)
        wei = np.where(rank == d, 1 / d, (d - rank) / d)
        P, W = np.zeros((n * m, d)), np.zeros(n * m)
        P[idx.ravel()] = (Z * wei[:, None, None]).transpose(0, 2, 1).reshape(-1, d)
        W[idx.ravel()] = np.repeat(wei, nblk)
        acc, cnt = np.zeros((h, w)), np.zeros((h, w))
        for k in range(d):
            i, j = divmod(k, win)
            acc[i:i + n, j:j + m] += P[:, k].reshape(m, n).T
            cnt[i:i + n, j:j + m] += W.reshape(m, n).T
        out = acc / (cnt + EPS)
    return out


def low_rank_nuc(img, sigma=1.0):
    """sigma 1.0 is the authors' demo value; on [0, 1] images it blurs sharp edges."""
    return denoise(img - destripe(img), sigma)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:96, 0:96] / 96
    clean = 0.3 + 0.2 * yy + 0.3 * ((xx - 0.5) ** 2 + (yy - 0.5) ** 2 < 0.04)
    noisy = clean + 0.08 * (rng.random(96) - 0.5) + 0.02 * rng.standard_normal(clean.shape)
    err = lambda a: np.std(a - clean)
    d1 = noisy - destripe(noisy)
    d2 = denoise(d1, 0.02)
    assert np.abs(denoise(d1, 0.0) - d1).max() < 1e-6  # keeping every pattern must give the input back
    print(f"error: noisy {err(noisy):.4f}  after stage 1 {err(d1):.4f}  after stage 2 {err(d2):.4f}")
    assert err(d2) < err(d1) < err(noisy)
