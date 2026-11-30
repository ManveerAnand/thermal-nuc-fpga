"""Integer model of the FPGA's NUC -> 8-bit -> CLAHE path (rtl/nuc_clahe_top.v).

CLAHE follows OpenCV's algorithm (clipLimit 2.0, 8x8 tiles, 256 bins) in integer form, so it
can be checked against cv2.createCLAHE bit for bit: python clahe_model.py --selftest
"""
import argparse

import numpy as np

GAIN_FRAC = 15
TILES = 8  # 8 x 8 tiles, as OpenCV tileGridSize=(8, 8)


def nuc(raw, gain_q, off_q):
    """Fixed-point NUC exactly as the RTL: clamp(((raw * gain) >> 15) + offset, 0, 65535)."""
    return np.clip(((raw.astype(np.int64) * gain_q) >> GAIN_FRAC) + off_q, 0, 65535)


def to8(cor, lo, mul):
    """16-bit -> 8-bit window as the RTL: clamp(((cor - lo) * mul) >> 16, 0, 255)."""
    return np.clip(((cor.astype(np.int64) - lo) * mul) >> 16, 0, 255).astype(np.uint8)


def round_half_even(num, shift):
    """num / 2**shift rounded to nearest, ties to even (OpenCV's cvRound on exact values)."""
    q, r = num >> shift, num & ((1 << shift) - 1)
    half = 1 << (shift - 1)
    return q + ((r > half) | ((r == half) & (q & 1 == 1)))


def clahe_luts(img8):
    """Per-tile look-up tables, (8, 8, 256), as OpenCV's CLAHE_CalcLut_Body for 8-bit input."""
    n = img8.shape[0]
    ts = n // TILES
    area = ts * ts
    clip = max(int(2.0 * area / 256), 1)
    luts = np.zeros((TILES, TILES, 256), np.int64)
    for ty in range(TILES):
        for tx in range(TILES):
            h = np.bincount(img8[ty * ts:(ty + 1) * ts, tx * ts:(tx + 1) * ts].ravel(), minlength=256)
            excess = int(np.maximum(h - clip, 0).sum())
            h = np.minimum(h, clip) + excess // 256
            residual = excess % 256
            if residual:
                step = max(256 // residual, 1)
                h[np.arange(0, 256, step)[:residual]] += 1
            s = np.cumsum(h)
            luts[ty, tx] = round_half_even(s * 255, 2 * (ts.bit_length() - 1))
    return luts


def clahe(img8):
    """CLAHE output (uint8), bilinear blend of the 4 nearest tiles' tables, all in integers."""
    n = img8.shape[0]
    ts = n // TILES
    tsb = ts.bit_length() - 1
    luts = clahe_luts(img8)
    c = np.arange(n) + ts // 2
    t1 = np.clip((c >> tsb) - 1, 0, TILES - 1)
    t2 = np.clip(c >> tsb, 0, TILES - 1)
    w = c & (ts - 1)  # weight of tile t2, in 1/ts units
    y, x = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    v = img8.astype(np.int64)
    l11, l12 = luts[t1[y], t1[x], v], luts[t1[y], t2[x], v]
    l21, l22 = luts[t2[y], t1[x], v], luts[t2[y], t2[x], v]
    wx, wy = w[x], w[y]
    num = (l11 * (ts - wx) + l12 * wx) * (ts - wy) + (l21 * (ts - wx) + l22 * wx) * wy
    return round_half_even(num, 2 * tsb).astype(np.uint8)


def selftest():
    import cv2
    rng = np.random.default_rng(0)
    cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(TILES, TILES))
    cases = [rng.integers(0, 256, (n, n), dtype=np.uint8) for n in (16, 64, 256)]
    cases += [np.clip(rng.normal(60, 4, (256, 256)), 0, 255).astype(np.uint8)]  # narrow histogram: heavy clipping
    cases += [np.full((256, 256), 37, np.uint8)]  # flat image: every count clipped
    for img in cases:
        bad = int((clahe(img) != cl.apply(img)).sum())
        print(f"{img.shape}: {bad} pixels differ from OpenCV")
        assert bad == 0
    print("integer CLAHE model == OpenCV CLAHE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        selftest()
