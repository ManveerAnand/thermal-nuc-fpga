"""Turn a raw thermal sequence into FPGA memory files for the NUC VGA demo.

Runs the senior's two-point NUC (NUC_repo, unchanged, same defaults as its main.py)
on a centre crop, quantises gain/offset to the fixed point the RTL uses, and writes
into --out:
  raw.mem, gain.mem, offset.mem   one hex word per pixel, row-major ($readmemh)
  params.vh                       image size + display windows for the RTL
  part.txt                        Vivado part name, read by build.tcl
  expected_sw0.png / _sw1.png     exactly what the VGA monitor should show
"""
import argparse
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BOARDS = {"100t": ("xc7a100tcsg324-1", 256), "50t": ("xc7a50tcsg324-1", 128)}

# Must match rtl/nuc_vga_top.v
GAIN_FRAC = 15
G_MAX = (1 << 17) - 1  # gain stored as positive 18-bit signed -> [0, 4)
O_MIN, O_MAX = -(1 << 17), (1 << 17) - 1  # offset: 18-bit signed
LX, RX, PY, PANE = 32, 352, 112, 256  # pane positions on the 640x480 screen


def window(img):
    """1..99 percentile window -> (lo, mul) so level = ((v - lo) * mul) >> 16 spans 0..15."""
    lo, hi = np.percentile(img, [1, 99])
    lo = int(np.floor(lo))
    mul = int(round(16 * 65536 / max(hi - lo, 1)))
    return lo, min(max(mul, 1), G_MAX)


def to_level(img, lo, mul):
    # bit-exact copy of RTL stages 5-7
    return np.clip(((img.astype(np.int64) - lo) * mul) >> 16, 0, 15)


def screen(left, right, scale):
    s = np.zeros((480, 640), np.uint8)
    up = lambda a: np.repeat(np.repeat(a, scale, 0), scale, 1)
    s[PY:PY + PANE, LX:LX + PANE] = up(left)
    s[PY:PY + PANE, RX:RX + PANE] = up(right)
    return s


def two_point_calibration(frames, min_spread, SceneBasedTwoPointNUC):
    """Per-pixel gain/offset (H x W, float64) from NUC_repo's two-point NUC, plus the safeguard."""
    size_h, size_w = frames[0].shape
    # Same steps and defaults as NUC_repo main.py (twopointnuc --no-optimize), minus the apply.
    nuc = SceneBasedTwoPointNUC(num_regions=20, lower_percentile=5.0, upper_percentile=95.0, min_valid_ratio=0.8)
    nuc.estimate_prior(frames)
    sm = nuc.sort_matrix(nuc.build_temporal_matrix(frames))
    regions = nuc.partition_regions(sm)
    i_lo, i_hi = nuc.select_regions(sm, regions)
    gain, offset = nuc.estimate_gain_offset(sm, regions, i_lo, i_hi)

    # gain = (p_j - p_i) / (q_j - q_i) explodes for pixels that barely changed over the
    # sequence (e.g. empty sky). Those get offset-only correction instead.
    (si, ei), (sj, ej) = regions[i_lo], regions[i_hi]
    q_i, q_j = sm[:, si:ei].mean(1), sm[:, sj:ej].mean(1)
    p_i, p_j = sm[:, si:ei].mean(), sm[:, sj:ej].mean()
    weak = (q_j - q_i) < min_spread * (p_j - p_i)
    gain[weak], offset[weak] = 1.0, p_i - q_i[weak]
    print(f"[*] offset-only fallback (spread < {min_spread} x global): {int(weak.sum())} pixels")
    return (gain.reshape(size_h, size_w).astype(np.float64), offset.reshape(size_h, size_w).astype(np.float64))


def write_mem(path, arr, bits):
    mask, digits = (1 << bits) - 1, (bits + 3) // 4
    with open(path, "w") as f:
        f.write("\n".join(f"{int(v) & mask:0{digits}x}" for v in arr.ravel()) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder of raw 16-bit PNG frames")
    ap.add_argument("--board", required=True, choices=BOARDS, help="FPGA on the Nexys A7 (read the chip)")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "gen"))
    ap.add_argument("--nuc-repo", default=os.path.join(HERE, "..", "..", "reference", "NUC"))
    ap.add_argument("--frame", type=int, default=None, help="frame index to display (default: middle)")
    ap.add_argument("--min-spread", type=float, default=0.5,
                    help="pixels whose temporal spread is below this fraction of the global spread get "
                         "offset-only correction (gain=1); 0 = the senior's algorithm unchanged")
    a = ap.parse_args()

    sys.path.insert(0, os.path.abspath(a.nuc_repo))
    from algorithms import SceneBasedTwoPointNUC
    from data import DataSetHandler
    from utils import col_mad, row_mad

    part, size = BOARDS[a.board]
    frames = DataSetHandler(a.data, ext="png").load()
    h, w = frames[0].shape
    if min(h, w) < size:
        sys.exit(f"frames are {w}x{h}, need at least {size}x{size}")
    y0, x0 = (h - size) // 2, (w - size) // 2
    frames = [f[y0:y0 + size, x0:x0 + size] for f in frames]
    print(f"[*] {len(frames)} frames, centre crop {size}x{size} at x={x0}, y={y0}")

    gain, offset = two_point_calibration(frames, a.min_spread, SceneBasedTwoPointNUC)
    print(f"[*] gain [{gain.min():.4f}, {gain.max():.4f}]  offset [{offset.min():.1f}, {offset.max():.1f}]")

    g_q = np.clip(np.round(gain * (1 << GAIN_FRAC)), 0, G_MAX).astype(np.int64)
    o_q = np.clip(np.round(offset), O_MIN, O_MAX).astype(np.int64)
    clipped = (g_q != np.round(gain * (1 << GAIN_FRAC))) | (o_q != np.round(offset))
    print(f"[*] pixels clipped to fixed-point range: {int(clipped.sum())}")

    idx = len(frames) // 2 if a.frame is None else a.frame
    raw = frames[idx].astype(np.int64)
    cor = ((raw * g_q) >> GAIN_FRAC) + o_q  # bit-exact copy of RTL stages 3-4

    # self-check: fixed point must match the float algorithm to a couple of counts
    err = np.abs(cor - (gain * raw + offset))[~clipped]
    print(f"[*] fixed-point vs float: max err {err.max():.2f}, mean {err.mean():.3f} counts")
    assert err.max() < 3, "fixed-point model drifted from the float NUC"

    raw_lo, raw_mul = window(raw)
    cor_lo, cor_mul = window(cor)
    assert max(abs(raw_lo), abs(cor_lo), np.abs(cor).max()) < (1 << 20), "values exceed RTL widths"

    # 8-bit window in front of CLAHE (rtl/nuc_clahe_top.v): 1..99 percentile of the whole corrected
    # sequence, so every frame uses the same mapping. 8-bit value = clamp(((cor - lo) * mul) >> 16, 0, 255)
    seq = np.clip(((np.stack(frames).astype(np.int64) * g_q) >> GAIN_FRAC) + o_q, 0, 65535)
    p1, p99 = np.percentile(seq, [1, 99])
    cl_lo = int(np.floor(p1))
    cl_mul = int(round(256 * 65536 / max(p99 - cl_lo, 1)))
    assert 0 < cl_mul <= G_MAX and 0 <= cl_lo < 65536, "CLAHE window exceeds RTL widths"

    rawn, corn = raw / 65535.0, cor / 65535.0
    print(f"[*] frame {idx}: column MAD {col_mad(rawn):.6f} -> {col_mad(corn):.6f}, "
          f"row MAD {row_mad(rawn):.6f} -> {row_mad(corn):.6f}")

    os.makedirs(a.out, exist_ok=True)
    write_mem(os.path.join(a.out, "raw.mem"), raw, 16)
    write_mem(os.path.join(a.out, "gain.mem"), g_q, 18)
    write_mem(os.path.join(a.out, "offset.mem"), o_q, 18)
    with open(os.path.join(a.out, "params.vh"), "w") as f:
        f.write("// generated by python/export_mem.py - do not edit\n"
                f"localparam IMG_BITS = {size.bit_length() - 1};\n"
                f"localparam integer RAW_LO = {raw_lo}, RAW_MUL = {raw_mul};\n"
                f"localparam integer COR_LO = {cor_lo}, COR_MUL = {cor_mul};\n"
                f"localparam integer CL_LO = {cl_lo}, CL_MUL = {cl_mul};\n")
    with open(os.path.join(a.out, "part.txt"), "w") as f:
        f.write(part + "\n")

    left = to_level(raw, raw_lo, raw_mul)
    scale = PANE // size
    cv2.imwrite(os.path.join(a.out, "expected_sw0.png"), screen(left, left, scale) * 17)
    cv2.imwrite(os.path.join(a.out, "expected_sw1.png"), screen(left, to_level(cor, cor_lo, cor_mul), scale) * 17)
    print(f"[-] wrote {os.path.abspath(a.out)} for {part}")


if __name__ == "__main__":
    main()
