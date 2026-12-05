"""Flow diagrams for the Phase A write-up: one per NUC/BPR algorithm.
Run: python make_diagrams.py  -> PNGs next to this file."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = "Times New Roman"
OUT = Path(__file__).parent
IO, STEP, KEY = "#eef1f5", "#dbe6f4", "#fbe3c4"   # input/output, normal step, the step that makes the method special

def box(ax, x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec="#33475b", lw=1.1))
    ax.text(x, y, text, ha="center", va="center", fontsize=10.5, wrap=True)

def arrow(ax, p, q, rad=0.0, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=12, lw=1.1, color="#33475b",
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls, shrinkA=0, shrinkB=0))

def flow(name, steps, key=(), loop=None, side=None, title=None, w=1.55, gap=0.42, h=0.78):
    """steps: main left-to-right boxes. loop=(from, to, label): feedback arrow drawn under the row.
    side=(above_index, text): an extra input box above a step, with an arrow down into it."""
    n = len(steps)
    width = n * w + (n - 1) * gap
    top = 1.35 if side else 0.0
    bottom = 0.75 if loop else 0.0
    fig, ax = plt.subplots(figsize=(width * 0.98 + 0.3, h + top + bottom + 0.35))
    ax.set_xlim(-0.15, width + 0.15); ax.set_ylim(-h / 2 - bottom - 0.1, h / 2 + top + 0.1)
    ax.axis("off")
    xs = [w / 2 + i * (w + gap) for i in range(n)]
    for i, (x, s) in enumerate(zip(xs, steps)):
        fc = IO if i in (0, n - 1) else (KEY if i in key else STEP)
        box(ax, x, 0, w, h, s, fc)
        if i:
            arrow(ax, (xs[i - 1] + w / 2, 0), (x - w / 2, 0))
    if loop:
        a, b, label = loop
        ya = -h / 2
        ax.plot([xs[a], xs[a], xs[b], xs[b]], [ya, ya - 0.45, ya - 0.45, ya - 0.45], color="#33475b", lw=1.1)
        arrow(ax, (xs[b], ya - 0.45), (xs[b], ya))
        ax.text((xs[a] + xs[b]) / 2, ya - 0.58, label, ha="center", va="top", fontsize=9.5, style="italic")
    if side:
        i, text = side
        box(ax, xs[i], h / 2 + 0.85, w * 1.25, 0.62, text, KEY)
        arrow(ax, (xs[i], h / 2 + 0.85 - 0.31), (xs[i], h / 2))
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

D = [
 ("01_constant_statistics",
  ["Raw video\nframes", "Running mean\nof each pixel", "Running spread\nof each pixel", "(raw − mean)\n÷ spread", "Corrected\nframe"],
  dict(key=(1, 2), loop=(3, 1, "updated every frame"))),
 ("02_standard_lms",
  ["Raw frame", "Correct:\ngain × raw\n+ offset", "Smooth it →\n\"desired\" image", "Error =\ndesired −\ncorrected", "Corrected\nframe"],
  dict(key=(2, 3), loop=(3, 1, "nudge gain & offset to shrink the error"))),
 ("03_adaptive_lms",
  ["Raw frame", "Correct:\ngain × raw\n+ offset", "Smooth it →\n\"desired\" image", "Error =\ndesired −\ncorrected", "Corrected\nframe"],
  dict(key=(3,), loop=(3, 1, "update with a per-pixel step size"),
       side=(3, "Step size per pixel\n(smaller at strong edges)"))),
 ("04_gated_lms",
  ["Raw frame", "Correct:\ngain × raw\n+ offset", "Smooth it →\n\"desired\" image", "Gate: desired\nchanged > T?", "Corrected\nframe"],
  dict(key=(3,), loop=(3, 1, "yes → update gain & offset;  no → skip (no ghost)"))),
 ("05_two_point",
  ["Many video\nframes", "Sort each\npixel's values\nover time", "Split into\nuniform\nregions", "Pick low &\nhigh regions", "Solve gain\n& offset\n(all pixels)", "Gain/offset\ntables"],
  dict(key=(3,), side=(3, "Prior from lab\nblackbody images"))),
 ("06_multi_segment",
  ["Many images", "Sort each\npixel's values", "Find near-\nlinear regions", "Fit a straight\nline per\nsegment", "Piecewise\ncorrection\nper pixel"],
  dict(key=(2, 3))),
 ("07_stripe_aware_attention",
  ["One noisy\nimage", "Network 1:\nremove random\nnoise, keep\nstripes", "Network 2:\ncolumn-wise\nstripe\nattention", "Clean\nimage"],
  dict(key=(2,))),
 ("08_low_rank",
  ["One noisy\nimage", "Stage 1:\nremove stripes\n(directional TV,\nADMM)", "Stage 2: group\nsimilar\npatches", "Keep main\npatterns\n(SVD)", "Clean\nimage"],
  dict(key=(1, 3))),
 ("09_bpr_wang_3d_network",
  ["7 consecutive\nframes", "3-D network:\ngain map", "3-D network:\noffset map", "Per pixel: drop\nmax & min of 7,\naverage rest", "raw × gain\n+ offset", "Corrected\n(bad pixels\nfixed)"],
  dict(key=(3,))),
 ("10_bpr_hybrmamba_gph",
  ["Input\nimage", "3×3 median\nfilter", "Gate M =\nσ(conv[input,\nmedian])", "M·median +\n(1−M)·input", "Rest of network:\nstripes (FFT)\n+ detail", "Clean\nimage"],
  dict(key=(2, 3))),
]

if __name__ == "__main__":
    for name, steps, kw in D:
        flow(name, steps, **kw)
    print("wrote", len(D), "diagrams to", OUT)
