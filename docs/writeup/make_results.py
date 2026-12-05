"""Sections 3 and 4 of the write-up. The numbers in the tables come from docs/bench_software/*.json.
Run: python make_results.py  -> results_section.md (for the repo) and results_section.html (to paste in the Google Doc)"""
import base64
import html
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / "bench_software"
nuc = json.loads((BENCH / "nuc.json").read_text())["results"]
bpr = json.loads((BENCH / "bpr.json").read_text())
NAMES = {"Real-Time Two-Point": "Real-Time Two-Point", "Multi-Segment": "Multi-Segment Statistical"}


def nuc_rows(f):
    rows = [(NAMES.get(n, n), s["tuned" if "tuned" in s else "default"]) for n, s in nuc.items()]
    return [[n] + f(r) for n, r in rows]


def ms(r):
    v = r["low"].get("ms")
    if v is None:
        return "–"
    t = f"{v:,.0f} ms" if v >= 100 else f"{v:.1f} ms"
    return t + (f" (+ {r['low']['cal_s']:.1f} s once)" if r["low"].get("cal_s") else "")


T2 = [["Algorithm", "Low noise", "High noise", "Stripes"]] + nuc_rows(
    lambda r: [f"{r[t]['psnr']:.2f} / {r[t]['ssim']:.3f}" for t in ("low", "high", "stripes")])
T3 = [["Algorithm", "Fixed noise left", "Sky background error", "Error on the bats", "Fixed pattern left, real clip", "Time per frame"]] + nuc_rows(
    lambda r: [f"{r['low'][k]:.1f}" for k in ("fine_counts", "background_counts", "bats_rmse_counts")]
    + [f"{r['real']['fpn_counts']:.2f}", ms(r)])
T4 = [["Method", "Stuck pixels: PSNR", "Stuck: found", "Weak pixels: PSNR", "Weak: found", "Good pixels changed per frame"]]
for key, name in (("no correction", "No correction"), ("median everywhere", "3 × 3 median on every pixel"),
                  ("detect, one frame", "Detect in each frame, replace"),
                  ("detect, 100 frames", "Detect once from 100 frames, replace")):
    e, w = bpr["extreme"][key], bpr["weak"][key]
    found = lambda r: "–" if key in ("no correction", "median everywhere") else f"{r['found_pct']:.1f}%"  # noqa: E731
    T4.append([name, f"{e['psnr']:.2f} dB", found(e), f"{w['psnr']:.2f} dB", found(w),
               "all" if key == "median everywhere" else f"{w['good_px_changed_per_frame']:,.0f}"])

DOC = [
 ("h1", "3. Experimental Setup"),
 ("h2", "3.1 Performance Analysis on Software"),
 ("p", "All tests in this section ran on a laptop, in Python. No FPGA was used. The laptop has an AMD Ryzen 7 7840HS processor and 16 GB of RAM, and the programs use Python 3.12, NumPy and OpenCV. The graphics card was not used."),
 ("p", "**Data split.** The first 100 frames of the clip are used for calibration or warm-up. The scores come from 20 frames of the second half (every 5th frame), and they are the same 20 frames for every algorithm."),
 ("p", "**Known-noise tests.** To measure an error, we need to know the correct image. We therefore take the recorded clip as the correct image, add a noise pattern that we know, and check how well each algorithm brings the clip back. The pattern is the same in every frame, like real fixed-pattern noise. There are three levels:"),
 ("li", "**Low:** each pixel's gain is changed by up to ±5%, and its offset by a random amount with a standard deviation of about 22 counts. These are the low-noise values of Wang et al. [10]."),
 ("li", "**High:** gain up to ±15%, offset standard deviation about 108 counts. These are the high-noise values of Wang et al. [10]."),
 ("li", "**Stripes:** every column gets its own offset, between 0 and 165 counts. This is the stripe strength in the published code of Liu et al. [8]."),
 ("p", "**Real-clip test.** We also run every algorithm on the clip exactly as it was recorded. There is no correct image here, so we measure only how much fixed pattern is left."),
 ("p", "**Algorithms tested.** We ran algorithms 1 to 6 using the Python code linked in Section 1.2. The Multi-Segment code gives one correction per row, so we ran it in a way that gives one per pixel. For Two-Point, pixels whose value hardly changes in the calibration frames get an offset correction only. Low-Rank Approximation is our own Python version of the authors' MATLAB code, and we have not yet checked it number by number against the original. Stripe-Aware Attention was not run, because we found no public code or trained model for it."),
 ("p", "**Settings.** The default settings were not made for this clip. We therefore tried several values for each algorithm on the first 100 frames, with a different random noise pattern, and kept the best ones. The results below use these tuned settings."),
 ("p", "**Scores.** PSNR measures the pixel error and SSIM measures how similar the structure of two images is. Higher is better for both. The algorithms give their output in different units, so each output is first brought to the same scale with a single gain and offset for the whole clip. We also measure the time per 256 × 256 frame."),
 ("p", "**BPR test.** We make 0.5% of the pixels bad (328 pixels), the same share as in the HybrMamba tests [11]. There are two kinds: **stuck** pixels, fixed at 2,000 or 5,000 counts, and **weak** pixels, which still respond but are wrong by 55 to 220 counts. We compare three classic methods: a 3 × 3 median on every pixel, finding bad pixels again in each frame, and finding them once from 100 frames. In the last two, a pixel is called bad if it is too far from the median of its neighbours, and it is replaced by the mean of its good neighbours. The detection limit is chosen on the first 100 frames with a different set of bad pixels. The two neural networks of Section 1.3 were not run. HybrMamba has no public code that we could find. The code and trained model of Wang et al. are public, and running them is a possible next step."),
 ("h1", "4. Results"),
 ("h2", "4.1 NUC Algorithms"),
 ("p", "Table 2 gives the scores for the three known-noise tests. Figures 11 and 12 show the same frame after each algorithm."),
 ("table", T2),
 ("cap", "Table 2. PSNR (dB) / SSIM of each algorithm on the known-noise tests. Higher is better."),
 ("img", "nuc_high.png", 420),
 ("cap", "Figure 11. High-noise test, frame 150. All images use the same brightness range."),
 ("img", "nuc_stripes.png", 420),
 ("cap", "Figure 12. Stripe test, frame 150. All images use the same brightness range."),
 ("p", "**The LMS family gives the best result on this clip.** Adaptive LMS is best for low and high noise, and Gated LMS is best for stripes. Standard LMS is close behind, but it leaves dark trails behind the bats (Figure 11). This is the ghosting described in Section 1.2. The trails are much weaker with Adaptive and Gated LMS."),
 ("p", "**Two-Point and Multi-Segment remove the noise but also flatten the sky.** Table 3 splits the error into parts. These two leave the least fixed noise (about 3.5 counts, against 20.9 before correction), but their background error is about 43 counts. They assume that every pixel sees the same range of values over time. Here the camera does not move, so the sky is always brighter at the bottom of the image, and the algorithms treat this as noise. On the low-noise test their PSNR is even lower than with no correction, and Constant Statistics has the same problem. We checked this by running Two-Point and Multi-Segment on the clip with no noise added: they still reached only about 26 to 27 dB. A moving camera or a more varied scene should help, but we have not tested this."),
 ("p", "**Low-Rank Approximation works on stripes but not on strong pixel noise.** It brings the stripe test from 28.04 to 33.81 dB, but with high noise it leaves horizontal streaks (Figure 11). It uses one frame at a time, so it cannot use the fact that the noise stays the same from frame to frame. It also blurs some of the small bats."),
 ("table", T3),
 ("cap", "Table 3. Where the error comes from (low-noise test, in raw counts), the fixed pattern left on the real clip (in raw counts), and the time per frame. Lower is better everywhere."),
 ("p", "**Real clip.** The recorded clip is already quite clean: its fixed pattern is only 2.71 counts. Low-Rank, Multi-Segment and Two-Point reduce it the most. Standard LMS makes it slightly worse (3.23), because its trails add a new pattern."),
 ("p", "**Speed.** Two-Point is the fastest for each frame, because after one calibration it only does gain × raw + offset. This is the operation our FPGA design uses. The LMS algorithms take about 3 to 10 ms, and Low-Rank takes about 7 seconds per frame in our Python version. Times changed by up to about 1.5 times between runs, so they should be read as approximate."),
 ("h2", "4.2 Bad Pixel Replacement"),
 ("table", T4),
 ("cap", "Table 4. Results of the classic BPR methods with 328 bad pixels added. The last column is for the weak-pixel test."),
 ("img", "bpr.png", 450),
 ("cap", "Figure 13. BPR test, frame 150. Top row: stuck pixels. Bottom row: weak pixels."),
 ("p", "**Finding bad pixels once from 100 frames works best.** It found all 328 bad pixels in both tests and changed no good pixel. A bad pixel stays in the same place while the bats move, so using many frames separates the two. Wang et al. use the same idea with seven frames [10]."),
 ("p", "**Working on one frame at a time damages the bats.** Small bright bats look like bad pixels in a single frame. The per-frame method changed about 800 good pixels in every frame and missed about a quarter of the weak bad pixels. The median on every pixel also blurs the image. For weak pixels, both of these methods gave a lower PSNR than no correction at all."),
 ("h2", "4.3 Limits of These Tests"),
 ("li", "All results come from one clip with a camera that does not move. The order of the algorithms can change on other scenes."),
 ("li", "The noise and the bad pixels were added by us. A test on raw frames from the actual detector, with its bad-pixel map, would be stronger."),
 ("li", "Stripe-Aware Attention, the network of Wang et al. and HybrMamba were not run. Their own papers report results on other data, which cannot be compared directly with the tables above."),
]


def md(b):
    k, v = b[0], b[1]
    if k == "table":
        return "\n".join(["| " + " | ".join(v[0]) + " |", "|" + "---|" * len(v[0])] + ["| " + " | ".join(r) + " |" for r in v[1:]])
    return {"h1": "## ", "h2": "### ", "li": "- "}.get(k, "") + (f"![](../bench_software/{v})" if k == "img" else f"*{v}*" if k == "cap" else v)


F = "font-family:'Times New Roman';color:#000;"


def ht(b):
    k, v = b[0], b[1]
    if k == "table":
        cell = lambda t, x, i: (f'<td style="border:1px solid #000;padding:3pt;{"background-color:#d9e2f3;" if t else ""}">'  # noqa: E731
                                f'<p style="margin:0;text-align:{"left" if i == 0 else "center"}"><span style="{F}font-size:10pt;font-weight:{700 if t else 400}">{html.escape(x)}</span></p></td>')
        return '<table style="border-collapse:collapse">' + "".join(
            "<tr>" + "".join(cell(n == 0, x, i) for i, x in enumerate(r)) + "</tr>" for n, r in enumerate(v)) + "</table>"
    if k == "img":
        d = base64.b64encode((BENCH / v).read_bytes()).decode()
        return f'<p style="text-align:center"><img src="data:image/png;base64,{d}" width="{round(b[2] * 4 / 3)}"></p>'
    t = re.sub(r"\*\*(.+?)\*\*", r'</span><span style="%sfont-size:12pt;font-weight:700">\1</span><span style="%sfont-size:12pt;font-weight:400">' % (F, F), html.escape(v, quote=False))
    if k in ("h1", "h2"):
        return f'<{k} style="margin-bottom:6pt"><span style="{F}font-size:{16 if k == "h1" else 14}pt;font-weight:700">{t}</span></{k}>'
    if k == "cap":
        return f'<p style="text-align:center;margin-bottom:8pt"><span style="{F}font-size:11pt;font-style:italic">{t}</span></p>'
    body = f'<span style="{F}font-size:12pt;font-weight:400">{t}</span>'
    return f"<ul><li>{body}</li></ul>" if k == "li" else f'<p style="text-align:justify;margin-bottom:8pt">{body}</p>'


(HERE / "results_section.md").write_text("\n\n".join(map(md, DOC)).replace("\n\n- ", "\n- ") + "\n", encoding="utf-8")
(HERE / "results_section.html").write_text('<meta charset="utf-8">' + "".join(map(ht, DOC)).replace("</ul><ul>", ""), encoding="utf-8")
