"""Board test for the streaming designs.

Sends raw frames to the FPGA over USB-UART, receives each processed frame and the FPGA's own clock
counts, checks every pixel against the model, and writes into --out:
  stream_results.json        per-frame clocks, link time, mismatches, plus a summary
  stream_side_by_side.mp4    every frame streamed, raw beside the FPGA output
  frame_XXX.png              the same view for a few frames
Default: rtl/nuc_uart_top.v (NUC only; model = fixed-point NUC).
--clahe: rtl/nuc_clahe_top.v (NUC -> 8-bit -> CLAHE; model = OpenCV's CLAHE on the 8-bit frame).
usage: python stream_test.py --port COM12 --data <raw PNG folder> --out <folder> [--frames 200] [--clahe]
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import serial

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # python -I leaves the script's folder off sys.path
from clahe_model import nuc, to8  # noqa: E402
CLOCK_HZ = 100e6


def read_mem(path, bits, signed):
    v = np.array([int(l, 16) for l in open(path) if l.strip()], dtype=np.int64)
    return np.where(v >= 1 << (bits - 1), v - (1 << bits), v) if signed else v


def stretch(img):
    lo, hi = np.percentile(img, [1, 99])
    return (np.clip((img.astype(np.float64) - lo) / max(hi - lo, 1), 0, 1) * 255).astype(np.uint8)


def panels(images, titles):
    """Images side by side at 2x, each with its title above it."""
    cells = []
    for img, title in zip(images, titles):
        c = cv2.cvtColor(cv2.resize(img, (512, 512), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        c = cv2.copyMakeBorder(c, 44, 0, 0, 16, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(c, title, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 2)
        cells.append(c)
    return np.hstack(cells)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True)
    ap.add_argument("--data", required=True, help="folder of raw 16-bit PNG frames")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gen", default=os.path.join(HERE, "..", "gen"), help="folder with gain.mem, offset.mem, params.vh")
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--baud", type=int, default=2_000_000)
    ap.add_argument("--clahe", action="store_true", help="the board runs nuc_clahe_top.bit")
    a = ap.parse_args()

    g = read_mem(os.path.join(a.gen, "gain.mem"), 18, False)
    o = read_mem(os.path.join(a.gen, "offset.mem"), 18, True)
    params = open(os.path.join(a.gen, "params.vh")).read()
    cl_lo = int(params.split("CL_LO = ")[1].split(",")[0]) if a.clahe else 0
    cl_mul = int(params.split("CL_MUL = ")[1].split(";")[0]) if a.clahe else 0
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    n = int(round(np.sqrt(g.size)))
    files = sorted(f for f in os.listdir(a.data) if f.endswith(".png"))[: a.frames]
    os.makedirs(a.out, exist_ok=True)
    hdr = 13 if a.clahe else 5
    reply_len = hdr + (n * n if a.clahe else 2 * n * n)

    video, rows, bad_total = None, [], 0
    with serial.Serial(a.port, a.baud, timeout=5) as ser:
        ser.reset_input_buffer()
        t_start = time.perf_counter()
        for i, name in enumerate(files):
            img = cv2.imread(os.path.join(a.data, name), cv2.IMREAD_UNCHANGED)
            y0, x0 = (img.shape[0] - n) // 2, (img.shape[1] - n) // 2  # same centre crop as export_mem.py
            raw = img[y0:y0 + n, x0:x0 + n].astype(np.int64)

            t0 = time.perf_counter()
            ser.write(b"\xA5" + raw.astype("<u2").tobytes())
            reply = ser.read(reply_len)
            dt = time.perf_counter() - t0
            if len(reply) != reply_len or reply[0] != 0x5A:
                raise SystemExit(f"frame {i}: got {len(reply)} of {reply_len} bytes, header {reply[:1].hex()}; "
                                 f"is the board programmed with the matching bitstream and on {a.port}?")
            passes = [int.from_bytes(reply[1 + 4 * k:5 + 4 * k], "little") for k in range((hdr - 1) // 4)]
            clocks = sum(passes)

            cor = nuc(raw.ravel(), g, o).reshape(n, n)
            if a.clahe:
                out = np.frombuffer(reply[hdr:], np.uint8).reshape(n, n)
                v8 = to8(cor, cl_lo, cl_mul)
                model = clahe.apply(v8)
                view = panels([stretch(raw), v8, out],
                              [f"Raw input, frame {i}", "After NUC, 8-bit", f"FPGA NUC+CLAHE: {clocks / 1e5:.3f} ms"])
            else:
                out = np.frombuffer(reply[hdr:], "<u2").astype(np.int64).reshape(n, n)
                model = cor
                view = panels([stretch(raw), stretch(out)],
                              [f"Raw input, frame {i}", f"FPGA output: {clocks} clocks = {clocks / 1e5:.3f} ms"])
            bad = int((out != model).sum())
            bad_total += bad
            row = {"frame": i, "file": name, "fpga_clocks": clocks, "fpga_ms": clocks / CLOCK_HZ * 1e3,
                   "round_trip_s": dt, "mismatched_pixels": bad}
            if a.clahe:
                row["pass_clocks"] = passes
            rows.append(row)
            if video is None:
                video = cv2.VideoWriter(os.path.join(a.out, "stream_side_by_side.mp4"),
                                        cv2.VideoWriter_fourcc(*"mp4v"), 10, (view.shape[1], view.shape[0]))
            video.write(view)
            if i in (0, len(files) // 2, len(files) - 1):
                cv2.imwrite(os.path.join(a.out, f"frame_{i:03d}.png"), view)
            print(f"frame {i:3d}: {clocks} clocks = {clocks / CLOCK_HZ * 1e3:.4f} ms on the FPGA"
                  f"{' ' + str(passes) if a.clahe else ''}, round trip {dt:.3f} s, mismatched pixels {bad}")
        total = time.perf_counter() - t_start
    video.release()

    clk = [r["fpga_clocks"] for r in rows]
    summary = {
        "design": "nuc_clahe_top" if a.clahe else "nuc_uart_top",
        "frames": len(rows), "pixels_per_frame": n * n, "mismatched_pixels_total": bad_total,
        "fpga_clocks_min": min(clk), "fpga_clocks_max": max(clk),
        "fpga_ms_per_frame": max(clk) / CLOCK_HZ * 1e3, "fpga_fps": CLOCK_HZ / max(clk),
        "round_trip_s_mean": float(np.mean([r["round_trip_s"] for r in rows])), "loop_fps": len(rows) / total,
        "bytes_in_per_frame": 1 + 2 * n * n, "bytes_out_per_frame": reply_len, "baud": a.baud,
    }
    if a.clahe:
        summary["pass_clocks_max"] = [max(r["pass_clocks"][k] for r in rows) for k in range(3)]
    with open(os.path.join(a.out, "stream_results.json"), "w") as f:
        json.dump({"summary": summary, "frames": rows}, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
