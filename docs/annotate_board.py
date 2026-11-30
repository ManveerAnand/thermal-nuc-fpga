"""One self-contained annotated photo of the Nexys A7: every part the design uses, with its
FPGA pins, in labels around the photo joined to the part by a leader line.
usage: python annotate_board.py <board photo> <output image>"""
import sys

from PIL import Image, ImageDraw, ImageFont

src, dst = sys.argv[1], sys.argv[2]
board = Image.open(src).convert("RGB")
BW, BH = board.size
LM, RM, TM, BMARGIN = 540, 560, 80, 20  # margins around the photo
W, H = LM + BW + RM, TM + BH + BMARGIN

F = "C:/Windows/Fonts/"
title_f = ImageFont.truetype(F + "segoeuib.ttf", 34)
head_f = ImageFont.truetype(F + "segoeuib.ttf", 24)
body_f = ImageFont.truetype(F + "segoeui.ttf", 21)
pin_f = ImageFont.truetype(F + "consola.ttf", 20)
num_f = ImageFont.truetype(F + "segoeuib.ttf", 22)

# n, box on the photo (x0, y0, x1, y1), colour, side, label top y, heading, lines (lines starting "@" are pins)
parts = [
    (3, (410, 180, 495, 320), "#e60000", "L", 40, "Power switch", ["Board ON / OFF"]),
    (2, (270, 300, 350, 350), "#ff8c00", "L", 150, "JP3 power jumper", ["Set to USB: powered by the PROG cable"]),
    (1, (210, 370, 310, 450), "#00a000", "L", 265, "PROG / UART micro-USB (J6)",
     ["USB-JTAG programming (FTDI FT2232HQ)", "5 V power + USB-UART link to the laptop"]),
    (5, (715, 605, 860, 750), "#00a000", "L", 445, "FPGA: Artix-7 XC7A100T-1CSG324C",
     ["63,400 LUTs · 4,860 Kb BRAM · 240 DSP", "@CLK100MHZ: E3 (100 MHz oscillator)"]),
    (10, (722, 782, 846, 868), "#7a7a7a", "L", 630, "DDR2 memory, 128 MiB",
     ["ISSI IS43DR16640 (64M x 16) on this board", "Next step: full-resolution frames/tables"]),
    (7, (403, 878, 1012, 1008), "#c800c8", "L", 815, "8-digit 7-segment display",
     ["@CA-CG: T10 R10 K16 K13 P15 T11 L18", "@AN0-7: J17 J18 T9 J14 P14 T14 K2 U13",
      "@DP: H15   (all active low)", "F = measured µs per frame, P = pixels corrected"]),
    (4, (895, 110, 1205, 300), "#003ce6", "R", 40, "VGA connector",
     ["@R[3:0]: A4 C5 B4 A3", "@G[3:0]: A6 B6 A5 C6", "@B[3:0]: D8 D7 C7 B7", "@HS: B11   VS: B12",
      "640x480 @ 59.5 Hz, 4-bit grey"]),
    (11, (1035, 425, 1115, 470), "#7a7a7a", "R", 330, "JP1 mode jumper", ["Any position: JTAG always works"]),
    (6, (900, 555, 975, 605), "#c88c00", "R", 455, "DONE LED (LD21)", ["Lights when the bitstream is loaded"]),
    (8, (1128, 1005, 1188, 1162), "#005aa0", "R", 745, "SW1 + LED1",
     ["@SW1: L16   LED1: K15", "Display mode: F (time) / P (pixels)"]),
    (9, (1190, 1005, 1256, 1162), "#c800c8", "R", 935, "SW0 + LED0",
     ["@SW0: J15   LED0: H17", "NUC off / on (right half of screen)"]),
]

img = Image.new("RGB", (W, H), "white")
img.paste(board, (LM, TM))
d = ImageDraw.Draw(img)
d.text((LM, 18), "Digilent Nexys A7-100T as used in the NUC demo: parts and FPGA pins", font=title_f, fill="#0b5d3b")


def badge(x, y, n, col):
    d.ellipse((x - 17, y - 17, x + 17, y + 17), fill=col, outline="white", width=2)
    d.text((x, y), str(n), font=num_f, fill="white", anchor="mm")


for n, (x0, y0, x1, y1), col, side, ly, head, lines in parts:
    bx0, by0, bx1, by1 = x0 + LM, y0 + TM, x1 + LM, y1 + TM
    d.rectangle((bx0, by0, bx1, by1), outline=col, width=5)
    lh = 52 + 27 * len(lines)
    lx0, lx1 = (14, LM - 24) if side == "L" else (LM + BW + 24, W - 14)
    ly1 = ly + TM + lh
    d.rounded_rectangle((lx0, ly + TM, lx1, ly1), radius=10, outline=col, width=3, fill="#fafafa")
    badge(lx0 + 26, ly + TM + 24, n, col)
    d.text((lx0 + 52, ly + TM + 9), head, font=head_f, fill="#111")
    for i, t in enumerate(lines):
        f, t = (pin_f, t[1:]) if t.startswith("@") else (body_f, t)
        d.text((lx0 + 18, ly + TM + 42 + 27 * i), t, font=f, fill="#222")
    # leader line: label edge -> nearest side of the part's box
    sx, sy = (lx1, ly + TM + 24) if side == "L" else (lx0, ly + TM + 24)
    ex = bx0 if side == "L" else bx1
    ey = min(max(sy, by0), by1)
    d.line((sx, sy, ex, ey), fill=col, width=3)
    d.ellipse((ex - 6, ey - 6, ex + 6, ey + 6), fill=col)
    badge(bx0 + 2, by0 - 2, n, col)

img.save(dst, quality=92)
