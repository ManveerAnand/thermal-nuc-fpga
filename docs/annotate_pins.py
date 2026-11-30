"""Number the board parts used by the design; the report's pin table uses the same numbers."""
import sys

import cv2

src, dst = sys.argv[1], sys.argv[2]
img = cv2.imread(src)

# (x0, y0, x1, y1), BGR colour; numbered in list order
marks = [
    ((210, 370, 310, 450), (0, 160, 0)),      # 1 PROG/UART micro-USB
    ((270, 300, 350, 350), (0, 140, 255)),    # 2 JP3
    ((410, 180, 495, 320), (0, 0, 230)),      # 3 power switch
    ((895, 110, 1205, 300), (230, 60, 0)),    # 4 VGA
    ((715, 605, 860, 750), (0, 160, 0)),      # 5 FPGA
    ((900, 555, 975, 605), (0, 140, 200)),    # 6 DONE LED
    ((403, 878, 1012, 1008), (200, 0, 200)),  # 7 7-segment display
    ((1128, 1005, 1188, 1162), (160, 90, 0)), # 8 SW1 + LED1
    ((1190, 1005, 1256, 1162), (200, 0, 200)),# 9 SW0 + LED0
]
for n, ((x0, y0, x1, y1), col) in enumerate(marks, 1):
    cv2.rectangle(img, (x0, y0), (x1, y1), col, 4)
    cx, cy = x0 + 2, y0 - 2
    cv2.circle(img, (cx, cy), 22, col, -1)
    cv2.circle(img, (cx, cy), 22, (255, 255, 255), 2)
    cv2.putText(img, str(n), (cx - 9, cy + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
cv2.imwrite(dst, img)
