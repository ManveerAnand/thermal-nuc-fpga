"""Compare a simulated VGA frame with the exporter's expected screen.
usage: python check_sim.py gen/sim_frame.txt gen/expected_sw1.png"""
import sys

import cv2
import numpy as np

sim = np.array([[int(c, 16) for c in line.strip()] for line in open(sys.argv[1]) if line.strip()])
exp = cv2.imread(sys.argv[2], cv2.IMREAD_GRAYSCALE).astype(int) // 17
bad = np.argwhere(sim != exp)
print(f"{len(bad)} mismatching pixels out of {exp.size}")
if len(bad):
    print("first (y, x):", bad[:5].tolist())
    sys.exit(1)
