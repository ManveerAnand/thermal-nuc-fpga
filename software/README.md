# Software performance analysis (laptop only)

Tests the NUC and bad-pixel algorithms from the report on one real thermal clip (BU-TIV Davis 2008,
seq 2, camera B, centre 256×256, 200 frames). Results and figures go to `../docs/bench_software/`.

| File | What it is |
|---|---|
| `bench_nuc.py` | NUC test: real, clean, low, high, stripes (3 noise seeds), all methods |
| `bench_bpr.py` | Bad-pixel test: 0.5 % stuck or weak pixels (3 seeds) |
| `low_rank.py` | Our NumPy port of Liu et al.'s Low-Rank method |
| `stripe_aware.py` | **Our implementation** of the Stripe-Aware Attention network (Wu et al., IEEE TMM 2025, [doi](https://doi.org/10.1109/TMM.2025.3535366)). No code was published. |
| `hybrmamba.py` | **Our implementation** of HybrMamba (Zhang et al., IEEE Sensors J. 2026, [doi](https://doi.org/10.1109/JSEN.2026.3729000)). No code was published. |
| `train_dl.py` | Trains the two networks above on frames 0-99 only → `weights/*.pt` |
| `run_wang.py` | Runs Wang et al.'s own trained model ([BPNUC-OS3DNet](https://github.com/TeliangWang/BPNUC-OS3DNet)) |

The two networks follow the papers' text and figures. They are smaller than in the papers so they train
on a laptop CPU (Stripe-Aware 4C = 32; HybrMamba C = 32, 4 blocks instead of 60, 6). Each file lists
the places where the paper leaves a choice open.

## Run

```
python -m venv .venv && .venv/Scripts/pip install numpy scipy opencv-python scikit-learn torch
python software/stripe_aware.py && python software/hybrmamba.py   # self-tests
python software/train_dl.py stripe_aware 3000
python software/train_dl.py hybrmamba 1500
# Wang et al. (optional): TensorFlow in its own venv + the authors' repo
python -m venv .venv-tf && .venv-tf/Scripts/pip install tensorflow
git clone https://github.com/TeliangWang/BPNUC-OS3DNet external/BPNUC-OS3DNet
python software/bench_nuc.py
python software/bench_bpr.py
```
