"""Run Wang et al.'s published trained model (TGRS 2025, github.com/TeliangWang/BPNUC-OS3DNet) on our test inputs.

Needs TensorFlow (separate venv, .venv-tf) and the authors' repo cloned into ../external/BPNUC-OS3DNet.
Input npz: arrays [n, 7, H, W] in 0..1 (seven frames around the one to correct, like the authors' test code).
Output npz: the same keys, [n, H, W] = the model's estimate of the middle frame (index 3, as in testOursDiffNuf.py),
plus "<key>__ms" = fastest time for one frame.

Run: .venv-tf/Scripts/python run_wang.py in.npz out.npz
"""
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow.compat.v1 as tf

tf.disable_eager_execution()
MODEL = Path(__file__).resolve().parents[1] / "external/BPNUC-OS3DNet/model"


def main(src, dst):
    inp, res = np.load(src), {}
    with tf.Session() as sess:
        tf.train.import_meta_graph(str(MODEL / "go_model.ckpt.meta")).restore(sess, str(MODEL / "go_model.ckpt"))
        g = tf.get_default_graph()
        x, op, train = (g.get_tensor_by_name(n) for n in ("x_:0", "op:0", "is_training:0"))
        for k in inp.files:
            outs, dt = [], []
            for s in inp[k]:
                t0 = time.perf_counter()
                y = sess.run(op, {x: s[None, ..., None].astype(np.float32), train: False})
                dt.append(time.perf_counter() - t0)
                outs.append(np.asarray(y)[0, 3, :, :].reshape(s.shape[1:]))
            res[k], res[k + "__ms"] = np.stack(outs), 1e3 * min(dt)
            print(k, len(outs), f"{1e3 * min(dt):.0f} ms/frame", flush=True)
    np.savez(dst, **res)


if __name__ == "__main__":
    main(*sys.argv[1:3])
