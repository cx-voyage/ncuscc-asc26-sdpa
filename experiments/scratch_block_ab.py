"""A/B: full-size float64 score buffer vs row-blocked, identical math.

Both variants keep the score matrix in float64 until the row maximum has been
subtracted (that is a correctness requirement, see candidate.py).  The only
difference is whether the float64 block is the whole matrix or a row chunk that
stays in cache.
"""
import os
import time

os.environ["OMP_NUM_THREADS"] = os.environ.get("T", "4")
os.environ["OPENBLAS_NUM_THREADS"] = os.environ.get("T", "4")
import numpy as np


def clock(fn, repeat=9, warm=3):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter_ns()
        fn()
        ts.append(time.perf_counter_ns() - t0)
    return float(np.median(ts)) / 1e6


def finish_f64(scores64, v, out=None):
    mx = scores64.max(-1, keepdims=True)
    f = np.empty(scores64.shape, np.float32)
    np.subtract(scores64, mx, out=f, casting="unsafe")
    np.exp(f, out=f)
    den = f.sum(-1, keepdims=True, dtype=np.float32)
    r = np.matmul(f, v, out=out)
    np.divide(r, den, out=r, where=den != 0)
    return r


def full(q64, k64t, v):
    return finish_f64(np.matmul(q64, k64t), v)


def blocked(q64, k64t, v, block):
    B, H, Lq, _ = q64.shape
    Dv = v.shape[-1]
    out = np.empty((B, H, Lq, Dv), np.float32)
    for i0 in range(0, Lq, block):
        i1 = min(i0 + block, Lq)
        s = np.matmul(q64[:, :, i0:i1, :], k64t)
        finish_f64(s, v, out=out[:, :, i0:i1, :])
    return out


for L in (512, 1024, 2048):
    B, H, D = 1, 4, 64
    rng = np.random.default_rng(0)
    q = (rng.standard_normal((B, H, L, D)) * 2.5).astype(np.float32)
    k = (rng.standard_normal((B, H, L, D)) * 2.5).astype(np.float32)
    v = (rng.standard_normal((B, H, L, D)) * 2.5).astype(np.float32)
    q64 = q.astype(np.float64) * (1 / np.sqrt(D))
    k64t = np.ascontiguousarray(np.swapaxes(k.astype(np.float64), -1, -2))
    t_full = clock(lambda: full(q64, k64t, v))
    print(f"\n== L={L}   full {t_full:7.3f} ms")
    for blk in (64, 128, 256, 512):
        t = clock(lambda: blocked(q64, k64t, v, blk))
        print(f"   block={blk:<5} {t:7.3f} ms   ({t_full / t:.2f}x)")
