"""Scratch: fully blocked pipeline (QK^T in float64 + softmax + P@V per block).

Keeps each float64 score block small enough to stay in cache, so the float64
buffer and the float32 conversion never round-trip through DRAM.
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


def run(q64, k64t, v, block):
    B, H, Lq, _ = q64.shape
    Lk = k64t.shape[-1]
    Dv = v.shape[-1]
    out = np.empty((B, H, Lq, Dv), np.float32)
    for i0 in range(0, Lq, block):
        i1 = min(i0 + block, Lq)
        s = np.matmul(q64[:, :, i0:i1, :], k64t)
        mx = s.max(-1, keepdims=True)
        f = np.empty(s.shape, np.float32)
        np.subtract(s, mx, out=f, casting="unsafe")
        np.exp(f, out=f)
        den = f.sum(-1, keepdims=True, dtype=np.float32)
        r = np.matmul(f, v, out=out[:, :, i0:i1, :])
        np.divide(r, den, out=r, where=den != 0)
    return out


for L in (512, 1024):
    B, H, D = 1, 4, 64
    rng = np.random.default_rng(0)
    q = (rng.standard_normal((B, H, L, D)) * 2.5).astype(np.float32)
    k = (rng.standard_normal((B, H, L, D)) * 2.5).astype(np.float32)
    v = (rng.standard_normal((B, H, L, D)) * 2.5).astype(np.float32)
    q64 = q.astype(np.float64) * (1 / np.sqrt(D))
    k64t = np.ascontiguousarray(np.swapaxes(k.astype(np.float64), -1, -2))
    k64view = np.swapaxes(k.astype(np.float64), -1, -2)
    print(f"\n== L={L}")
    print(f"  dgemm view   {clock(lambda: np.matmul(q64, k64view)):7.3f} ms")
    print(f"  dgemm contig {clock(lambda: np.matmul(q64, k64t)):7.3f} ms")
    for blk in (256, 512, 1024, 2048):
        print(f"  blocked pipeline block={blk:<5} {clock(lambda: run(q64, k64t, v, blk)):7.3f} ms")
