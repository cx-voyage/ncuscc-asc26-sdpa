"""Scratch: cost of a float64 QK product, and whether blocking the cast helps."""
import os
import time

os.environ["OMP_NUM_THREADS"] = os.environ.get("T", "4")
os.environ["OPENBLAS_NUM_THREADS"] = os.environ.get("T", "4")
import numpy as np


def clock(fn, repeat=7, warm=2):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter_ns()
        fn()
        ts.append(time.perf_counter_ns() - t0)
    return float(np.median(ts)) / 1e6


def blocked_qk(q64, kt64, block):
    B, H, Lq, D = q64.shape
    Lk = kt64.shape[-1]
    out = np.empty((B, H, Lq, Lk), np.float32)
    for i0 in range(0, Lq, block):
        i1 = min(i0 + block, Lq)
        out[:, :, i0:i1, :] = np.matmul(q64[:, :, i0:i1, :], kt64)
    return out


for L in (512, 1024):
    B, H, D = 1, 4, 64
    rng = np.random.default_rng(0)
    q = rng.standard_normal((B, H, L, D), dtype=np.float32) * np.float32(3)
    k = rng.standard_normal((B, H, L, D), dtype=np.float32) * np.float32(3)
    q64 = q.astype(np.float64)
    kt64 = np.swapaxes(k.astype(np.float64), -1, -2)
    kt32 = np.swapaxes(k, -1, -2)
    print(f"\n== L={L}")

    t32 = clock(lambda: np.matmul(q, kt32))
    t64 = clock(lambda: np.matmul(q64, kt64))
    t64cast = clock(lambda: np.matmul(q64, kt64).astype(np.float32))
    print(f"  sgemm                        {t32:7.3f} ms")
    print(f"  dgemm                        {t64:7.3f} ms   ({t64 / t32:.2f}x sgemm)")
    print(f"  dgemm + astype float32       {t64cast:7.3f} ms")
    for blk in (64, 128, 256, 512):
        print(f"  blocked dgemm->f32 block={blk:<4} {clock(lambda: blocked_qk(q64, kt64, blk)):7.3f} ms")
