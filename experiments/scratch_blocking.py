"""Scratch experiment: does row blocking help the softmax + P@V stage?

Each variant starts from an identical pristine copy, and that copy is inside
the timed region for every variant, so the comparison is apples to apples.
"""
import os
import time

os.environ["OMP_NUM_THREADS"] = os.environ.get("T", "4")
os.environ["OPENBLAS_NUM_THREADS"] = os.environ.get("T", "4")
import numpy as np


def clock(fn, repeat=9, warm=2):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter_ns()
        fn()
        ts.append(time.perf_counter_ns() - t0)
    return float(np.median(ts)) / 1e6


def softmax_pv(scores, v, block=0):
    if block <= 0:
        mx = scores.max(-1, keepdims=True)
        np.copyto(mx, 0.0, where=~np.isfinite(mx))
        np.subtract(scores, mx, out=scores)
        np.exp(scores, out=scores)
        den = scores.sum(-1, keepdims=True)
        res = np.matmul(scores, v)
        np.divide(res, den, out=res, where=den != 0)
        return res
    Lq = scores.shape[-2]
    res = np.empty(scores.shape[:-1] + (v.shape[-1],), np.float32)
    for i0 in range(0, Lq, block):
        i1 = min(i0 + block, Lq)
        s = scores[:, :, i0:i1, :]
        mx = s.max(-1, keepdims=True)
        np.copyto(mx, 0.0, where=~np.isfinite(mx))
        np.subtract(s, mx, out=s)
        np.exp(s, out=s)
        den = s.sum(-1, keepdims=True)
        r = np.matmul(s, v, out=res[:, :, i0:i1, :])
        np.divide(r, den, out=r, where=den != 0)
    return res


for L in (256, 512, 1024):
    B, H, D = 1, 4, 64
    rng = np.random.default_rng(0)
    q = rng.standard_normal((B, H, L, D), dtype=np.float32)
    k = rng.standard_normal((B, H, L, D), dtype=np.float32)
    v = rng.standard_normal((B, H, L, D), dtype=np.float32)
    pristine = (q @ np.swapaxes(k, -1, -2)) * np.float32(0.125)
    work = pristine.copy()

    print(f"\n== L={L} threads={os.environ['OPENBLAS_NUM_THREADS']}")
    ref = None
    for blk in (0, 64, 128, 256, 512):
        def run(blk=blk):
            np.copyto(work, pristine)
            return softmax_pv(work, v, blk)

        out = run()
        if ref is None:
            ref = out
        else:
            assert np.array_equal(out, ref), f"block={blk} changes the result"
        print(f"  copy+softmax+PV block={blk:<4}: {clock(run):7.3f} ms")

    # pure GEMM reference for scale
    print(f"  QK one pass            : {clock(lambda: q @ np.swapaxes(k, -1, -2)):7.3f} ms")
    print(f"  PV one pass            : {clock(lambda: work @ v):7.3f} ms")
