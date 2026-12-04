"""Diagnose which stage of the float32 path loses the tolerance.

Reproduces failing random trials and compares alternative precision splits.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from candidate import sdpa as candidate_sdpa
from baseline import sdpa as baseline_sdpa
from sdpa_bench.reference import compare, sdpa_ref


def softmax_pv_f32(scores, v):
    mx = scores.max(-1, keepdims=True)
    np.copyto(mx, 0.0, where=~np.isfinite(mx))
    np.subtract(scores, mx, out=scores)
    np.exp(scores, out=scores)
    den = scores.sum(-1, keepdims=True)
    res = np.matmul(scores, v)
    np.divide(res, den, out=res, where=den != 0)
    return res


def variant_scores64(q, k, v, scale=None):
    """float64 QK^T, then float32 softmax and float32 P@V."""
    D = q.shape[-1]
    alpha = 1.0 / np.sqrt(D) if scale is None else float(scale)
    s64 = np.matmul(q.astype(np.float64), np.swapaxes(k.astype(np.float64), -1, -2)) * alpha
    return softmax_pv_f32(s64.astype(np.float32), v)


def variant_softmax64(q, k, v, scale=None):
    """float32 QK^T, then float64 softmax and float64 P@V."""
    D = q.shape[-1]
    alpha = 1.0 / np.sqrt(D) if scale is None else float(scale)
    s = np.matmul(q * np.float32(alpha), np.swapaxes(k, -1, -2)).astype(np.float64)
    mx = s.max(-1, keepdims=True)
    np.subtract(s, mx, out=s)
    np.exp(s, out=s)
    den = s.sum(-1, keepdims=True)
    p = np.divide(s, den, where=den != 0)
    return (p @ v.astype(np.float64)).astype(np.float32)


def main():
    rng = np.random.default_rng(7)
    found = 0
    for trial in range(4000):
        D = int(rng.choice([32, 64, 128]))
        B = int(rng.integers(1, 3))
        H = int(rng.integers(1, 5))
        Lq = int(rng.integers(1, 129))
        Lk = Lq if rng.random() < 0.6 else int(rng.integers(1, 129))
        q = rng.uniform(-10, 10, (B, H, Lq, D)).astype(np.float32)
        k = rng.uniform(-10, 10, (B, H, Lk, D)).astype(np.float32)
        v = rng.uniform(-10, 10, (B, H, Lk, D)).astype(np.float32)
        ref = sdpa_ref(q=q, k=k, v=v, attn_mask=None, is_causal=False, scale=None)
        fast = compare(candidate_sdpa(q, k, v), ref)
        if fast["ok"]:
            continue
        found += 1
        print(f"\ntrial {trial} B={B} H={H} Lq={Lq} Lk={Lk} D={D}")
        print(f"  candidate           ratio {fast['max_tolerance_ratio']:.3f}  "
              f"abs {fast['max_abs_error']:.3e}")
        print(f"  float64 QK only     ratio {compare(variant_scores64(q, k, v), ref)['max_tolerance_ratio']:.3f}")
        print(f"  float64 tail only   ratio {compare(variant_softmax64(q, k, v), ref)['max_tolerance_ratio']:.3f}")
        print(f"  baseline            ratio {compare(baseline_sdpa(q, k, v), ref)['max_tolerance_ratio']:.3f}")
        if found >= 5:
            break
    print(f"\n{found} failures in 4000 uniform trials")


if __name__ == "__main__":
    main()
