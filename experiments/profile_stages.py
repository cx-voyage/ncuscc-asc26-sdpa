"""Stage-level profile of one candidate call (analysis only, not a benchmark).

Run:  python experiments/profile_stages.py
"""
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sdpa_bench.cases import make_inputs, performance_cases  # noqa: E402


def clock(fn, *a, repeat=5, **kw):
    for _ in range(2):
        fn(*a, **kw)
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter_ns()
        fn(*a, **kw)
        ts.append(time.perf_counter_ns() - t0)
    return min(ts) / 1e6


def profile(case):
    d = make_inputs(case)
    q, k, v = d["q"], d["k"], d["v"]
    alpha = np.float32(1.0 / np.sqrt(q.shape[-1]))
    B, H, Lq, D = q.shape
    Lk = k.shape[-2]

    qs = q * alpha
    kt = np.swapaxes(k, -1, -2)

    t_scale = clock(lambda: q * alpha)
    t_qk = clock(lambda: np.matmul(qs, kt))
    scores = np.matmul(qs, kt)
    t_exp = clock(lambda: np.exp(scores))
    t_max = clock(lambda: scores.max(axis=-1, keepdims=True))
    t_sum = clock(lambda: scores.sum(axis=-1, keepdims=True))
    t_pv = clock(lambda: np.matmul(scores, v))
    t_valid = clock(lambda: [np.isfinite(x).all() for x in (q, k, v)])
    t_tri = clock(lambda: np.arange(Lk)[None, :] > np.arange(Lq)[:, None])

    print(f"\n{case.name}  B={B} H={H} Lq={Lq} Lk={Lk} D={D}")
    print(f"  validate(q,k,v)   {t_valid:8.3f} ms")
    print(f"  scale q           {t_scale:8.3f} ms")
    print(f"  QK^T  (sgemm)     {t_qk:8.3f} ms   {2*B*H*Lq*Lk*D/t_qk/1e9:.1f} GFLOP/s")
    print(f"  row max           {t_max:8.3f} ms")
    print(f"  exp               {t_exp:8.3f} ms   {scores.size/t_exp/1e6:.1f} Melem/ms")
    print(f"  row sum           {t_sum:8.3f} ms")
    print(f"  P@V   (sgemm)     {t_pv:8.3f} ms   {2*B*H*Lq*Lk*D/t_pv/1e9:.1f} GFLOP/s")
    print(f"  mask build (tri)  {t_tri:8.3f} ms")


if __name__ == "__main__":
    names = sys.argv[1:] or ["p_1024", "p_512", "p_256", "p_64"]
    by_name = {c.name: c for c in performance_cases()}
    for n in names:
        profile(by_name[n])
