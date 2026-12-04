"""Scratch experiment: causal block size sweep (end-to-end candidate call)."""
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = os.environ.get("T", "4")
os.environ["OPENBLAS_NUM_THREADS"] = os.environ.get("T", "4")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import candidate  # noqa: E402
from sdpa_bench.cases import make_inputs, performance_cases  # noqa: E402
from sdpa_bench.reference import compare, sdpa_ref  # noqa: E402


def clock(fn, repeat=9, warm=3):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter_ns()
        fn()
        ts.append(time.perf_counter_ns() - t0)
    return float(np.median(ts)) / 1e6


by_name = {c.name: c for c in performance_cases()}
for name in ("p_256_causal", "p_512_causal", "p_1024_causal"):
    case = by_name[name]
    d = make_inputs(case)
    ref = sdpa_ref(**d)
    print(f"\n{name}  Lq={case.Lq} Lk={case.Lk}")
    for blk in (16, 32, 64, 128, 256, 512, 1024):
        candidate.CAUSAL_BLOCK = blk
        out = candidate.sdpa(d["q"], d["k"], d["v"], is_causal=True)
        ok = compare(out, ref)["ok"]
        t = clock(lambda: candidate.sdpa(d["q"], d["k"], d["v"], is_causal=True))
        print(f"  block={blk:<5} {t:7.3f} ms   {'ok' if ok else 'WRONG'}")
candidate.CAUSAL_BLOCK = 128
