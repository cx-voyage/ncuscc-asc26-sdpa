"""Controlled ablation: one change at a time, same protocol as the benchmark.

Variants
--------
baseline            the designated float64 NumPy implementation
v1_float32          float32 working dtype only (control flow unchanged)
v2_inplace          + fused scale, in-place masking/softmax, post-normalisation
v3_candidate        + causal triangular blocking            (= candidate.py)
v4_no_validation    candidate without the input-domain checks (cost probe)

Usage:  python experiments/run_ablation.py --threads 4 --output results/ablation.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

VARIANT_MODULES = [
    ("baseline", "baseline:sdpa"),
    ("v1_float32", "variants.v1_float32:sdpa"),
    ("v2_inplace", "variants.v2_inplace:sdpa"),
    ("v3_float64_qk", "variants.v3_float64_qk:sdpa"),
    ("candidate", "candidate:sdpa"),
    ("v4_no_validation", "variants.v4_no_validation:sdpa"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--cases", nargs="*")
    parser.add_argument("--output", default="results/ablation.json")
    args = parser.parse_args()

    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = str(args.threads)

    import numpy as np

    from sdpa_bench.cases import make_inputs, performance_cases, subset, with_seed
    from sdpa_bench.check import load_implementation
    from sdpa_bench.reference import compare, sdpa_ref

    cases = performance_cases() if not args.cases else subset(args.cases)
    impls = [(role, load_implementation(spec)) for role, spec in VARIANT_MODULES]

    rows = []
    report = {"threads": args.threads, "repeats": args.repeats, "cases": {}}

    for case in cases:
        gate_inputs = make_inputs(case)
        reference = sdpa_ref(**gate_inputs)
        gate = {}
        for role, fn in impls:
            out = fn(
                gate_inputs["q"], gate_inputs["k"], gate_inputs["v"],
                attn_mask=gate_inputs["attn_mask"],
                is_causal=gate_inputs["is_causal"], scale=gate_inputs["scale"],
            )
            gate[role] = compare(out, reference)
        if not all(g["ok"] for g in gate.values()):
            print(f"{case.name}: skipping, gate failure {gate}")
            continue

        for w in range(args.warmups):
            batch = make_inputs(with_seed(case, case.seed + 10_000 + w))
            for role, fn in impls:
                fn(batch["q"], batch["k"], batch["v"], attn_mask=batch["attn_mask"],
                   is_causal=batch["is_causal"], scale=batch["scale"])

        samples = {role: [] for role, _ in impls}
        for r in range(args.repeats):
            batch = make_inputs(with_seed(case, case.seed + 20_000 + r))
            batch_ref = sdpa_ref(**batch)
            shift = r % len(impls)          # rotate who goes first
            order = impls[shift:] + impls[:shift]
            for role, fn in order:
                t0 = time.perf_counter_ns()
                out = fn(batch["q"], batch["k"], batch["v"],
                         attn_mask=batch["attn_mask"],
                         is_causal=batch["is_causal"], scale=batch["scale"])
                samples[role].append(time.perf_counter_ns() - t0)
                assert compare(out, batch_ref)["ok"], f"{role} wrong on {case.name}"

        medians = {role: float(np.median(v)) / 1e6 for role, v in samples.items()}
        base = medians["baseline"]
        report["cases"][case.name] = {
            "medians_ms": medians,
            "speedup": {r: round(base / m, 4) for r, m in medians.items()},
            "raw_ns": samples,
        }
        line = f"{case.name:<20}"
        for role, _ in impls:
            line += f" {role}={medians[role]:8.3f}"
        line += f"   speedup={base / medians['candidate']:5.2f}x"
        print(line)
        for role in (r for r, _ in impls):
            rows.append([case.name, role, f"{medians[role]:.4f}",
                         f"{base / medians[role]:.3f}"])

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    csv_path = os.path.splitext(args.output)[0] + ".csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["case", "variant", "median_ms", "speedup_vs_baseline"])
        writer.writerows(rows)
    print(f"\nwrote {args.output} and {csv_path}")


if __name__ == "__main__":
    main()
