"""Numerical safety margin over many generated inputs.

For every trial the elementwise error is expressed in units of the allowed
tolerance, i.e. as ``|O-Oref| / (1e-4 + 1e-3|Oref|)``.  A value below 1 is a
pass; the point of the sweep is to see how close the worst case gets.

Families are chosen to attack the specific ways float32 can lose accuracy:

* ``uniform``      values uniform in [-10, 10], the whole declared box
* ``saturating``   every element exactly +-10 (largest possible |QK| terms)
* ``ties``         duplicated key rows, so several logits are exactly equal
* ``near_ties``    keys that differ by ~1e-4, where rounding decides the tie
* ``big_mask``     additive offsets near +-1e4 with 1e-3-sized structure
* ``big_scale``    custom scale at the +-10 limit
* ``one_hot``      a strongly peaked softmax, so the output is a single V row

Usage:  python experiments/numerical_margin.py [--trials N]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from baseline import sdpa as baseline_sdpa
from candidate import sdpa as candidate_sdpa
from variants.v1_float32 import sdpa as v1_sdpa
from variants.v2_inplace import sdpa as v2_sdpa
from sdpa_bench.reference import compare, sdpa_ref

#: implementations compared on every trial.  ``baseline`` and ``candidate`` are
#: the two that matter for the grade; the two variants are the controls that
#: show *why* the candidate keeps float64 for the score matrix.
IMPLEMENTATIONS = (
    ("candidate", candidate_sdpa),
    ("baseline", baseline_sdpa),
    ("v1_float32", v1_sdpa),
    ("v2_inplace", v2_sdpa),
)


def make_trial(rng, family):
    """Return a kwargs dict for one trial of the given family."""
    D = int(rng.choice([32, 64, 128]))
    Dv = D if rng.random() < 0.6 else int(rng.choice([32, 64]))
    B = int(rng.integers(1, 3))
    H = int(rng.integers(1, 5))
    Lq = int(rng.integers(1, 129))
    Lk = Lq if rng.random() < 0.6 else int(rng.integers(1, 129))

    def vals(shape, lo=-10.0, hi=10.0):
        return rng.uniform(lo, hi, size=shape).astype(np.float32)

    kwargs = {"attn_mask": None, "is_causal": False, "scale": None}

    if family == "uniform":
        q, k, v = vals((B, H, Lq, D)), vals((B, H, Lk, D)), vals((B, H, Lk, Dv))
    elif family == "saturating":
        sign = lambda shape: (rng.integers(0, 2, size=shape) * 20 - 10).astype(np.float32)
        q, k, v = sign((B, H, Lq, D)), sign((B, H, Lk, D)), sign((B, H, Lk, Dv))
    elif family == "ties":
        base = vals((B, H, -(-Lk // 4), D))
        k = np.repeat(base, 4, axis=2)[:, :, :Lk, :].copy()
        q = vals((B, H, Lq, D))
        v = vals((B, H, Lk, Dv))
    elif family == "near_ties":
        base = vals((B, H, -(-Lk // 2), D))
        k = np.repeat(base, 2, axis=2)[:, :, :Lk, :].copy()
        odd = k[:, :, 1::2, :]
        noise = rng.uniform(-2e-4, 2e-4, size=odd.shape).astype(np.float32)
        k[:, :, 1::2, :] = np.clip(odd + noise, -10, 10)
        q = vals((B, H, Lq, D))
        v = vals((B, H, Lk, Dv))
    elif family == "big_mask":
        q, k, v = vals((B, H, Lq, D)), vals((B, H, Lk, D)), vals((B, H, Lk, Dv))
        offset = -1e4 * rng.random()
        mask = offset + rng.integers(0, 8, size=(B, H, Lq, Lk)) * 1e-3
        kwargs["attn_mask"] = mask.astype(np.float64)
    elif family == "big_scale":
        q, k, v = vals((B, H, Lq, D)), vals((B, H, Lk, D)), vals((B, H, Lk, Dv))
        kwargs["scale"] = float(rng.choice([-10.0, 10.0, 5.0, -2.5]))
    elif family == "one_hot":
        q = np.full((B, H, Lq, D), 10.0, np.float32)
        k = np.full((B, H, Lk, D), 10.0, np.float32)
        k += rng.uniform(-0.01, 0.01, size=k.shape).astype(np.float32)
        v = vals((B, H, Lk, Dv))
        kwargs["scale"] = 2.0
    else:
        raise ValueError(family)

    if rng.random() < 0.4:
        kwargs["is_causal"] = True
    return {"q": q, "k": k, "v": v, **kwargs}


FAMILIES = ("uniform", "saturating", "ties", "near_ties", "big_mask", "big_scale", "one_hot")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--output", default="results/numerical_margin.json")
    args = parser.parse_args()

    rng = np.random.default_rng(20261204)
    summary = {}
    worst = {name: (0.0, None) for name, _ in IMPLEMENTATIONS}
    failures = {name: [] for name, _ in IMPLEMENTATIONS}

    for family in FAMILIES:
        ratios = {name: [] for name, _ in IMPLEMENTATIONS}
        for _ in range(args.trials):
            trial = make_trial(rng, family)
            reference = sdpa_ref(**trial)
            for name, fn in IMPLEMENTATIONS:
                stats = compare(fn(**trial), reference)
                ratio = stats["max_tolerance_ratio"]
                if not stats["ok"]:
                    failures[name].append((family, ratio))
                ratios[name].append(ratio)
                if ratio > worst[name][0]:
                    worst[name] = (ratio, family)
        summary[family] = {
            name: {
                "max": float(np.max(v)),
                "p999": float(np.quantile(v, 0.999)),
                "median": float(np.median(v)),
                "failed": sum(1 for r in v if r > 1.0),
            }
            for name, v in ratios.items()
        }
        cells = "  ".join(
            f"{name} max={summary[family][name]['max']:.4f}"
            f"({summary[family][name]['failed']} fail)"
            for name, _ in IMPLEMENTATIONS
        )
        print(f"{family:<11} {cells}")

    total = args.trials * len(FAMILIES)
    print(f"\n{total} trials per implementation")
    for name, _ in IMPLEMENTATIONS:
        print(
            f"  {name:<12} worst {worst[name][0]:8.4f}  "
            f"failures {len(failures[name]):4d}/{total}  "
            f"({100.0 * len(failures[name]) / total:.2f}%)"
        )

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "trials_per_family": args.trials,
                "families": list(FAMILIES),
                "implementations": [name for name, _ in IMPLEMENTATIONS],
                "summary": summary,
                "worst": {k: {"ratio": v[0], "family": v[1]} for k, v in worst.items()},
                "failures": {k: len(v) for k, v in failures.items()},
                "failure_examples": {
                    k: [{"family": f, "ratio": r} for f, r in v[:5]] for k, v in failures.items()
                },
            },
            fh,
            indent=2,
        )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
