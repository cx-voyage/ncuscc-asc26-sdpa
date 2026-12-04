"""Same-device paired benchmark: baseline vs candidate in one process.

Rules enforced here (from the problem statement):

* one paired run, both implementations in the same process and machine;
* correctness checked before any timing claim, and after every measured call;
* >= 2 warm-up calls and >= 5 measured calls per implementation per case;
* execution order alternated between repetitions;
* fresh inputs for every measured pair, identical inputs inside the pair;
* input generation outside the timer, everything inside the call inside it;
* reported value is the median; raw samples are kept.
"""

from __future__ import annotations

import gc
import json
import time
import warnings

import numpy as np

from .cases import make_inputs, performance_cases, subset, with_seed
from .check import load_implementation
from .reference import compare, sdpa_ref


def _median(values):
    return float(np.median(np.asarray(values, dtype=np.float64)))


def _call(fn, inputs):
    """Time one complete operator call with a monotonic clock."""
    q, k, v = inputs["q"], inputs["k"], inputs["v"]
    attn_mask = inputs["attn_mask"]
    is_causal = inputs["is_causal"]
    scale = inputs["scale"]
    started = time.perf_counter_ns()
    out = fn(q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=scale)
    elapsed = time.perf_counter_ns() - started
    return out, elapsed


def run(baseline_spec, candidate_spec, case_names=None, warmups=2, repeats=5,
        verify_every_call=True, verbose=True):
    cases = performance_cases() if not case_names else subset(case_names)
    baseline = load_implementation(baseline_spec)
    candidate = load_implementation(candidate_spec)
    impls = [("baseline", baseline_spec, baseline), ("candidate", candidate_spec, candidate)]

    records = []
    gc_was_enabled = gc.isenabled()
    gc.disable()  # applied to both implementations equally, documented
    try:
        for case in cases:
            gate_inputs = make_inputs(case)
            reference = sdpa_ref(**gate_inputs)
            gate = {}
            gate_ok = True
            for role, spec, fn in impls:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    try:
                        out = fn(
                            gate_inputs["q"], gate_inputs["k"], gate_inputs["v"],
                            attn_mask=gate_inputs["attn_mask"],
                            is_causal=gate_inputs["is_causal"],
                            scale=gate_inputs["scale"],
                        )
                        stats = compare(out, reference)
                    except Exception as exc:  # noqa: BLE001
                        stats = {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}
                stats["warnings"] = len(caught)
                gate[role] = stats
                gate_ok = gate_ok and bool(stats["ok"])

            if not gate_ok:
                records.append(
                    {
                        "case": case.name,
                        "valid": False,
                        "reason": "correctness gate failed; no speedup is claimed",
                        "gate": gate,
                    }
                )
                if verbose:
                    print(f"{case.name:<20} INVALID (correctness gate failed)")
                continue

            # ---- warm-up (untimed, but executed in alternating order) --------
            for w in range(warmups):
                seed = case.seed + 10_000 + w
                batch = make_inputs(with_seed(case, seed))
                order = impls if w % 2 == 0 else list(reversed(impls))
                for role, spec, fn in order:
                    _call(fn, batch)

            # ---- measured -----------------------------------------------------
            samples = {"baseline": [], "candidate": []}
            call_stats = {"baseline": [], "candidate": []}
            for r in range(repeats):
                seed = case.seed + 20_000 + r
                batch = make_inputs(with_seed(case, seed))
                # the reference belongs to *this* pair of inputs; it is
                # computed outside the timing window, like input generation
                batch_reference = sdpa_ref(**batch)
                order = impls if r % 2 == 0 else list(reversed(impls))
                for role, spec, fn in order:
                    out, elapsed = _call(fn, batch)
                    samples[role].append(int(elapsed))
                    if verify_every_call:
                        stats = compare(out, batch_reference)
                        call_stats[role].append(stats["max_tolerance_ratio"])
                        if not stats["ok"]:
                            gate[role] = stats
                            gate_ok = False

            base_median = _median(samples["baseline"])
            cand_median = _median(samples["candidate"])
            speedup = base_median / cand_median if cand_median > 0 else float("nan")

            record = {
                "case": case.name,
                "valid": gate_ok,
                "shape": {
                    "B": case.B, "H": case.H, "Lq": case.Lq,
                    "Lk": case.Lk, "D": case.D, "Dv": case.Dv,
                },
                "mask": case.mask,
                "causal": case.causal,
                "scale": case.scale,
                "seed": case.seed,
                "note": case.note,
                "gate": gate,
                "warmups": warmups,
                "repeats": repeats,
                "raw_ns": samples,
                "median_ns": {"baseline": base_median, "candidate": cand_median},
                "min_ns": {
                    "baseline": int(min(samples["baseline"])),
                    "candidate": int(min(samples["candidate"])),
                },
                "medians_ms": {
                    "baseline": round(base_median / 1e6, 4),
                    "candidate": round(cand_median / 1e6, 4),
                },
                "speedup": round(speedup, 4),
                "worst_tolerance_ratio_per_call": {
                    role: (max(v) if v else None) for role, v in call_stats.items()
                },
            }
            records.append(record)

            if verbose:
                print(
                    f"{case.name:<20} baseline {base_median/1e6:9.3f} ms   "
                    f"candidate {cand_median/1e6:9.3f} ms   "
                    f"speedup {speedup:5.2f}x   "
                    f"err/limit {max(v) if (v := call_stats['candidate']) else float('nan'):.4f}"
                )
    finally:
        if gc_was_enabled:
            gc.enable()

    valid = [r for r in records if r.get("valid")]
    speedups = [r["speedup"] for r in valid]
    summary = {
        "cases_total": len(records),
        "cases_valid": len(valid),
        "geomean_speedup": (
            float(np.exp(np.mean(np.log(speedups)))) if speedups else None
        ),
        "median_speedup": _median(speedups) if speedups else None,
        "min_speedup": float(min(speedups)) if speedups else None,
        "max_speedup": float(max(speedups)) if speedups else None,
    }
    if verbose and speedups:
        print(
            f"\nvalid cases: {len(valid)}/{len(records)}   "
            f"geomean speedup {summary['geomean_speedup']:.3f}x   "
            f"range {summary['min_speedup']:.2f}x .. {summary['max_speedup']:.2f}x"
        )

    return {
        "schema": "ncuscc-sdpa-benchmark/1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "implementations": {
            "baseline": baseline_spec,
            "candidate": candidate_spec,
        },
        "protocol": {
            "clock": "time.perf_counter_ns",
            "warmups_per_impl": warmups,
            "repeats_per_impl": repeats,
            "order": "alternated per repetition",
            "inputs": "fresh per measured pair, identical inside the pair",
            "gc": "disabled across the measured region for both implementations",
            "timed_region": "one complete operator call including allocations",
        },
        "cases": records,
        "summary": summary,
    }


def main(args, device_meta):
    report = run(
        args.baseline,
        args.implementation[0],
        args.cases,
        warmups=args.warmups,
        repeats=args.repeats,
        verbose=not args.quiet,
    )
    report["device"] = device_meta
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"\nwrote {args.output}")
    return 0 if report["summary"]["cases_valid"] else 1
