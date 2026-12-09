"""Correctness runner: candidate vs an independent float64 reference."""

from __future__ import annotations

import importlib
import json
import time
import warnings

import numpy as np

from .cases import correctness_cases, make_inputs, subset
from .reference import compare, sdpa_ref


def load_implementation(spec: str):
    """Resolve ``module:attribute`` to a callable."""
    if ":" not in spec:
        raise ValueError(
            f"implementation must look like 'module:attribute', got {spec!r}"
        )
    module_name, attr = spec.split(":", 1)
    module = importlib.import_module(module_name)
    fn = getattr(module, attr)
    if not callable(fn):
        raise TypeError(f"{spec!r} is not callable")
    return fn


def _fingerprint(arrays):
    """Cheap value snapshot used to prove the operator does not mutate inputs."""
    return [np.array(a, copy=True) for a in arrays]


def _tracked_arrays(inputs):
    """Every array-like argument that the operator must leave unchanged."""
    arrays = [inputs["q"], inputs["k"], inputs["v"]]
    if inputs["attn_mask"] is not None:
        arrays.append(inputs["attn_mask"])
    return arrays


def run(implementation_specs, case_names=None, verbose=True):
    cases = (
        correctness_cases() if not case_names else subset(case_names)
    )
    impls = {spec: load_implementation(spec) for spec in implementation_specs}

    results = []
    all_ok = True
    for case in cases:
        # The reference is computed from one pristine input set.  Each
        # implementation then gets its own freshly generated, bit-identical
        # copy, so one implementation cannot contaminate the next one.
        base_inputs = make_inputs(case)
        reference = sdpa_ref(**base_inputs)

        per_impl = {}
        inputs_modified_by = []
        for spec, fn in impls.items():
            inputs = make_inputs(case)
            before = _fingerprint(_tracked_arrays(inputs))
            # a warning is information, not a failure, but it must be visible
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                started = time.perf_counter()
                try:
                    actual = fn(
                        inputs["q"],
                        inputs["k"],
                        inputs["v"],
                        attn_mask=inputs["attn_mask"],
                        is_causal=inputs["is_causal"],
                        scale=inputs["scale"],
                    )
                    error = None
                except Exception as exc:  # noqa: BLE001 - report, do not crash
                    actual = None
                    error = f"{type(exc).__name__}: {exc}"
                elapsed = time.perf_counter() - started
            stats = (
                {"ok": False, "reason": error}
                if error
                else compare(actual, reference)
            )
            if actual is not None:
                stats["dtype"] = str(np.asarray(actual).dtype)
                stats["shape_ok"] = tuple(np.shape(actual)) == tuple(reference.shape)
            stats["warnings"] = len(caught)
            stats["warning_messages"] = sorted({str(w.message)[:120] for w in caught})[:3]
            stats["elapsed_s"] = round(elapsed, 6)

            mutated = [
                not np.array_equal(b, a)
                for b, a in zip(before, _tracked_arrays(inputs))
            ]
            stats["inputs_modified"] = any(mutated)
            if stats["inputs_modified"]:
                stats["ok"] = False
                stats["reason"] = "operator modified its inputs"
                inputs_modified_by.append(spec)

            per_impl[spec] = stats
            all_ok = all_ok and stats["ok"]

        results.append(
            {
                "case": case.name,
                "shape": {
                    "B": case.B, "H": case.H, "Lq": case.Lq,
                    "Lk": case.Lk, "D": case.D, "Dv": case.Dv,
                },
                "mask": case.mask,
                "causal": case.causal,
                "scale": case.scale,
                "generator": case.generator,
                "layout": case.layout,
                "note": case.note,
                "inputs_modified": bool(inputs_modified_by),
                "inputs_modified_by": inputs_modified_by,
                "implementations": per_impl,
            }
        )

        if verbose:
            marks = " ".join(
                f"{'PASS' if s['ok'] else 'FAIL'} {spec}" for spec, s in per_impl.items()
            )
            margin = max(
                (s.get("max_tolerance_ratio", float("nan")) for s in per_impl.values()),
                default=float("nan"),
            )
            print(
                f"{case.name:<26} {marks}  worst/limit={margin:.4f}"
                if margin == margin
                else f"{case.name:<26} {marks}"
            )

    return {
        "schema": "ncuscc-sdpa-check/1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "implementations": implementation_specs,
        "tolerance": "|O-Oref| <= 1e-4 + 1e-3*|Oref|",
        "cases": results,
        "ok": all_ok,
    }


def main(args):
    report = run(args.implementation, args.cases, verbose=not args.quiet)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"\nwrote {args.output}")
    failed = [
        (c["case"], spec, s.get("reason", "tolerance"))
        for c in report["cases"]
        for spec, s in c["implementations"].items()
        if not s["ok"]
    ]
    if failed:
        print("\nFAILURES")
        for name, spec, reason in failed:
            print(f"  {name} [{spec}] {reason}")
        return 1
    print(f"\nall {len(report['cases'])} cases passed")
    return 0
