"""Build the Markdown tables used in the report from the raw JSON results.

Every number in the report is traceable to a file in ``results/``; this script
is the single place where the JSON is turned into a table, so the two cannot
drift apart.

Usage:  python experiments/make_tables.py
"""

from __future__ import annotations

import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")


def load(name):
    path = os.path.join(RESULTS, name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def case_table(report, label):
    lines = [
        f"Table: {label} (median of 5 paired repetitions, threads = "
        f"{report['device']['threading']['requested_threads']})",
        "",
        "| case | Lq x Lk | D | mask | baseline ms | candidate ms | speedup | err/limit |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in report["cases"]:
        if not c.get("valid"):
            continue
        s = c["shape"]
        lines.append(
            f"| {c['case']} | {s['Lq']} x {s['Lk']} | {s['D']} | "
            f"{'causal' if c['causal'] else c['mask']} | "
            f"{c['medians_ms']['baseline']:.3f} | {c['medians_ms']['candidate']:.3f} | "
            f"{c['speedup']:.2f}x | {c['worst_tolerance_ratio_per_call']['candidate']:.4f} |"
        )
    s = report["summary"]
    lines.append(
        f"| **geomean** | | | | | | **{s['geomean_speedup']:.2f}x** | |"
    )
    return "\n".join(lines)


def ablation_table():
    variants = [
        ("ablation_v1_float32.json", "v1", "v1 float32 only (control, fails numerics)"),
        ("ablation_v2_inplace.json", "v2", "v2 + in-place/fused (control, fails numerics)"),
        ("ablation_v3_float64_qk.json", "v3", "v3 + float64 score matrix, no causal block"),
        ("ablation_candidate.json", "cand", "candidate = v3 + causal blocking"),
        ("ablation_v4_no_validation.json", "cand-noval", "candidate without input validation"),
    ]
    data, geo = {}, {}
    for fname, tag, label in variants:
        r = load(fname)
        if r:
            data[tag] = {c["case"]: c for c in r["cases"] if c.get("valid")}
            geo[tag] = r["summary"]["geomean_speedup"]
    if not data:
        return ""
    tags = list(data)
    cases = list(next(iter(data.values())).keys())
    lines = [
        "Table: controlled ablation, candidate time in ms, each variant measured in its own paired run",
        "",
        "| case | " + " | ".join(tags) + " |",
        "|---" * (len(tags) + 1) + "|",
    ]
    for case in cases:
        cells = []
        for tag in tags:
            c = data[tag].get(case)
            cells.append(f"{c['medians_ms']['candidate']:.3f}" if c else "-")
        lines.append(f"| {case} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("| variant | geomean vs baseline |")
    lines.append("|---|---|")
    for fname, tag, label in variants:
        if tag in geo:
            lines.append(f"| {label} | {geo[tag]:.2f}x |")
    return "\n".join(lines)


def stability_table():
    runs = []
    for i in (1, 2, 3):
        r = load(f"stability_run{i}.json")
        if r:
            runs.append((f"run{i}", r))
    if not runs:
        return ""
    lines = [
        "Table: run-to-run stability of the same binary and the same protocol",
        "",
        "| run | geomean | min | max | p_1024 baseline ms | p_1024 candidate ms |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in runs:
        p = next((c for c in r["cases"] if c["case"] == "p_1024" and c.get("valid")), None)
        lines.append(
            f"| {name} | {r['summary']['geomean_speedup']:.2f}x | "
            f"{r['summary']['min_speedup']:.2f}x | {r['summary']['max_speedup']:.2f}x | "
            f"{p['medians_ms']['baseline']:.2f} | {p['medians_ms']['candidate']:.2f} |"
            if p else f"| {name} | {r['summary']['geomean_speedup']:.2f}x | | | | |"
        )
    return "\n".join(lines)


def numerical_table():
    r = load("numerical_margin.json")
    if not r:
        return ""
    impls = r["implementations"]
    total = r["trials_per_family"] * len(r["families"])
    lines = [
        f"Table: worst error in units of the allowed tolerance, {total} trials per implementation",
        "",
        "| family | " + " | ".join(f"{i} worst" for i in impls) + " |",
        "|---" * (len(impls) + 1) + "|",
    ]
    for fam in r["families"]:
        cells = []
        for i in impls:
            row = r["summary"][fam][i]
            cells.append(f"{row['max']:.4f}" + ("" if row["failed"] == 0 else f" ({row['failed']} fail)"))
        lines.append(f"| {fam} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("| implementation | worst ratio | failures |")
    lines.append("|---|---|---|")
    for i in impls:
        w = r["worst"][i]
        lines.append(f"| {i} | {exp(w['ratio'])} ({w['family']}) | {r['failures'][i]}/{total} |")
    return "\n".join(lines)


def exp(x):
    return f"{x:.4f}"


def check_table():
    r = load("check.json")
    if not r:
        return ""
    n = len(r["cases"])
    worst = max(
        c["implementations"]["candidate:sdpa"].get("max_tolerance_ratio", 0.0)
        for c in r["cases"]
    )
    return (
        f"Table: correctness suite, {n} cases, worst error "
        f"{worst:.4f} of the allowed tolerance, result: "
        f"{'all pass' if r['ok'] else 'FAILURES'}"
    )


def main():
    out = []
    bench4 = load("benchmark_t4.json")
    if bench4:
        out.append(case_table(bench4, "primary benchmark"))
    bench1 = load("benchmark_t1.json")
    if bench1:
        out.append(case_table(bench1, "single-thread benchmark"))
    for builder in (check_table, stability_table, ablation_table, numerical_table):
        text = builder()
        if text:
            out.append(text)
    text = "\n\n".join(out)
    path = os.path.join(RESULTS, "tables.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
