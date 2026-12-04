"""Render the primary benchmark as a standalone SVG (no plotting dependency).

Usage:  python experiments/make_chart.py [results/benchmark_t4.json]
Writes  results/speedup.svg
"""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "benchmark_t4.json")
    with open(src, encoding="utf-8") as fh:
        report = json.load(fh)

    cases = [c for c in report["cases"] if c.get("valid")]
    cases.sort(key=lambda c: c["speedup"])

    label_w, bar_w, row_h, pad = 190, 380, 26, 26
    width = label_w + bar_w + 120
    height = pad * 2 + row_h * len(cases) + 40
    vmax = max(c["speedup"] for c in cases)
    scale = bar_w / (vmax * 1.05)

    colors = {"none": "#3b6ea5", "causal": "#2f8f5b", "bool": "#a06a1f", "float": "#8a4b8f"}
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Helvetica, Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{pad}" y="{pad}" font-size="15" font-weight="bold">'
        f'Speedup over the designated baseline (median of 5 paired repetitions, 4 threads)'
        f"</text>",
        f'<text x="{pad}" y="{pad + 18}" font-size="11" fill="#555">'
        f'geomean {report["summary"]["geomean_speedup"]:.2f}x over {len(cases)} cases</text>',
    ]
    top = pad + 40
    for i, case in enumerate(cases):
        y = top + i * row_h
        kind = "causal" if case["causal"] else case["mask"]
        colour = colors.get("causal" if case["causal"] else ("bool" if case["mask"].startswith("bool") else ("float" if case["mask"].startswith("float") else "none")), "#3b6ea5")
        w = case["speedup"] * scale
        out.append(f'<text x="{label_w - 8}" y="{y + 16}" font-size="11" text-anchor="end" fill="#222">{case["case"]}</text>')
        out.append(f'<rect x="{label_w}" y="{y + 5}" width="{w:.1f}" height="{row_h - 12}" fill="{colour}" rx="2"/>')
        out.append(f'<text x="{label_w + w + 6:.1f}" y="{y + 16}" font-size="11" fill="#222">{case["speedup"]:.2f}x</text>')
    # reference line at 1.0
    x1 = label_w + 1 * scale
    out.append(f'<line x1="{x1:.1f}" y1="{top - 6}" x2="{x1:.1f}" y2="{top + row_h * len(cases)}" stroke="#999" stroke-dasharray="3,3"/>')
    out.append(f'<text x="{x1 + 4:.1f}" y="{top - 10}" font-size="10" fill="#777">1.0x = baseline</text>')
    # legend
    lx = label_w
    for i, (name, colour) in enumerate((("unmasked", colors["none"]), ("causal", colors["causal"]), ("bool mask", colors["bool"]), ("additive mask", colors["float"]))):
        out.append(f'<rect x="{lx + i * 110}" y="{top + row_h * len(cases) + 8}" width="9" height="9" fill="{colour}"/>')
        out.append(f'<text x="{lx + i * 110 + 13}" y="{top + row_h * len(cases) + 16}" font-size="10" fill="#333">{name}</text>')
    out.append("</svg>")

    path = os.path.join(ROOT, "results", "speedup.svg")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
