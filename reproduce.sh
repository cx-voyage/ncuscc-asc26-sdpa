#!/usr/bin/env bash
# Reproduce every number in the report (POSIX shell, for Linux/WSL judges).
#
#   ./reproduce.sh            # threads = 4, full suite
#   ./reproduce.sh 1          # threads = 1
#
# Requirements: python3 with numpy 2.x (see README.md).  Override the
# interpreter with PYTHON=....

set -euo pipefail
cd "$(dirname "$0")"

THREADS="${1:-4}"
PYTHON="${PYTHON:-python3}"

echo "=== environment ==="
"$PYTHON" -c "import sys, numpy; print('python', sys.version.split()[0]); print('numpy', numpy.__version__)"

echo "=== correctness ==="
"$PYTHON" -m sdpa_bench check --implementation candidate:sdpa --output results/check.json

echo "=== paired benchmark, threads=$THREADS ==="
"$PYTHON" -m sdpa_bench benchmark \
    --implementation candidate:sdpa \
    --threads "$THREADS" \
    --device-label "$(uname -n)" \
    --power-mode "${POWER_MODE:-unknown}" \
    --power-source "${POWER_SOURCE:-unknown}" \
    --environment native \
    --output "results/benchmark_t${THREADS}.json"

echo "=== numerical safety margin ==="
"$PYTHON" experiments/numerical_margin.py --trials 200 --output results/numerical_margin.json

echo "=== tables ==="
"$PYTHON" experiments/make_tables.py
