# Reproduce every number in the report.
#
#   powershell -ExecutionPolicy Bypass -File reproduce.ps1
#   powershell -ExecutionPolicy Bypass -File reproduce.ps1 -Threads 1 -Quick
#
# Requirements: Python 3.11+ with NumPy 2.x (see README.md).  Set $env:PYTHON to
# point at a specific interpreter, otherwise "python" from PATH is used.

param(
    [int]$Threads = 4,
    [string]$Device = "Lenovo-i5-1155G7",
    [string]$PowerMode = "high-performance",
    [switch]$Quick
)

$ErrorActionPreference = "Stop"
$python = if ($env:PYTHON) { $env:PYTHON } else { "python" }
$root = $PSScriptRoot
Push-Location $root

function Step($name) { Write-Host "`n=== $name ===" -ForegroundColor Cyan }

Step "environment"
& $python -c "import sys, numpy; print('python', sys.version.split()[0]); print('numpy', numpy.__version__)"

Step "correctness (35 cases, candidate vs independent float64 reference)"
& $python -m sdpa_bench check --implementation candidate:sdpa --output results/check.json

Step "paired benchmark, threads=$Threads"
& $python -m sdpa_bench benchmark `
    --implementation candidate:sdpa `
    --threads $Threads `
    --device-label $Device `
    --power-mode $PowerMode `
    --power-source ac `
    --environment native `
    --output "results/benchmark_t$Threads.json"

if (-not $Quick) {
    Step "stability: two more independent paired runs"
    foreach ($i in 2, 3) {
        & $python -m sdpa_bench benchmark `
            --implementation candidate:sdpa --threads $Threads `
            --device-label $Device --power-mode $PowerMode `
            --power-source ac --environment native --quiet `
            --output "results/stability_run$i.json"
    }

    Step "ablation variants (each in its own process)"
    foreach ($v in @("variants.v1_float32", "variants.v2_inplace",
                     "variants.v3_float64_qk", "variants.v4_no_validation")) {
        $tag = $v.Split(".")[-1]
        & $python -m sdpa_bench benchmark `
            --implementation "$v`:sdpa" --threads $Threads `
            --device-label $Device --power-mode $PowerMode `
            --power-source ac --environment native --quiet `
            --output "results/ablation_$tag.json"
    }

    Step "numerical safety margin (1400 adversarial trials)"
    & $python experiments/numerical_margin.py --trials 200 `
        --output results/numerical_margin.json

    Step "cache-blocking A/B (negative result)"
    & $python experiments/scratch_block_ab.py

    Step "tables"
    & $python experiments/make_tables.py
}

Pop-Location
Write-Host "`nDone." -ForegroundColor Green
