# NCUSCC ASC 2026 selection — Problem 1 (SDPA on CPU)

An optimised NumPy implementation of scaled dot-product attention for the
NCUSCC/ASC 2026 team-selection task, plus the harness, the raw measurements and
the analysis behind every claim in `report/report.pdf`.

The designated baseline (`baseline.py`) is **unmodified**. Its SHA256 is

```
E0CB177B7ADD1053A5B02A3769D6C2548D3C20C8BE3E83CA30956EE051183F04
```

which matches the file shipped in `26ASC选拔/ncuscc-asc26-sdpa/`.

## Result at a glance

| | |
|---|---|
| correctness | 35/35 cases vs an independent float64 reference |
| numerical margin | worst error 0.9 % of the allowed tolerance over 1 400 adversarial trials (≈111× headroom) |
| speedup | 2.53× geomean over 12 shapes, 1.49×–5.46× (4 threads); 2.51× at 1 thread |
| largest win | causal, non-square 512×1024: 5.46× |
| smallest win | 64×64×64: 1.49× — dominated by per-BLAS-call overhead, see `docs/optimizations.md` |

The speedup is limited on purpose: a pure-float32 version reaches 3.9× but
produces outputs outside the required tolerance on one uniform input in thirty,
and on 38 % of a 1 400-trial adversarial sweep. `variants/v2_inplace.py` is that
version, kept in the repository as a control, and
`experiments/numerical_margin.py` measures both.

## Layout

```
baseline.py                the designated baseline, byte-for-byte unchanged
candidate.py               the optimised implementation (the submitted algorithm)
sdpa_bench/                correctness checker + same-device paired benchmark
  cases.py                 35 correctness cases, 12 performance cases
  reference.py             independent float64 reference and tolerance
  check.py                 check command
  benchmark.py             benchmark command (paired, alternating, medians)
  device.py                environment capture written into every result file
variants/                  ablation controls (v1..v4, see docs/optimizations.md)
experiments/               numerical sweep, ablation runner, cache-blocking A/B
results/                   raw JSON + logs + generated tables
  archive/                 earlier thread sweep and macro-ablation summary
docs/                      optimisation notes and the Chinese oral-defence pack
report/                    report source and the built PDF
reproduce.ps1 / .sh        one command for everything
```

## Requirements

* Python 3.11 (3.10+ should work)
* NumPy 2.x — the measurements used 2.4.6 with scipy-openblas 0.3.31
* Windows 10/11, Linux or WSL. No GPU, no compiler, no extra packages.

```bash
python -m venv .venv
.venv/Scripts/pip install numpy==2.4.6      # Linux: .venv/bin/pip
```

## Quick start

```bash
# correctness against the independent float64 reference
python -m sdpa_bench check --implementation candidate:sdpa

# same-device paired benchmark, two warm-up calls, five measured pairs
python -m sdpa_bench benchmark \
    --implementation candidate:sdpa \
    --threads 4 \
    --device-label "$(hostname)" \
    --power-mode high-performance \
    --power-source ac \
    --environment native \
    --output results/benchmark_t4.json
```

`--threads N` sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
`MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS` and `NUMEXPR_NUM_THREADS` **before
NumPy is imported**, which is when OpenBLAS reads them. The value is written
into the result file, so a run can never be mislabelled.

Everything at once:

```powershell
powershell -ExecutionPolicy Bypass -File reproduce.ps1          # Windows
./reproduce.sh                                                  # Linux / WSL
```

## What the benchmark guarantees

The measurement protocol is the part that is easy to get wrong, so it is
enforced by the code rather than by discipline:

* both implementations live in **one process** on one machine, so they see the
  same CPU state, the same BLAS and the same thermal history;
* **correctness first**: a case is only timed when both implementations pass the
  reference comparison, and every single measured call is verified again;
* **fresh inputs for every measured pair**, identical inside the pair, generated
  outside the timed region;
* **two warm-up calls and five measured calls** per implementation per case, at
  least, with the order **alternated** between repetitions;
* the reported number is the **median**, and every raw sample (nanoseconds) is
  kept in the JSON;
* the machine, BLAS version, thread environment and power state are captured in
  the same file as the timings.

## A note on the missing harness

The archive in `26ASC选拔/` ships `baseline.py` and a README that documents a
`sdpa_bench` command line, but the package itself is not present. `sdpa_bench/`
in this repository is therefore written to the documented interface
(`check` / `benchmark`, `--implementation module:attr`, `--threads`,
device/power declarations). `sdpa_bench/reference.py` is an independent float64
implementation of the operator, written from the specification rather than
adapted from `baseline.py`, so that agreement between the two is evidence and
not a shared bug.

## Reproducing the analysis

```bash
python experiments/numerical_margin.py --trials 200   # 1 400 adversarial trials
python experiments/run_ablation.py --threads 4        # one-change-at-a-time table
python experiments/scratch_block_ab.py                # cache blocking A/B (negative)
python experiments/make_tables.py                     # JSON -> Markdown tables
```

## AI use

The work was done with an AI assistant; the report has a dedicated section
(`AI Use and Independent Verification`) that says exactly what the assistant
produced, what was verified by execution, and how the human author
independently checks it. Short version: every number in `results/` is produced
by code in this repository and can be regenerated; the assistant did not
invent measurements.

## Licence

Code in this repository is provided for the NCUSCC/ASC selection exercise.
`baseline.py` remains the property of the task authors.
