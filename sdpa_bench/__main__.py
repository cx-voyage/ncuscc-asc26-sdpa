"""CLI: ``python -m sdpa_bench {check,benchmark} ...``

The thread count is applied to the BLAS environment *before* NumPy is
imported, because OpenBLAS/MKL read those variables when the library is
loaded.  That is why argument pre-parsing happens at the top of this module.
"""

from __future__ import annotations

import argparse
import os
import sys

THREAD_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _early_value(argv, flag):
    for i, token in enumerate(argv):
        if token == flag and i + 1 < len(argv):
            return argv[i + 1]
        if token.startswith(flag + "="):
            return token.split("=", 1)[1]
    return None


def apply_threads(argv):
    """Export the thread limit before NumPy (and therefore BLAS) is imported."""
    value = _early_value(argv, "--threads")
    if value is None:
        return None
    n = int(value)
    if n < 1:
        raise SystemExit("--threads must be >= 1")
    for var in THREAD_VARS:
        os.environ[var] = str(n)
    return n


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m sdpa_bench",
        description="Correctness checks and same-device paired benchmark for SDPA.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--implementation",
        action="append",
        metavar="MODULE:ATTR",
        help="implementation to load, default candidate:sdpa (repeatable)",
    )
    common.add_argument("--cases", nargs="*", help="restrict to these case names")
    common.add_argument("--quiet", action="store_true")

    p_check = sub.add_parser("check", parents=[common], help="correctness only")
    p_check.add_argument("--output", help="write the JSON report here")

    p_bench = sub.add_parser("benchmark", parents=[common], help="paired timing")
    p_bench.add_argument("--baseline", default="baseline:sdpa")
    p_bench.add_argument("--threads", type=int, default=None,
                         help="BLAS thread limit, applied before NumPy import")
    p_bench.add_argument("--warmups", type=int, default=2)
    p_bench.add_argument("--repeats", type=int, default=5)
    p_bench.add_argument("--device-label", default="unknown")
    p_bench.add_argument("--power-mode", default="unknown")
    p_bench.add_argument("--power-source", default="unknown")
    p_bench.add_argument("--environment", default="native",
                         help="native | wsl | container | vm")
    p_bench.add_argument("--output", help="write the JSON report here")
    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    threads = apply_threads(argv)  # must happen before the imports below

    from . import benchmark, check, device  # noqa: E402  (imports NumPy)

    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.implementation:
        args.implementation = ["candidate:sdpa"]

    if args.command == "check":
        return check.main(args)

    meta = device.collect(
        threads=threads,
        device_label=args.device_label,
        power_mode=args.power_mode,
        power_source=args.power_source,
        environment=args.environment,
    )
    return benchmark.main(args, meta)


if __name__ == "__main__":
    raise SystemExit(main())
