"""Public correctness checks and same-device paired benchmark for SDPA.

This package reproduces the command line surface documented for the selection
test:

    python -m sdpa_bench check     --implementation candidate:sdpa
    python -m sdpa_bench benchmark --implementation candidate:sdpa ...

Design rules that the runner enforces, because they are part of the task
statement:

* correctness is decided against an independent float64 reference, with the
  tolerance  |O - O_ref| <= 1e-4 + 1e-3 * |O_ref| ;
* the baseline and the candidate are measured in the same process, on the same
  machine, with identical inputs for a given pair;
* input generation happens outside the timed window, allocations and any
  conversion inside the call are included;
* at least two warm-up calls and at least five measured calls per
  implementation, with the execution order alternated between repetitions;
* the reported number is the median, raw samples are kept in the JSON output.
"""

__all__ = ["cases", "reference", "check", "benchmark", "device"]
__version__ = "1.0.0"
