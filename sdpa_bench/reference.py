"""Independent float64 reference for scaled dot-product attention.

This module is written directly from the operator definition in the problem
statement and deliberately does not import ``baseline.py``.  If the reference
were derived from the baseline, the two could share the same misunderstanding
of the specification and still agree with each other.  Keeping them separate
means a disagreement is real information.

Semantics implemented here (the single source of truth for the checker):

* scores  S = alpha * Q K^T,  alpha = 1/sqrt(D) unless ``scale`` is given;
* Boolean masks: True allows.  Additive masks: value is added, -inf masks.
* causal: key index j <= query index i, upper-left aligned, also when
  Lq != Lk;
* both masks may be supplied together and are combined (union of blocked
  positions);
* stable softmax over the key axis; a fully masked row yields an all-zero
  output row instead of NaN;
* the result is returned as float32.
"""

from __future__ import annotations

import numpy as np


def sdpa_ref(q, k, v, *, attn_mask=None, is_causal=False, scale=None):
    """float64 reference. Same call signature as the operator under test."""
    q64 = np.asarray(q, dtype=np.float64)
    k64 = np.asarray(k, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)

    alpha = 1.0 / np.sqrt(q64.shape[-1]) if scale is None else float(scale)

    # einsum instead of matmul on purpose: a different code path in NumPy,
    # which makes an accidental shared-bug less likely.
    scores = np.einsum("bhqd,bhkd->bhqk", q64, k64) * alpha

    if is_causal:
        i = np.arange(scores.shape[-2])[:, None]
        j = np.arange(scores.shape[-1])[None, :]
        scores = np.where(j <= i, scores, -np.inf)

    if attn_mask is not None:
        mask = np.asarray(attn_mask)
        if mask.dtype == np.bool_:
            allowed = np.broadcast_to(mask, scores.shape)
            scores = np.where(allowed, scores, -np.inf)
        else:
            bias = np.broadcast_to(mask.astype(np.float64), scores.shape)
            scores = scores + bias

    with np.errstate(invalid="ignore", over="ignore"):
        # A row is "live" when it has at least one finite score.  Fully masked
        # rows must produce exactly zero and must never see (-inf) - (-inf).
        live = np.isfinite(scores).any(axis=-1, keepdims=True)
        row_max = np.max(scores, axis=-1, keepdims=True)
        row_max = np.where(live, row_max, 0.0)
        weights = np.exp(scores - row_max)
        weights = np.where(live, weights, 0.0)

    denominator = weights.sum(axis=-1, keepdims=True)
    probabilities = np.zeros_like(weights)
    np.divide(weights, denominator, out=probabilities, where=denominator != 0)

    return (probabilities @ v64).astype(np.float32, copy=False)


def tolerance(reference):
    """Elementwise tolerance from the problem statement."""
    return 1e-4 + 1e-3 * np.abs(np.asarray(reference, dtype=np.float64))


def compare(actual, reference):
    """Return error statistics for one output pair.

    ``worst_ratio`` is the smallest t such that
    ``|actual - ref| <= t * (1e-4 + 1e-3 |ref|)`` holds for every element.
    A value below 1.0 means the output is inside the required tolerance; the
    distance below 1.0 is the numerical safety margin.
    """
    actual64 = np.asarray(actual, dtype=np.float64)
    ref64 = np.asarray(reference, dtype=np.float64)
    if actual64.shape != ref64.shape:
        return {
            "ok": False,
            "reason": f"shape mismatch: {actual64.shape} != {ref64.shape}",
        }
    if not np.isfinite(actual64).all():
        return {"ok": False, "reason": "output contains NaN or infinity"}

    error = np.abs(actual64 - ref64)
    limit = tolerance(ref64)
    ratio = error / limit
    worst = float(ratio.max()) if ratio.size else 0.0
    return {
        "ok": bool(worst <= 1.0),
        "max_abs_error": float(error.max()) if error.size else 0.0,
        "max_tolerance_ratio": worst,
        "mismatched_elements": int((ratio > 1.0).sum()),
        "elements": int(ratio.size),
    }
