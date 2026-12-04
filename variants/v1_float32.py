"""Ablation step 1: float32 arithmetic only.

The control flow is a transcription of ``baseline.py``: every intermediate is
built by a fresh NumPy expression, the probabilities are normalised before the
product with V, and the mask is applied with ``np.where``.  The only change is
that no float64 copy is made.  This isolates the effect of the working dtype
from every other change in ``candidate.py``.
"""

from __future__ import annotations

import numpy as np

from candidate import _validate


def sdpa(q, k, v, *, attn_mask=None, is_causal=False, scale=None):
    _validate(q, k, v, scale)

    B, H, Lq, D = q.shape
    Lk = k.shape[-2]
    factor = 1.0 / np.sqrt(D) if scale is None else float(scale)

    scores = np.matmul(q, np.swapaxes(k, -1, -2)) * np.float32(factor)

    if attn_mask is not None:
        mask = np.asarray(attn_mask)
        if mask.dtype == np.bool_:
            scores = np.where(np.broadcast_to(mask, scores.shape), scores, -np.inf)
        elif np.issubdtype(mask.dtype, np.floating):
            scores = scores + np.broadcast_to(mask, scores.shape)
        else:
            raise TypeError("mask must be Boolean or floating point")

    if is_causal:
        allowed = np.arange(Lk)[None, :] <= np.arange(Lq)[:, None]
        scores = np.where(allowed, scores, -np.inf)

    row_max = scores.max(axis=-1, keepdims=True)
    safe_max = np.where(np.isfinite(row_max), row_max, 0.0)
    weights = np.exp(scores - safe_max)
    denominator = weights.sum(axis=-1, keepdims=True)
    probabilities = np.divide(
        weights, denominator, out=np.zeros_like(weights), where=denominator != 0
    )
    return np.matmul(probabilities, v)
