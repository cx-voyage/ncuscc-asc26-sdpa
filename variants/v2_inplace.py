"""Ablation control: the fast float32 pipeline, kept on purpose.

This is what a purely performance-driven answer looks like: float32 end to end,
everything fused and in place, about 4x on the large cases.  It is also wrong.

``experiments/numerical_margin.py`` finds outputs above the required tolerance
for roughly one uniform input in a thousand, because a float32 QK^T loses too
much of a large logit, and a float32 *store* of a logit near 1e4 has a spacing
of 1e-3.  Keeping this file means the report can show the size of the trade-off
instead of asserting it.
"""

from __future__ import annotations

import numpy as np

from candidate import _validate

NEG_INF = np.float32(-np.inf)


def _mask(scores, attn_mask, is_causal):
    blocked = None
    if attn_mask is not None:
        mask = np.asarray(attn_mask)
        if mask.dtype == np.bool_:
            blocked = ~np.broadcast_to(mask, scores.shape)
        elif np.issubdtype(mask.dtype, np.floating):
            np.add(scores, mask, out=scores)
        else:
            raise TypeError("mask must be Boolean or floating point")
    if is_causal:
        Lq, Lk = scores.shape[-2:]
        tri = np.arange(Lk)[None, :] > np.arange(Lq)[:, None]
        blocked = tri if blocked is None else (blocked | tri)
    if blocked is not None:
        np.copyto(scores, NEG_INF, where=blocked)
    return scores


def sdpa(q, k, v, *, attn_mask=None, is_causal=False, scale=None):
    _validate(q, k, v, scale)

    D = q.shape[-1]
    alpha = 1.0 / np.sqrt(D) if scale is None else float(scale)

    q_scaled = q if alpha == 1.0 else q * np.float32(alpha)
    scores = np.matmul(q_scaled, np.swapaxes(k, -1, -2))
    _mask(scores, attn_mask, is_causal)

    row_max = scores.max(axis=-1, keepdims=True)
    np.copyto(row_max, 0.0, where=~np.isfinite(row_max))
    np.subtract(scores, row_max, out=scores)
    np.exp(scores, out=scores)
    denominator = scores.sum(axis=-1, keepdims=True, dtype=np.float32)
    result = np.matmul(scores, v)
    np.divide(result, denominator, out=result, where=denominator != 0)
    return result
