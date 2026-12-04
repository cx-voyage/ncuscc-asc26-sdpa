"""Optimized CPU scaled dot-product attention, NumPy only.

Every change relative to ``baseline.py`` is listed in ``docs/optimizations.md``
and measured in ``results/``.  Short version:

1. The score matrix stays in float64 until the per-row maximum has been
   subtracted.  Both the accumulation and the storage matter: a float32 store
   of a large logit (|S| ~ 1e4 is inside the declared domain) has a spacing of
   about 1e-3, which destroys the differences the softmax is built on.  After
   the subtraction the values are small, so they are converted to float32 once,
   in the same pass, and every later stage runs in float32.
2. The scale factor is folded into the small float64 copy of Q instead of the
   large score tensor.
3. Masking writes ``-inf`` directly into the score buffer instead of building a
   second tensor through ``np.where``; the additive-mask validation uses two
   reductions instead of several full-size Boolean temporaries.
4. The stable softmax runs in place, and the row normalisation is applied to
   the [B, H, Lq, Dv] result instead of the [B, H, Lq, Lk] probability matrix.
5. A causal-only call processes query blocks and trims the key range, so the
   blocked upper triangle is never computed.
"""

from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------- #
# tuning constants
# --------------------------------------------------------------------------- #
#: Input validation costs one full pass over each of Q, K, V.  Kept on by
#: default so the operator rejects the same inputs the baseline rejects; the
#: ablation in ``experiments/`` measures what dropping it would save.
VALIDATE_INPUTS = True

#: Row block size for the causal fast path.  0 disables it.
CAUSAL_BLOCK = 128


# --------------------------------------------------------------------------- #
# validation (same contract as the baseline)
# --------------------------------------------------------------------------- #
def _validate(q, k, v, scale):
    for name, x in (("q", q), ("k", k), ("v", v)):
        if not isinstance(x, np.ndarray) or x.dtype != np.float32:
            raise TypeError(f"{name} must be a float32 NumPy array")
        if x.ndim != 4 or any(n == 0 for n in x.shape):
            raise ValueError(f"{name} must have four positive dimensions")
        if not np.isfinite(x).all():
            raise ValueError(f"{name} values must be finite")
    if q.shape[:2] != k.shape[:2] or k.shape[:2] != v.shape[:2]:
        raise ValueError("batch and head dimensions must match")
    if q.shape[-1] != k.shape[-1] or k.shape[-2] != v.shape[-2]:
        raise ValueError("Q/K feature dimensions and K/V sequence lengths must match")
    if scale is not None:
        factor = float(scale)
        if not np.isfinite(factor) or abs(factor) > 10:
            raise ValueError("scale must be finite and within [-10, 10]")


# --------------------------------------------------------------------------- #
# masking, applied in place on the float64 score buffer
# --------------------------------------------------------------------------- #
def _additive_mask(scores, mask):
    """Validate an additive mask and add it into ``scores`` (in place).

    The validation uses two reductions instead of the several Boolean
    temporaries a direct transcription of the baseline needs; with a
    [1, 1, 1024, 1024] mask those temporaries are megabytes each and would cost
    more than the arithmetic they protect.

    The sum is formed in float64 for the same reason the product is: with an
    offset near 1e4 the float32 spacing is about 1e-3, so a float32 sum would
    lose exactly the mask structure the operator is asked to preserve.
    """
    maximum = mask.max()
    minimum = mask.min()
    if np.isnan(maximum) or np.isnan(minimum) or maximum > 1e4:
        # +inf fails here too, as the specification requires
        raise ValueError("additive masks allow finite values or negative infinity")

    if minimum < -1e4:
        if not np.isneginf(minimum):
            raise ValueError("finite additive mask values must be within [-10000, 10000]")
        finite = np.isfinite(mask)
        if not finite.any():
            # Every entry is blocked.  Adding -inf is what makes the softmax
            # below produce an all-zero row, so the score buffer must become
            # -inf; returning it unchanged would compute a normal softmax.
            np.copyto(scores, -np.inf)
            return scores
        if np.where(finite, mask, 0.0).min() < -1e4:
            raise ValueError("finite additive mask values must be within [-10000, 10000]")

    np.add(scores, mask, out=scores, casting="unsafe")
    return scores


def _apply_bool_mask(scores, mask, is_causal):
    """Write -inf into the positions blocked by a Boolean and/or causal mask."""
    blocked = None
    if mask is not None:
        if mask.dtype != np.bool_:
            raise TypeError("mask must be Boolean or floating point")
        # broadcast_to returns a view; the inversion is the only allocation
        blocked = ~np.broadcast_to(mask, scores.shape)
    if is_causal:
        Lq, Lk = scores.shape[-2:]
        tri = np.arange(Lk)[None, :] > np.arange(Lq)[:, None]
        blocked = tri if blocked is None else (blocked | tri)
    if blocked is not None:
        np.copyto(scores, -np.inf, where=blocked)
    return scores


# --------------------------------------------------------------------------- #
# softmax + P @ V
# --------------------------------------------------------------------------- #
def _finish(scores64, v, out=None):
    """Stable softmax over the last axis, then multiply by V.

    The per-row maximum is taken in float64 and the conversion to float32 is
    fused with subtracting it, so the score tensor is never stored in float32
    at its original magnitude.  Normalising after the product is equivalent to
    normalising P, but the division then touches [.., Dv] values instead of
    [.., Lk] values.
    """
    row_max = scores64.max(axis=-1, keepdims=True)
    # A fully masked row has row_max = -inf and exp(-inf - (-inf)) is NaN.
    # Replacing that -inf by 0 makes every exponent exp(-inf) = 0, which yields
    # the required all-zero output row once the division is skipped.
    np.copyto(row_max, 0.0, where=~np.isfinite(row_max))

    scores = np.empty(scores64.shape, dtype=np.float32)
    np.subtract(scores64, row_max, out=scores, casting="unsafe")
    np.exp(scores, out=scores)

    denominator = scores.sum(axis=-1, keepdims=True, dtype=np.float32)
    result = np.matmul(scores, v, out=out)
    np.divide(result, denominator, out=result, where=denominator != 0)
    return result


# --------------------------------------------------------------------------- #
# causal path
# --------------------------------------------------------------------------- #
def _causal_attention(q64, k64t, v):
    """Compute only the lower triangle of the score matrix.

    Query rows are handled in blocks.  For the block [i0, i1) only keys with
    j < i1 can be allowed, so both matrix products shrink to that prefix.  On a
    square causal call this removes roughly half of the arithmetic, and it
    avoids building an Lq x Lk Boolean mask.  It also keeps the float64 score
    block small, which is what makes the later conversion cheap.
    """
    B, H, Lq, _ = q64.shape
    Lk = k64t.shape[-1]
    Dv = v.shape[-1]
    out = np.empty((B, H, Lq, Dv), dtype=np.float32)
    block = CAUSAL_BLOCK if CAUSAL_BLOCK > 0 else Lq

    for i0 in range(0, Lq, block):
        i1 = min(i0 + block, Lq)
        k1 = min(i1, Lk)  # keys with j >= i1 are blocked for every row here
        if k1 == 0:
            continue
        block_scores = np.matmul(q64[:, :, i0:i1, :], k64t[..., :k1])
        # the block needs masking only where its keys pass the diagonal
        if k1 > i0 + 1:
            rows = np.arange(i0, i1)[:, None]
            cols = np.arange(k1)[None, :]
            np.copyto(block_scores, -np.inf, where=cols > rows)
        _finish(block_scores, v[:, :, :k1, :], out=out[:, :, i0:i1, :])
    return out


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #
def sdpa(q, k, v, *, attn_mask=None, is_causal=False, scale=None):
    """Return softmax(scale * QK^T + mask) @ V as a float32 NumPy array."""
    if VALIDATE_INPUTS:
        _validate(q, k, v, scale)

    D = q.shape[-1]
    alpha = 1.0 / np.sqrt(D) if scale is None else float(scale)

    # Scaling happens on the small operand and in float64, so it adds no
    # second rounding to the scores.
    q64 = q.astype(np.float64)
    if alpha != 1.0:
        q64 *= alpha
    k64t = np.swapaxes(k.astype(np.float64), -1, -2)

    if is_causal and attn_mask is None:
        return _causal_attention(q64, k64t, v)

    scores = np.matmul(q64, k64t)

    if attn_mask is not None:
        mask = np.asarray(attn_mask)
        if mask.dtype == np.bool_:
            _apply_bool_mask(scores, mask, is_causal)
        elif np.issubdtype(mask.dtype, np.floating):
            _additive_mask(scores, mask)
            if is_causal:
                _apply_bool_mask(scores, None, True)
        else:
            raise TypeError("mask must be Boolean or floating point")
    elif is_causal:
        _apply_bool_mask(scores, None, True)

    return _finish(scores, v)
