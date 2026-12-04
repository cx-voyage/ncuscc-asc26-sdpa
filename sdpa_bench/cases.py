"""Declarative case list plus the deterministic input generator.

Every case is described by a small record so the benchmark JSON can be
reproduced from it alone: same seed, same generator, same mask, same shape.

Input domain (problem statement): Q, K, V are float32 with |x| <= 10, finite.
A supplied scale is finite with |scale| <= 10.  Finite additive mask values
satisfy |m| <= 1e4 and -inf is allowed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class Case:
    name: str
    B: int
    H: int
    Lq: int
    Lk: int
    D: int
    Dv: int
    mask: str = "none"
    causal: bool = False
    scale: Optional[float] = None
    seed: int = 0
    generator: str = "normal"
    layout: str = "contiguous"
    note: str = ""


# --------------------------------------------------------------------------- #
# value generators
# --------------------------------------------------------------------------- #
def _values(rng, shape, kind):
    """Generate float32 values inside the declared domain (|x| <= 10)."""
    if kind == "normal":
        # N(0, 2.5) clipped to the domain: typical magnitudes, few saturations
        return np.clip(rng.standard_normal(shape) * 2.5, -10.0, 10.0).astype(np.float32)
    if kind == "uniform":
        return rng.uniform(-10.0, 10.0, size=shape).astype(np.float32)
    if kind == "saturating":
        # every element is at the domain limit: worst case for accumulation
        return (rng.integers(0, 2, size=shape) * 20.0 - 10.0).astype(np.float32)
    if kind == "duplicate_keys":
        # keys repeat in blocks, so several logits are exactly tied
        return np.clip(rng.standard_normal(shape) * 2.5, -10.0, 10.0).astype(np.float32)
    raise ValueError(f"unknown generator {kind!r}")


def _layout(x, kind, rng):
    """Return x either as-is or as a non-contiguous view with the same values."""
    if kind == "contiguous":
        return x
    if kind == "strided":
        # round-trip through a transposed copy, then back: the result has the
        # same values but unit stride on the feature axis is gone
        moved = np.ascontiguousarray(np.swapaxes(x, -1, -2))
        view = np.swapaxes(moved, -1, -2)
        return view
    raise ValueError(f"unknown layout {kind!r}")


def _duplicate_rows(x, blocks):
    """Repeat key rows in blocks so exact ties appear in the scores."""
    if x.shape[-2] < 2:
        return x
    y = x.copy()
    chunk = max(1, x.shape[-2] // blocks)
    for start in range(0, x.shape[-2], chunk):
        y[..., start:start + chunk, :] = y[..., start:start + 1, :]
    return y


# --------------------------------------------------------------------------- #
# input generation
# --------------------------------------------------------------------------- #
def make_inputs(case: Case):
    """Return a dict with q, k, v, attn_mask, is_causal, scale.

    The generator is a pure function of the case record, so a case can be
    regenerated bit-for-bit from its description in the result JSON.
    """
    rng = np.random.default_rng(case.seed)
    shape_q = (case.B, case.H, case.Lq, case.D)
    shape_k = (case.B, case.H, case.Lk, case.D)
    shape_v = (case.B, case.H, case.Lk, case.Dv)

    q = _values(rng, shape_q, case.generator)
    k = _values(rng, shape_k, case.generator)
    v = _values(rng, shape_v, case.generator if case.generator != "saturating" else "normal")

    if case.generator == "duplicate_keys":
        k = _duplicate_rows(k, blocks=4)

    q = _layout(q, case.layout, rng)
    k = _layout(k, case.layout, rng)
    v = _layout(v, case.layout, rng)

    return {
        "q": q,
        "k": k,
        "v": v,
        "attn_mask": make_mask(case, rng),
        "is_causal": case.causal,
        "scale": case.scale,
    }


def make_mask(case: Case, rng):
    kind = case.mask
    if kind == "none":
        return None

    B, H, Lq, Lk = case.B, case.H, case.Lq, case.Lk

    if kind in ("bool", "bool_bcast", "bool_masked_rows"):
        shape = (1, 1, Lq, Lk) if kind == "bool_bcast" else (B, H, Lq, Lk)
        # block-structured mask: a contiguous window of keys is allowed, which
        # is closer to real attention masks than i.i.d. coin flips
        allowed = np.zeros(shape, dtype=bool)
        width = max(1, Lk // 2)
        for j in range(Lk):
            if j % 3 != 2:
                allowed[..., :, j] = True
        allowed[..., :, :width] = True
        if kind == "bool_masked_rows":
            allowed[..., 0, :] = False            # a fully masked query row
            allowed[-(B - 1) // 2 if B > 1 else 0, 0, 1, :] = False
        return allowed

    if kind == "bool_all_false":
        # streaming-style "nothing outside the cache": every row is masked
        return np.zeros((B, H, Lq, Lk), dtype=bool)

    if kind in ("float", "float64", "float_large", "float_neginf", "float_masked_rows", "float_all_neginf"):
        dtype = np.float64 if kind == "float64" else np.float32
        if kind == "float_all_neginf":
            # a mask that blocks everything: every output row must be exactly 0
            return np.full((B, H, Lq, Lk), -np.inf, dtype=dtype)
        bias = rng.standard_normal((B, H, Lq, Lk)) * 0.5
        if kind == "float_large":
            # large offsets with tiny differences: precision stress for the
            # "preserve small differences at 1e4" requirement
            bias = -1e4 + rng.integers(0, 3, size=bias.shape) * 1e-3
        bias = bias.astype(dtype)
        if kind in ("float_neginf", "float_masked_rows"):
            blocked = np.zeros((B, H, Lq, Lk), dtype=bool)
            blocked[..., ::3] = True
            bias = np.where(blocked, -np.inf, bias).astype(dtype)
        if kind == "float_masked_rows":
            bias[..., 0, :] = -np.inf
        return bias

    raise ValueError(f"unknown mask kind {kind!r}")


# --------------------------------------------------------------------------- #
# correctness cases
# --------------------------------------------------------------------------- #
def correctness_cases():
    """Covers the public test description and the hidden-test risk list."""
    C = Case
    cases = [
        # --- basic shapes -----------------------------------------------------
        C("tiny_square", 1, 1, 7, 7, 32, 32, seed=1),
        C("base_1x4", 1, 4, 64, 64, 64, 64, seed=2),
        C("batch2_d32", 2, 4, 64, 64, 32, 32, seed=3),
        C("dv_differs", 2, 2, 64, 64, 64, 32, seed=4, note="Dv != D"),
        C("d128_generality", 2, 2, 48, 48, 128, 128, seed=5,
          note="D outside the public {32,64} set"),
        # --- non-square -------------------------------------------------------
        C("nonsquare_q_short", 1, 4, 16, 37, 64, 64, seed=6),
        C("nonsquare_q_long", 1, 2, 50, 17, 32, 64, seed=7),
        C("nonsquare_extreme", 1, 1, 1, 257, 32, 32, seed=8),
        # --- causal -----------------------------------------------------------
        C("causal_square", 1, 4, 64, 64, 64, 64, causal=True, seed=9),
        C("causal_q_lt_k", 1, 2, 40, 96, 32, 32, causal=True, seed=10),
        C("causal_q_gt_k", 1, 2, 96, 40, 32, 32, causal=True, seed=11),
        C("causal_1x1", 2, 1, 1, 1, 32, 32, causal=True, seed=12),
        # --- boolean masks ----------------------------------------------------
        C("bool_broadcast", 1, 4, 64, 64, 32, 32, mask="bool_bcast", seed=13),
        C("bool_per_head", 2, 4, 32, 48, 32, 32, mask="bool", seed=14),
        C("bool_with_causal", 1, 2, 32, 64, 32, 32, mask="bool", causal=True, seed=15),
        C("bool_fully_masked_rows", 2, 2, 16, 16, 32, 32,
          mask="bool_masked_rows", seed=16),
        # --- additive masks ---------------------------------------------------
        C("float32_mask", 1, 4, 64, 64, 64, 64, mask="float", seed=17),
        C("float64_mask", 1, 2, 32, 32, 32, 32, mask="float64", seed=18),
        C("mask_neginf", 1, 4, 64, 64, 32, 32, mask="float_neginf", seed=19),
        C("mask_large_offset", 1, 2, 64, 64, 32, 32, mask="float_large", seed=20),
        C("mask_fully_masked_rows", 2, 2, 16, 16, 32, 32,
          mask="float_masked_rows", seed=21),
        C("mask_all_neginf", 1, 2, 32, 32, 32, 32,
          mask="float_all_neginf", seed=34,
          note="every entry blocked: all output rows must be exactly 0"),
        C("bool_all_false", 1, 2, 32, 32, 32, 32,
          mask="bool_all_false", seed=35,
          note="every entry blocked via a Boolean mask"),
        C("mask_and_causal", 1, 2, 32, 64, 32, 32, mask="float", causal=True, seed=22),
        # --- scale ------------------------------------------------------------
        C("scale_half", 1, 2, 32, 32, 32, 32, scale=0.5, seed=23),
        C("scale_zero", 1, 2, 32, 32, 32, 32, scale=0.0, seed=24),
        C("scale_ten", 1, 2, 32, 32, 32, 32, scale=10.0, seed=25),
        # --- degenerate sequence lengths -------------------------------------
        C("lq_one", 1, 4, 1, 128, 64, 64, seed=26),
        C("lk_one", 1, 4, 128, 1, 64, 32, seed=27),
        # --- memory layout ----------------------------------------------------
        C("noncontiguous", 1, 2, 64, 64, 32, 32, layout="strided", seed=28),
        C("noncontiguous_causal", 1, 2, 48, 48, 64, 64, layout="strided",
          causal=True, seed=29),
        # --- numerical stability ---------------------------------------------
        C("saturating_values", 1, 4, 128, 128, 64, 64, generator="saturating",
          seed=30, note="all |q|,|k| = 10"),
        C("saturating_scale10", 1, 2, 64, 64, 64, 64, generator="saturating",
          scale=10.0, seed=31),
        C("tied_logits", 2, 2, 64, 64, 64, 64, generator="duplicate_keys", seed=32),
        C("uniform_values", 1, 2, 96, 96, 32, 32, generator="uniform", seed=33),
    ]
    return cases


# --------------------------------------------------------------------------- #
# performance cases
# --------------------------------------------------------------------------- #
def performance_cases():
    """Sequence lengths 64/256/512/1024, masked and unmasked, one non-square."""
    C = Case
    return [
        C("p_64", 1, 4, 64, 64, 64, 64, seed=101),
        C("p_256", 1, 4, 256, 256, 64, 64, seed=102),
        C("p_512", 1, 4, 512, 512, 64, 64, seed=103),
        C("p_1024", 1, 4, 1024, 1024, 64, 64, seed=104),
        C("p_256_causal", 1, 4, 256, 256, 64, 64, causal=True, seed=105),
        C("p_512_causal", 1, 4, 512, 512, 64, 64, causal=True, seed=106),
        C("p_1024_causal", 1, 4, 1024, 1024, 64, 64, causal=True, seed=107),
        C("p_512x1024_causal", 1, 4, 512, 1024, 64, 64, causal=True, seed=108,
          note="non-square"),
        C("p_256_boolmask", 1, 4, 256, 256, 32, 32, mask="bool", seed=109),
        C("p_1024_floatmask", 1, 1, 1024, 1024, 64, 64, mask="float", seed=110),
        C("p_b2_h4_512", 2, 4, 512, 512, 64, 64, seed=111),
        C("p_d32_1024", 1, 4, 1024, 1024, 32, 32, seed=112),
    ]


def all_cases():
    return correctness_cases() + performance_cases()


def subset(names):
    by_name = {c.name: c for c in all_cases()}
    missing = [n for n in names if n not in by_name]
    if missing:
        raise KeyError(f"unknown case(s): {missing}")
    return [by_name[n] for n in names]


def with_seed(case: Case, seed: int) -> Case:
    """Copy of ``case`` with a different seed (used for fresh measured inputs)."""
    return replace(case, seed=seed)
