# What was changed, why, and what it cost

This document explains every difference between `candidate.py` and
`baseline.py`, in the order in which the work was done. Each section states the
idea, the code that implements it, the measurement that supports it, and the
price paid. The numbers come from `results/` and can be regenerated with
`reproduce.ps1`.

Machine: Lenovo i5‑1155G7 (4 physical cores / 8 logical, AVX‑512, 15.8 GB RAM),
Windows 10 26300, Python 3.11.6, NumPy 2.4.6, scipy‑openblas 0.3.31, power plan
*high performance* on AC.

---

## 0. Where the time goes

The operator is

```
S = alpha * Q K^T            [B, H, Lq, Lk]     two matrix products and a softmax
P = softmax(S + mask)
O = P V                      [B, H, Lq, Dv]
```

For `B=1, H=4, Lq=Lk=1024, D=64` one call is 2 × 537 MFLOP of GEMM and 4 Mi
softmax elements. Measured stage by stage (`experiments/profile_stages.py`):

| stage | float64 (baseline) | float32 |
|---|---|---|
| `QK^T` GEMM | 0.54 GFLOP, dgemm | 0.54 GFLOP, sgemm, ≈2× faster |
| `exp` over 4 Mi elements | 11.2 ms | 3.5 ms |
| row max | 2.1 ms | 0.9 ms |
| row sum | 3.3 ms | 1.9 ms |
| `P@V` GEMM | same FLOPs, dgemm | sgemm |
| conversions | q, k, v → float64 (3 copies), result → float32 | none |

Two conclusions drive everything below:

1. **The baseline is dominated by float64 arithmetic and by the float64
   conversions of Q, K, V**, not by the softmax.
2. The softmax is *memory bound*: max, subtract, exp and sum are four separate
   passes over a 16 MB array. Making it faster means making fewer passes, not
   making each pass cleverer.

---

## 1. float32 everywhere except where it breaks the answer

`baseline.py` promotes Q, K, V to float64, computes everything in float64 and
casts the result back to float32. The obvious move is to keep the entire
pipeline in float32. That gives **3.9×** (`variants/v2_inplace.py`) and it is
**wrong**.

`experiments/numerical_margin.py` runs seven adversarial families (uniform in
the declared box, saturating ±10, duplicated keys, keys differing by 1e‑4,
additive offsets near ±1e4, scale at the ±10 limit, and near-one-hot softmax)
and expresses every error in units of the allowed tolerance

```
|O - O_ref| <= 1e-4 + 1e-3 |O_ref|
```

With float32 end to end, **534 of 1 400 trials land outside the tolerance
(38 %), the worst by 490×**; on the plain uniform family alone it is 7 of 200
(3.5 %). `variants/v1_float32.py`, which keeps the baseline's structure and only
changes the dtype, already fails 381 of 1 400 (27 %) — so this is the dtype, not
the restructuring. Two independent causes were isolated:

**(a) the accumulation of `QK^T`.** A float32 dot product of length 64 over
values of magnitude 10 has an absolute error around 1e‑4 on the *scaled* logit.
That is enough to move probability mass between two nearly-tied keys. Isolated
by recomputing only the product in float64 while leaving everything else in
float32: the error collapses by a factor of ~10 (`experiments/scratch_diagnose.py`).

**(b) the *storage* of the logit.** Even with an exact product, storing
`S ≈ 1e4` in float32 gives a spacing of 1e‑3 (2^13 × 2^-24). The near-one-hot
family builds logits of 12 800 whose differences are ~0.16, so three quarters of
the difference survives — not enough. The fix is not a wider *store*, it is to
**subtract the row maximum before storing**: softmax only needs differences, and
after the subtraction the values are small.

The final rule is therefore:

> Keep the score matrix in float64 from the product until the row maximum has
> been subtracted, then convert to float32 once and stay there.

```python
scores = np.matmul(q64, k64t)          # float64 accumulate + float64 store
row_max = scores.max(axis=-1, keepdims=True)
np.copyto(row_max, 0.0, where=~np.isfinite(row_max))
np.subtract(scores, row_max, out=scores32, casting="unsafe")   # one fused pass
np.exp(scores32, out=scores32)
```

Everything after that point is float32: exp, the row sum, `P@V` and the final
division. `P@V` needs only ~1e‑6 absolute accuracy (its inputs are probabilities
bounded by 1), so float32 is comfortable there — confirmed by the same
diagnostic, where a float64 tail changed the error by less than 1 %.

**Price:** 2.55× instead of 3.9×. `results/ablation_*.json` contains both runs
on the same cases. The difference is the price of correctness, and it is the
single most important engineering decision in this project.

**Result:** worst error over 1 400 adversarial trials drops from 490× the
tolerance (float32 control) to **0.0089× the tolerance** — 111× of headroom, and
no failures in 1 400 trials.

---

## 2. Fold the scale into Q, not into the scores

```python
q64 = q.astype(np.float64)
if alpha != 1.0:
    q64 *= alpha
```

Scaling `Q` costs `B·H·Lq·D` multiplications; scaling the score tensor costs
`B·H·Lq·Lk`. For `Lk = 1024, D = 64` that is 16× less work, and strictly it is
*more* accurate: scaling before the product adds no rounding to the accumulated
sum, whereas scaling after rounds every one of the `Lq·Lk` scores a second time.

The copy is unavoidable (the inputs are read-only for the caller — the checker
verifies that no input array is modified), but it is on the small operand.

---

## 3. Masking by writing `-inf`, not by `np.where`

```python
blocked = ~np.broadcast_to(mask, scores.shape)      # view, then one bool array
np.copyto(scores, -np.inf, where=blocked)
```

`np.where(cond, scores, -inf)` allocates a *new* full-size score matrix and
copies. Writing into the buffer costs one pass and no allocation. The same
applies to the causal mask: a `(Lq, Lk)` comparison broadcast into `copyto`
instead of `np.where`.

Boolean masks are combined with the causal mask (logical OR) before a single
`copyto`, so applying both costs one pass and not two.

**Additive masks** are added with `np.add(scores, mask, out=scores)`. The
baseline validates them by materialising `np.isfinite(mask)` *and* the
compressed selection `mask[np.isfinite(mask)]` — for a `[1,1,1024,1024]` mask
those are megabytes each, more than the arithmetic they protect. Two reductions
(`max`, `min`) answer the same questions:

```python
maximum = mask.max(); minimum = mask.min()
if np.isnan(maximum) or np.isnan(minimum) or maximum > 1e4: raise ...
if minimum < -1e4 and not np.isneginf(minimum): raise ...
```

The rare `-inf` case falls back to the full check; the common case costs two
passes with no allocation. This alone moved the masked 1024 case from 17.9 ms to
6.8 ms in an early version.

`-inf` (rather than a large negative number) is deliberate: it makes a fully
masked row arithmetically distinguishable from a row of very small logits.

---

## 4. Softmax in place, normalise after `P@V`

```python
row_max = scores.max(axis=-1, keepdims=True)
np.copyto(row_max, 0.0, where=~np.isfinite(row_max))
np.subtract(scores, row_max, out=scores)
np.exp(scores, out=scores)
denominator = scores.sum(axis=-1, keepdims=True, dtype=np.float32)
result = np.matmul(scores, v)
np.divide(result, denominator, out=result, where=denominator != 0)
```

Three things are happening:

* every ufunc writes into the buffer it reads (`out=`), so the four softmax
  passes never allocate;
* `P@V` is computed on the *unnormalised* exponentials and the row is divided
  afterwards. Dividing a row of `P` by `s` and then multiplying by `V` is the
  same as multiplying by `V` and then dividing, but the division then touches
  `B·H·Lq·Dv` numbers instead of `B·H·Lq·Lk` — a factor of 16 fewer at
  `Lk = 1024, Dv = 64`, and it removes one full-size pass;
* the fully masked row: `row_max` is `-inf`, and `-inf - (-inf)` is NaN, so the
  `-inf` is replaced by 0 first. Every exponent becomes `exp(-inf) = 0`, the
  denominator is 0, the `where=` guard skips the division, and the row stays
  exactly zero — which is what the specification asks for. `variants/` and the
  correctness suite both contain fully masked rows, including a whole batch
  element that is masked.

This block is worth roughly a factor of 1.8 on its own
(`v1_float32` 2.15× → `v2_inplace` 3.86×).

---

## 5. Causal attention without the upper triangle

For a causal call, the score at `(i, j)` with `j > i` is `-inf`, contributes
`exp = 0`, and never reaches the output. Computing it is pure waste — about half
the work on a square call.

```python
for i0 in range(0, Lq, block):
    i1 = min(i0 + block, Lq)
    k1 = min(i1, Lk)                       # keys j >= i1 are blocked for every row
    block_scores = np.matmul(q64[:, :, i0:i1, :], k64t[..., :k1])
    if k1 > i0 + 1:                        # mask only where the diagonal is crossed
        np.copyto(block_scores, -np.inf, where=cols > rows)
    _finish(block_scores, v[:, :, :k1, :], out=out[:, :, i0:i1, :])
```

Two details matter:

* **both** products shrink, not just the softmax: the `QK^T` block is
  `(block × k1 × D)` and the `P@V` block is `(block × k1) @ (k1 × Dv)`;
* the mask is only needed for blocks that straddle the diagonal; a block
  entirely below it skips the mask. The bigger effect is that when `Lq < Lk`
  the keys past row `Lq-1` can never be attended at all: for 512×1024 the
  candidate computes only 31 % of the score matrix while the baseline computes
  100 %, which is where the 5.46× comes from.

Block size 128 was chosen by sweeping 16…1024 on the three causal performance
cases (`experiments/scratch_causal_block.py`); 64–256 are equivalent within
noise and 128 is the best compromise between wasted work in the diagonal block
and BLAS efficiency.

**Price:** no accuracy cost at the tolerance level. The result is
mathematically equivalent to masking the full matrix, because the skipped
entries contributed exactly zero; the two paths can differ in the last
float32 bit because the GEMM/`P·V` accumulation order changes. **Gain:** up to
1.28× on the largest causal case (`p_1024_causal`), about 2–3 % on the geomean,
and the mask allocation for a `1024²` matrix disappears.

---

## 6. Rejected optimisations (measured, then removed)

Reporting these matters as much as reporting the wins.

**Cache blocking of the softmax.** The score matrix (16 MB at `Lq=Lk=1024`) does
not fit in the 8 MB L3, so processing row blocks that do fit should reduce DRAM
traffic. Implemented and measured at block sizes 64/128/256/512, with the same
maths and only the loop structure changed
(`experiments/scratch_block_ab.py`):

| L | full matrix | best blocked | ratio |
|---|---|---|---|
| 512 | 6.68 ms | 7.15 ms (block 512) | 0.94× |
| 1024 | 27.0 ms | 31.3 ms (block 512) | 0.86× |
| 2048 | 109.5 ms | 108.5 ms (block 512) | 1.01× |

The hardware prefetcher already streams the array well, and splitting the GEMM
into `M=128` calls loses more in BLAS efficiency than it gains in locality. The
code keeps the simple full-matrix path.

**float32 accumulation of `QK^T`.** Faster (3.9× vs 2.55×) and wrong; see §1.

**float32 storage of the logits before the row maximum is removed.** Wrong for
the near-one-hot family; also §1. This one is easy to miss because it only
appears when `|logit|` is large *and* the interesting differences are small.

**Changing the thread count.** Measured at 1, 2, 4 and 8 threads: the *speedup
ratio* is essentially flat (3.6–3.8× before the precision guard, 2.4–2.6×
after), because both implementations call the same BLAS with the same limits.
Thread count changes the absolute time, not the ratio. Reporting it as flat is
more useful than picking the thread count that flatters the ratio.

**Dropping input validation.** `variants/v4_no_validation.py` exists to measure
it: within noise (±3 %), so validation stays on. The operator rejects exactly
what the baseline rejects.

---

## 7. Cost model and complexity

For one call with `B·H` independent heads:

| item | baseline | candidate |
|---|---|---|
| GEMM FLOPs | `4·B·H·Lq·Lk·D` (dgemm) | `4·B·H·Lq·Lk·D` (dgemm for QK, sgemm for PV) |
| causal GEMM FLOPs | same | ≈ half |
| peak extra memory | float64 copies of Q, K (×2 size), float64 scores, float64 probabilities, float64 output | float64 scores `8·B·H·Lq·Lk` + float32 copy `4·B·H·Lq·Lk` |
| full-size passes over the score matrix | ~8 (where, max, subtract, exp, divide, cast…) | 5 (max, fused subtract+cast, exp, sum, read for PV) |

At `Lq=Lk=1024, B·H=4`: peak extra memory is 48 MB instead of ~96 MB, and the
score matrix is touched five times instead of eight.

---

## 8. What is *not* claimed

* The implementation is NumPy only. It does not use multithreading of its own;
  all parallelism comes from BLAS, and therefore so does the scaling.
* The 1.49× on `64×64×64` is a real limit, not a measurement artefact: at that
  size the call is ~20 µs of NumPy dispatch and BLAS setup per batched GEMM
  (two batched GEMMs, eight head-level calls across four heads), which dwarfs
  the roughly 4 MFLOP of arithmetic. Both implementations pay it; the baseline
  pays more, but the difference is bounded.
* Run-to-run variation on this laptop is large (a full 12-case run moved between
  2.45× and 2.64× geomean on identical code). That is why the benchmark is
  paired and alternating rather than two separate runs.
