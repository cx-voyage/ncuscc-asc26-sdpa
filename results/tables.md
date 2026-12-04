Table: primary benchmark (median of 5 paired repetitions, threads = 4)

| case | Lq x Lk | D | mask | baseline ms | candidate ms | speedup | err/limit |
|---|---|---|---|---|---|---|---|
| p_64 | 64 x 64 | 64 | none | 0.454 | 0.304 | 1.49x | 0.0042 |
| p_256 | 256 x 256 | 64 | none | 5.337 | 2.729 | 1.96x | 0.0078 |
| p_512 | 512 x 512 | 64 | none | 18.519 | 7.790 | 2.38x | 0.0097 |
| p_1024 | 1024 x 1024 | 64 | none | 67.935 | 26.989 | 2.52x | 0.0162 |
| p_256_causal | 256 x 256 | 64 | causal | 5.538 | 2.817 | 1.97x | 0.0078 |
| p_512_causal | 512 x 512 | 64 | causal | 20.111 | 7.054 | 2.85x | 0.0091 |
| p_1024_causal | 1024 x 1024 | 64 | causal | 71.120 | 21.917 | 3.24x | 0.0143 |
| p_512x1024_causal | 512 x 1024 | 64 | causal | 39.995 | 7.332 | 5.46x | 0.0169 |
| p_256_boolmask | 256 x 256 | 32 | bool | 5.026 | 2.595 | 1.94x | 0.0070 |
| p_1024_floatmask | 1024 x 1024 | 64 | float | 27.043 | 8.452 | 3.20x | 0.0136 |
| p_b2_h4_512 | 512 x 512 | 64 | none | 36.567 | 14.791 | 2.47x | 0.0113 |
| p_d32_1024 | 1024 x 1024 | 32 | none | 63.881 | 24.540 | 2.60x | 0.0169 |
| **geomean** | | | | | | **2.53x** | |

Table: single-thread benchmark (median of 5 paired repetitions, threads = 1)

| case | Lq x Lk | D | mask | baseline ms | candidate ms | speedup | err/limit |
|---|---|---|---|---|---|---|---|
| p_64 | 64 x 64 | 64 | none | 0.444 | 0.359 | 1.24x | 0.0042 |
| p_256 | 256 x 256 | 64 | none | 5.714 | 2.665 | 2.14x | 0.0078 |
| p_512 | 512 x 512 | 64 | none | 22.044 | 9.646 | 2.29x | 0.0097 |
| p_1024 | 1024 x 1024 | 64 | none | 80.605 | 36.169 | 2.23x | 0.0162 |
| p_256_causal | 256 x 256 | 64 | causal | 5.759 | 2.511 | 2.29x | 0.0078 |
| p_512_causal | 512 x 512 | 64 | causal | 22.784 | 7.039 | 3.24x | 0.0091 |
| p_1024_causal | 1024 x 1024 | 64 | causal | 85.985 | 24.268 | 3.54x | 0.0143 |
| p_512x1024_causal | 512 x 1024 | 64 | causal | 43.753 | 9.175 | 4.77x | 0.0169 |
| p_256_boolmask | 256 x 256 | 32 | bool | 6.514 | 2.666 | 2.44x | 0.0070 |
| p_1024_floatmask | 1024 x 1024 | 64 | float | 30.107 | 10.589 | 2.84x | 0.0136 |
| p_b2_h4_512 | 512 x 512 | 64 | none | 41.778 | 19.391 | 2.15x | 0.0113 |
| p_d32_1024 | 1024 x 1024 | 32 | none | 70.329 | 29.076 | 2.42x | 0.0169 |
| **geomean** | | | | | | **2.51x** | |

Table: correctness suite, 35 cases, worst error 0.0055 of the allowed tolerance, result: all pass

Table: run-to-run stability of the same binary and the same protocol

| run | geomean | min | max | p_1024 baseline ms | p_1024 candidate ms |
|---|---|---|---|---|---|
| run1 | 2.53x | 1.49x | 5.46x | 67.93 | 26.99 |
| run2 | 2.56x | 1.29x | 5.27x | 71.80 | 28.00 |
| run3 | 2.49x | 1.27x | 4.92x | 68.04 | 26.14 |

Table: controlled ablation, candidate time in ms, each variant measured in its own paired run

| case | v1 | v2 | v3 | cand | cand-noval |
|---|---|---|---|---|---|
| p_64 | 0.285 | 0.211 | 0.313 | 0.366 | 0.288 |
| p_256 | 2.558 | 1.531 | 2.756 | 2.455 | 3.100 |
| p_512 | 9.470 | 4.133 | 8.144 | 8.274 | 7.986 |
| p_1024 | 31.452 | 17.556 | 26.995 | 27.476 | 27.082 |
| p_256_causal | 3.117 | 1.699 | 2.687 | 2.905 | 2.903 |
| p_512_causal | 9.812 | 5.343 | 8.616 | 8.299 | 7.617 |
| p_1024_causal | 36.727 | 20.718 | 30.062 | 23.557 | 22.615 |
| p_512x1024_causal | 21.970 | 9.863 | 8.757 | 8.640 | 7.898 |
| p_256_boolmask | 2.717 | 1.937 | 2.713 | 2.820 | 2.561 |
| p_1024_floatmask | 9.670 | 4.313 | 8.945 | 8.952 | 9.031 |
| p_b2_h4_512 | 17.990 | 9.518 | 15.340 | 15.426 | 15.233 |
| p_d32_1024 | 31.780 | 15.189 | 25.227 | 24.295 | 23.941 |

| variant | geomean vs baseline |
|---|---|
| v1 float32 only (control, fails numerics) | 2.15x |
| v2 + in-place/fused (control, fails numerics) | 3.86x |
| v3 + float64 score matrix, no causal block | 2.42x |
| candidate = v3 + causal blocking | 2.48x |
| candidate without input validation | 2.55x |

Table: worst error in units of the allowed tolerance, 1400 trials per implementation

| family | candidate worst | baseline worst | v1_float32 worst | v2_inplace worst |
|---|---|---|---|---|
| uniform | 0.0057 | 0.0000 | 1.6030 (6 fail) | 1.5997 (7 fail) |
| saturating | 0.0053 | 0.0000 | 0.0053 | 1.5259 (4 fail) |
| ties | 0.0046 | 0.0001 | 0.6657 | 0.7670 |
| near_ties | 0.0064 | 0.0000 | 4.8949 (94 fail) | 3.6538 (94 fail) |
| big_mask | 0.0089 | 0.0000 | 1.7855 (15 fail) | 26.9201 (168 fail) |
| big_scale | 0.0032 | 0.0000 | 54.7282 (69 fail) | 67.5204 (64 fail) |
| one_hot | 0.0060 | 0.0000 | 490.2917 (197 fail) | 490.2916 (197 fail) |

| implementation | worst ratio | failures |
|---|---|---|
| candidate | 0.0089 (big_mask) | 0/1400 |
| baseline | 0.0001 (ties) | 0/1400 |
| v1_float32 | 490.2917 (one_hot) | 381/1400 |
| v2_inplace | 490.2916 (one_hot) | 534/1400 |
