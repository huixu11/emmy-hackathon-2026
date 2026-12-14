# Per-problem timings

ptxc's kernel times against Emmy's own CUDA for the same problems, on the hackathon's GPU runner (RTX 5090), as submitted. What changed since, measured on an L40S, is in the last two sections: [After the hackathon](#after-the-hackathon-an-nvidia-l40s) (lane sharing, December 2026) and [Head to head with the winning compilers](#head-to-head-with-the-winning-compilers-an-nvidia-l40s), which is the repository as it is now. A ratio below 1 means ptxc is faster; "faster" and "slower" mean by more than 3%, about the run-to-run noise.

| set | problems | geometric mean, ours / reference | faster | within 3% | slower |
|---|---|---|---|---|---|
| pointwise | 49 (47 with a reference) | 0.98× | 2 | 45 | 0 |
| reductions | 23 | 0.94× | 6 | 17 | 0 |
| matmul | 23 | 0.94× | 4 | 19 | 0 |
| fused | 22 | 0.88× | 7 | 15 | 0 |
| attention | 32 | 0.54× | 29 | 3 | 0 |
| data types | 19 (16 with a reference) | 1.00× | 0 | 16 | 0 |
| f16 matmul on tensor cores | 9 | 1.00× | 0 | 9 | 0 |
| f16 attention on tensor cores | 9 | 0.79× | 4 | 5 | 0 |
| the open problems in f16, f64 and i32 | 39 (36 with a reference) | 0.91× | 9 | 27 | 0 |
| attention and reductions in f16 and f64 | 98 (95 with a reference) | 0.78× | 57 | 38 | 0 |
| ops no other problem uses | 24 | 1.00× | 0 | 24 | 0 |
| **all f32** (the five categories) | 149 (147 with a reference) | 0.84× | 48 | 99 | 0 |
| **all** | 347 (336 with a reference) | 0.85× | 118 | 218 | 0 |

The rows do not overlap: the 347 are the 149 f32 problems of the five categories plus 198 in other data types, on tensor cores or in the ops batch, and all 347 pass. The 23 bf16 and bool problems in `tests/problems_packed` pass too, but the runner cannot time them. The figures in brackets count the problems with a reference time: the reference itself fails 11 (see their rows). None is more than 3% slower than the reference.

The tables below list each set's problems from the slowest relative to the reference to the fastest.

## Pointwise (49 problems, 0.98×)

Every pointwise kernel takes about 3 µs, mostly launch time, and kernels this short jump by 0.5 µs now and then: `x_p_outer_bcast` (and `x_m_bmm_bcast`, among the matmuls) once read 1.18× and 1.16×, and 1.01× here. Where the work shows, the `pow` rows gain: `z_p_pow_frac_big` and `z_p_cube_big` (2^18 elements) take 3.1 and 3.0 µs against 4.7 µs.

| problem | ours (µs) | reference (µs) | ours / reference |
|---|---|---|---|
| `p00_scalar_add` | 3.01 | 2.98 | 1.01× |
| `x_p_outer_bcast` | 3.01 | 2.98 | 1.01× |
| `v_p_rsqrt` | 3.04 | 3.01 | 1.01× |
| `w_p_two_out_like` | 3.04 | 3.01 | 1.01× |
| `x_p_tanh_tails` | 3.04 | 3.01 | 1.01× |
| `x_p_mish` | 3.10 | 3.07 | 1.01× |
| `v_p_gelu_tanh` | 3.23 | 3.20 | 1.01× |
| `p02_scale_shift` | 3.04 | 3.04 | 1.00× |
| `p03_relu_mul` | 3.01 | 3.01 | 1.00× |
| `v_p_bcast_col` | 3.01 | 3.01 | 1.00× |
| `v_p_bcast_row` | 3.07 | 3.07 | 1.00× |
| `v_p_clamp` | 3.04 | 3.04 | 1.00× |
| `v_p_div_abs` | 3.07 | 3.07 | 1.00× |
| `v_p_exp` | 2.98 | 2.98 | 1.00× |
| `v_p_gelu` | 3.14 | 3.14 | 1.00× |
| `v_p_max2` | 3.01 | 3.01 | 1.00× |
| `v_p_sigmoid` | 3.01 | 3.01 | 1.00× |
| `v_p_silu` | 3.01 | 3.01 | 1.00× |
| `v_p_sqrt_abs` | 2.98 | 2.98 | 1.00× |
| `w_p_3d` | 3.01 | 3.01 | 1.00× |
| `w_p_chain` | 3.07 | 3.07 | 1.00× |
| `x_p_cos` | 3.01 | 3.01 | 1.00× |
| `x_p_div_const` | 3.01 | 3.01 | 1.00× |
| `x_p_gauss` | 2.98 | 2.98 | 1.00× |
| `x_p_pow_frac` | 3.01 | 3.01 | 1.00× |
| `x_p_sigmoid_tails` | 3.01 | 3.01 | 1.00× |
| `x_p_sin` | 2.98 | 2.98 | 1.00× |
| `x_p_sincos` | 3.01 | 3.01 | 1.00× |
| `x_p_softsign` | 3.01 | 3.01 | 1.00× |
| `z_p_pow2` | 2.98 | 2.98 | 1.00× |
| `z_p_pow_neg2` | 3.04 | 3.04 | 1.00× |
| `z_p_sqrt_big` | 2.98 | 2.98 | 1.00× |
| `x_p_hardswish` | 3.20 | 3.22 | 1.00× |
| `x_p_elu` | 3.06 | 3.07 | 0.99× |
| `x_p_masked_fill` | 3.04 | 3.06 | 0.99× |
| `v_p_add_odd` | 2.99 | 3.01 | 0.99× |
| `v_p_softplus` | 3.07 | 3.10 | 0.99× |
| `v_p_where` | 3.04 | 3.07 | 0.99× |
| `x_p_recip` | 3.04 | 3.07 | 0.99× |
| `x_p_sin_wide` | 3.04 | 3.07 | 0.99× |
| `v_p_pow3` | 3.01 | 3.04 | 0.99× |
| `p01_vector_add` | 2.98 | 3.01 | 0.99× |
| `x_p_scalar_bcast` | 2.98 | 3.01 | 0.99× |
| `z_p_rsqrt_pow` | 2.98 | 3.01 | 0.99× |
| `v_p_tanh` | 3.01 | 3.07 | 0.98× |
| `z_p_pow_frac_big` | 3.10 | 4.74 | 0.66× |
| `z_p_cube_big` | 3.04 | 4.74 | 0.64× |
| `v_p_log` | 3.01 | — | no reference: NVRTC rejects its reference source |
| `x_p_fma_5000` | 3.04 | — | no reference time: the reference fails the check (nvcc fuses x*y+z) |

## Reductions (23 problems, 0.94×)

| problem | ours (µs) | reference (µs) | ours / reference |
|---|---|---|---|
| `x_r_rows_odd` | 3.01 | 2.98 | 1.01× |
| `w_r_amax_rows` | 2.99 | 2.98 | 1.01× |
| `w_r_rows_unpinned` | 2.99 | 2.98 | 1.01× |
| `r01_array_sum` | 2.98 | 2.98 | 1.00× |
| `r04_row_sum` | 3.01 | 3.01 | 1.00× |
| `v_r_colsum` | 3.01 | 3.01 | 1.00× |
| `v_r_mean_rows` | 4.70 | 4.70 | 1.00× |
| `v_r_sum_odd` | 4.70 | 4.70 | 1.00× |
| `x_r_l1` | 4.70 | 4.70 | 1.00× |
| `x_r_last_3d` | 3.23 | 3.23 | 1.00× |
| `x_r_mid_axis` | 3.01 | 3.01 | 1.00× |
| `x_r_rowmax_narrow` | 2.98 | 2.98 | 1.00× |
| `r03_mean` | 6.75 | 6.78 | 1.00× |
| `x_r_big_unpinned` | 6.53 | 6.56 | 1.00× |
| `x_r_keepdim` | 3.25 | 3.26 | 1.00× |
| `w_r_sum_unpinned` | 3.23 | 3.25 | 1.00× |
| `v_r_sumsq` | 2.94 | 2.99 | 0.98× |
| `x_r_mean_cols` | 3.30 | 3.42 | 0.96× |
| `x_r_sumexp` | 2.98 | 3.10 | 0.96× |
| `r02_big_sum` | 8.80 | 10.77 | 0.82× |
| `x_r_cumsum` | 4.74 | 6.78 | 0.70× |
| `z_r_pow_mean` | 3.23 | 4.74 | 0.68× |
| `v_r_rowmax_wide` | 2.98 | 4.70 | 0.63× |

## Matmul (23 problems, 0.94×)

| problem | ours (µs) | reference (µs) | ours / reference |
|---|---|---|---|
| `x_m_bmm_bcast` | 3.14 | 3.10 | 1.01× |
| `v_m_256x128x256` | 7.07 | 7.04 | 1.00× |
| `v_m_tall` | 7.10 | 7.07 | 1.00× |
| `v_m_deepk` | 11.20 | 11.17 | 1.00× |
| `v_m_64` | 3.14 | 3.14 | 1.00× |
| `v_m_bias_relu` | 4.74 | 4.74 | 1.00× |
| `v_m_odd` | 4.74 | 4.74 | 1.00× |
| `w_m_bmm` | 5.06 | 5.06 | 1.00× |
| `w_m_linear` | 4.74 | 4.74 | 1.00× |
| `x_m_8` | 3.30 | 3.30 | 1.00× |
| `x_m_bt` | 4.99 | 4.99 | 1.00× |
| `x_m_linear` | 3.01 | 3.01 | 1.00× |
| `x_m_residual` | 4.70 | 4.70 | 1.00× |
| `x_m_splitk` | 4.83 | 4.83 | 1.00× |
| `x_m_vecmat` | 3.01 | 3.01 | 1.00× |
| `x_m_100x50x70` | 9.09 | 9.12 | 1.00× |
| `x_m_scaled` | 3.17 | 3.20 | 0.99× |
| `x_m_einsum` | 3.04 | 3.07 | 0.99× |
| `x_m_wide` | 7.04 | 7.14 | 0.99× |
| `m01_matmul_512` | 15.04 | 15.57 | 0.97× |
| `m02_matmul_rect` | 4.72 | 4.94 | 0.95× |
| `w_m_skinny` | 45.70 | 60.03 | 0.76× |
| `x_m_linear_bias` | 12.90 | 37.50 | 0.34× |

## Fused (22 problems, 0.88×)

| problem | ours (µs) | reference (µs) | ours / reference |
|---|---|---|---|
| `f03_l2norm` | 3.01 | 2.98 | 1.01× |
| `x_f_div_absmax` | 3.01 | 2.98 | 1.01× |
| `x_f_softmax_100` | 3.01 | 2.98 | 1.01× |
| `v_f_center` | 3.01 | 3.01 | 1.00× |
| `w_f_softmax_dim0` | 10.91 | 10.91 | 1.00× |
| `w_f_swiglu` | 8.83 | 8.83 | 1.00× |
| `x_f_colnorm` | 6.78 | 6.78 | 1.00× |
| `x_f_layernorm_200` | 4.74 | 4.74 | 1.00× |
| `x_f_rmsnorm_1000` | 4.74 | 4.74 | 1.00× |
| `x_f_silu_dot` | 3.26 | 3.26 | 1.00× |
| `z_f_l2_pow` | 3.04 | 3.04 | 1.00× |
| `z_f_rmsnorm_pow` | 3.10 | 3.10 | 1.00× |
| `f02_row_softmax` | 2.98 | 3.01 | 0.99× |
| `x_f_div_sum` | 2.98 | 3.01 | 0.99× |
| `x_f_softmax_3d` | 2.98 | 3.01 | 0.99× |
| `v_f_layernorm` | 4.74 | 6.78 | 0.70× |
| `w_f_layernorm_affine` | 4.74 | 6.82 | 0.69× |
| `f01_rmsnorm` | 3.26 | 4.75 | 0.69× |
| `v_f_rmsnorm_w` | 3.17 | 4.75 | 0.67× |
| `w_f_softmax_temp` | 3.10 | 4.74 | 0.66× |
| `w_f_gelu_mlp` | 10.88 | 17.02 | 0.64× |
| `v_f_softmax_wide` | 3.01 | 4.74 | 0.64× |

## Attention (32 problems, 0.54×)

The `y_a_*` names give q rows × d × keys × v columns; the `y_s_*` names give SDPA's batch × heads × sequence × d. Emmy keeps a running max and sum for every output column a thread owns, though one row's copies always hold the same value; ptxc proves that and computes each once, half the exps in most of these kernels (`v_a_rect`: 58.0 → 33.4 µs, `y_s_1x1x256x64`: 111.3 → 78.5 µs). Kernels with few blocks (`v_a_rect` runs 4 blocks of 256 threads) are bound by the latency of each key's trip, so ptxas's schedule of that trip moves them by tens of percent.

| problem | ours (µs) | reference (µs) | ours / reference |
|---|---|---|---|
| `y_a_64x32x16x32` | 4.70 | 4.70 | 1.00× |
| `a02_attention_128` | 29.31 | 29.33 | 1.00× |
| `v_a_256x16` | 8.80 | 8.83 | 1.00× |
| `y_s_2x2x64x32` | 64.13 | 80.51 | 0.80× |
| `x_a_causal` | 21.09 | 27.26 | 0.77× |
| `x_a_48x80x40` | 6.82 | 8.83 | 0.77× |
| `x_a_long_kv` | 982.32 | 1279.34 | 0.77× |
| `y_s_1x2x48x64` | 19.07 | 25.22 | 0.76× |
| `x_a_sdpa_b2h4` | 10.88 | 14.96 | 0.73× |
| `y_a_32x128x256x64` | 19.07 | 27.26 | 0.70× |
| `y_s_1x8x64x32` | 19.07 | 27.26 | 0.70× |
| `x_a_16` | 4.70 | 6.75 | 0.70× |
| `y_a_96x64x96x48` | 41.30 | 60.03 | 0.69× |
| `y_a_128x64x128x64` | 51.84 | 76.45 | 0.68× |
| `y_a_256x32x256x32` | 57.95 | 86.66 | 0.67× |
| `y_a_64x64x32x64` | 10.85 | 17.02 | 0.64× |
| `a01_attention` | 41.60 | 74.34 | 0.56× |
| `v_a_32x64` | 12.93 | 23.17 | 0.56× |
| `v_a_rect` | 33.38 | 60.77 | 0.55× |
| `w_a_512x64` | 170.62 | 354.88 | 0.48× |
| `y_a_48x32x48x32` | 8.82 | 19.04 | 0.46× |
| `y_a_16x64x512x64` | 193.14 | 434.78 | 0.44× |
| `w_a_sdpa` | 21.12 | 49.79 | 0.42× |
| `y_a_32x64x64x64` | 27.20 | 66.14 | 0.41× |
| `y_a_64x64x256x64` | 96.86 | 246.91 | 0.39× |
| `y_s_2x4x16x64` | 6.82 | 19.07 | 0.36× |
| `y_s_1x4x128x64` | 41.52 | 117.38 | 0.35× |
| `y_s_4x2x32x64` | 12.93 | 39.55 | 0.33× |
| `y_s_2x2x32x64` | 10.88 | 35.46 | 0.31× |
| `y_s_1x1x256x64` | 78.45 | 277.01 | 0.28× |
| `x_a_cross` | 27.26 | 109.18 | 0.25× |
| `y_s_2x2x32x32` | 94.61 | 487.33 | 0.19× |

## Data types other than f32 (19 problems, 1.00×)

f16, f64, i32 and i64 pointwise ops, conversions, reductions, an f16 softmax and layer norm (bf16 and bool problems are in `tests/problems_packed`, which run one launch each, untimed). Three have no reference time, because the reference does not pass: NVRTC rejects its f16 layer norm, and for integer `//` and `%` it uses C's division, which truncates toward zero, while torch rounds toward minus infinity (the inputs include negative integers).

| problem | ours (µs) | reference (µs) | ours / reference |
|---|---|---|---|
| `d_p_f16_exp` | 2.98 | 2.94 | 1.01× |
| `d_p_f32_to_f16` | 2.98 | 2.94 | 1.01× |
| `d_p_i64_add` | 3.04 | 3.01 | 1.01× |
| `d_r_f64_sum` | 3.04 | 3.01 | 1.01× |
| `d_p_f16_fma` | 3.07 | 3.07 | 1.00× |
| `d_p_f16_sigmoid` | 2.98 | 2.98 | 1.00× |
| `d_p_f16_to_f32` | 3.01 | 3.01 | 1.00× |
| `d_p_f64_sqrt` | 4.77 | 4.77 | 1.00× |
| `d_p_f64_tanh` | 4.77 | 4.77 | 1.00× |
| `d_p_i32_to_f32` | 3.01 | 3.01 | 1.00× |
| `d_r_f16_sum` | 2.98 | 2.98 | 1.00× |
| `d_r_i32_sum` | 2.98 | 2.98 | 1.00× |
| `d_p_f64_mul` | 4.75 | 4.77 | 1.00× |
| `d_p_i32_arith` | 3.06 | 3.07 | 0.99× |
| `d_f_f16_softmax` | 2.98 | 3.01 | 0.99× |
| `d_r_f16_amax` | 2.98 | 3.01 | 0.99× |
| `d_f_f16_layernorm` | 4.70 | — | no reference: NVRTC rejects its reference source |
| `d_p_i32_floordiv` | 3.01 | — | no reference time: the reference fails the check (it truncates toward zero) |
| `d_p_i32_mod` | 3.01 | — | no reference time: the reference fails the check (C's % keeps the sign of x) |

## f16 matmul on tensor cores (9 problems, 1.00×)

`mma.sync` m16n8k16 with `ldmatrix` from swizzled shared tiles, or fragments read straight from global memory for the small and odd shapes. Both compilers issue the same tensor-core instructions here, so the times match.

| problem | ours (µs) | reference (µs) | ours / reference |
|---|---|---|---|
| `t_m_f16_512x512x512` | 3.04 | 3.01 | 1.01× |
| `t_m_f16_128x128x128` | 2.98 | 2.98 | 1.00× |
| `t_m_f16_96x80x112` | 2.98 | 2.98 | 1.00× |
| `t_m_f16_bmm` | 3.01 | 3.01 | 1.00× |
| `t_m_f16_linear` | 4.74 | 4.74 | 1.00× |
| `t_m_f16_relu` | 3.04 | 3.04 | 1.00× |
| `t_m_f16_256x256x256` | 6.78 | 6.82 | 1.00× |
| `t_m_f16_100x70x50` | 6.75 | 6.78 | 1.00× |
| `t_m_f16_64x64x64` | 2.94 | 2.96 | 0.99× |

## f16 attention on tensor cores (9 problems, 0.79×)

q @ k.T and p @ v on `mma.sync`, the online softmax between them on the C fragments. `t_s_f16_mask_*` (an additive `attn_mask`) is scheduled by emmy on the scalar path instead; `t_s_f16_causal_1x1x64x32` gains from keeping its key-chunk loop rolled. The q operand is read from global memory as 32-bit words, two f16 values each, so ptxas issues all its loads before the first wait on the k tile; with 16-bit loads it had put some behind it (`c_f16_x_a_sdpa_b2h4`, among the f16 attention problems below: 4.70 → 3.23 µs).

| problem | ours (µs) | reference (µs) | ours / reference |
|---|---|---|---|
| `t_s_f16_1x1x256x64` | 8.83 | 8.83 | 1.00× |
| `t_s_f16_causal_1x2x128x64` | 8.80 | 8.80 | 1.00× |
| `t_s_f16_1x2x64x64` | 12.93 | 12.96 | 1.00× |
| `t_s_f16_2x4x128x64` | 10.88 | 10.91 | 1.00× |
| `t_s_f16_1x2x64x32` | 4.72 | 4.74 | 1.00× |
| `t_s_f16_scale_1x2x128x64` | 31.36 | 37.50 | 0.84× |
| `t_s_f16_manual_2x128x64` | 4.80 | 6.72 | 0.71× |
| `t_s_f16_causal_1x1x64x32` | 4.74 | 6.82 | 0.69× |
| `t_s_f16_mask_1x2x64x64` | 98.94 | 341.38 | 0.29× |

## The open problems in f16, f64 and i32 (39 problems, 0.91×)

The 15 open problems again, with every input in f16, f64 or i32 (`tests/expressions_cross.py`; the bf16 ones are in `tests/problems_packed`, untimed). f64 values are computed in f32 here, as the reference's CUDA computes them (the default; see the next table for `--exact-f64`). Three have no reference time: NVRTC rejects their f16 reference sources.

| problem | ours (µs) | reference (µs) | ours / reference |
|---|---|---|---|
| `c_f64_p01_vector_add` | 3.04 | 2.98 | 1.02× |
| `c_f16_r01_array_sum` | 2.98 | 2.94 | 1.01× |
| `c_f16_r04_row_sum` | 2.98 | 2.94 | 1.01× |
| `c_f16_m01_matmul_512` | 3.01 | 2.98 | 1.01× |
| `c_i32_p02_scale_shift` | 3.04 | 3.01 | 1.01× |
| `c_f64_p03_relu_mul` | 4.78 | 4.77 | 1.00× |
| `c_i32_m01_matmul_512` | 21.41 | 21.34 | 1.00× |
| `c_f16_a01_attention` | 6.78 | 6.78 | 1.00× |
| `c_f16_m02_matmul_rect` | 4.77 | 4.77 | 1.00× |
| `c_f16_p00_scalar_add` | 2.98 | 2.98 | 1.00× |
| `c_f16_p01_vector_add` | 2.98 | 2.98 | 1.00× |
| `c_f64_m02_matmul_rect` | 9.18 | 9.18 | 1.00× |
| `c_f64_p00_scalar_add` | 3.01 | 3.01 | 1.00× |
| `c_f64_r01_array_sum` | 3.01 | 3.01 | 1.00× |
| `c_i32_p00_scalar_add` | 2.98 | 2.98 | 1.00× |
| `c_i32_p01_vector_add` | 2.98 | 2.98 | 1.00× |
| `c_i32_p03_relu_mul` | 2.98 | 2.98 | 1.00× |
| `c_i32_r01_array_sum` | 2.98 | 2.98 | 1.00× |
| `c_i32_r04_row_sum` | 2.94 | 2.94 | 1.00× |
| `c_f16_r03_mean` | 6.78 | 6.82 | 1.00× |
| `c_f16_p02_scale_shift` | 3.01 | 3.02 | 0.99× |
| `c_i32_r02_big_sum` | 8.83 | 8.88 | 0.99× |
| `c_i32_m02_matmul_rect` | 5.15 | 5.18 | 0.99× |
| `c_f64_p02_scale_shift` | 4.74 | 4.77 | 0.99× |
| `c_f16_r02_big_sum` | 8.83 | 8.90 | 0.99× |
| `c_f64_r04_row_sum` | 3.01 | 3.04 | 0.99× |
| `c_f16_f02_row_softmax` | 2.94 | 2.98 | 0.99× |
| `c_f64_r03_mean` | 12.90 | 15.01 | 0.86× |
| `c_f16_a02_attention_128` | 10.88 | 12.93 | 0.84× |
| `c_f64_r02_big_sum` | 21.12 | 25.28 | 0.84× |
| `c_f64_f01_rmsnorm` | 4.75 | 6.82 | 0.70× |
| `c_f64_a02_attention_128` | 620.98 | 907.74 | 0.68× |
| `c_f64_f03_l2norm` | 3.17 | 4.77 | 0.66× |
| `c_f64_f02_row_softmax` | 3.04 | 4.61 | 0.66× |
| `c_f64_a01_attention` | 869.70 | 1673.89 | 0.52× |
| `c_f64_m01_matmul_512` | 135.81 | 320.03 | 0.42× |
| `c_f16_f01_rmsnorm` | 3.26 | — | no reference: NVRTC rejects its reference source |
| `c_f16_f03_l2norm` | 2.93 | — | no reference: NVRTC rejects its reference source |
| `c_f16_p03_relu_mul` | 2.98 | — | no reference: NVRTC rejects its reference source |

## Attention and reductions in f16 and f64 (98 problems, 0.78×)

The 49 attention and reduction problems above, with every input in f16 or f64. In f16, attention takes 0.85× the reference's time and reductions 0.91×. In f64, which ptxc computes in f32 by default, as the reference's CUDA does (it declares every f64 value `float`): attention 0.60×, reductions 0.92×. The reference is bound there by converting each f64 element to f32 whenever it loads it, which the f64 unit does at 1/64 of the f32 rate; ptxc rounds three reads in five in integer instructions instead (to the same bits), so the f64 unit and the integer ALUs convert side by side (DESIGN.md, Data types). With `--exact-f64`, ptxc computes in f64 what the IR declares f64, which the RTX 5090 runs at 1/64 of the f32 rate: attention then takes 1.71×, reductions 0.97×, for the same accuracy in the end, which emmy's f32 accumulators limit (the median error of the 30 attention kernels is 4.2e-7 both ways). Three f16 means have no reference time: NVRTC rejects their reference sources.

| problem | ours (µs) | reference (µs) | ours / reference |
|---|---|---|---|
| `c_f16_x_r_rows_odd` | 2.98 | 2.94 | 1.01× |
| `c_f64_v_r_colsum` | 3.01 | 2.98 | 1.01× |
| `c_f64_x_r_keepdim` | 3.26 | 3.23 | 1.01× |
| `c_f16_x_r_l1` | 4.77 | 4.74 | 1.01× |
| `c_f64_v_r_mean_rows` | 4.77 | 4.74 | 1.01× |
| `c_f64_v_r_sumsq` | 4.77 | 4.74 | 1.01× |
| `c_f16_y_s_1x8x64x32` | 2.98 | 2.96 | 1.01× |
| `c_f64_y_a_32x128x256x64` | 37393.70 | 37372.24 | 1.00× |
| `c_f16_v_a_32x64` | 4.74 | 4.74 | 1.00× |
| `c_f16_v_r_colsum` | 2.98 | 2.98 | 1.00× |
| `c_f16_w_r_rows_unpinned` | 2.94 | 2.94 | 1.00× |
| `c_f16_w_r_sum_unpinned` | 8.83 | 8.83 | 1.00× |
| `c_f16_x_r_keepdim` | 2.94 | 2.94 | 1.00× |
| `c_f16_x_r_last_3d` | 2.94 | 2.94 | 1.00× |
| `c_f16_x_r_mid_axis` | 2.94 | 2.94 | 1.00× |
| `c_f16_x_r_rowmax_narrow` | 2.94 | 2.94 | 1.00× |
| `c_f16_y_a_64x32x16x32` | 4.70 | 4.70 | 1.00× |
| `c_f16_y_s_1x1x256x64` | 8.83 | 8.83 | 1.00× |
| `c_f16_y_s_1x2x48x64` | 6.78 | 6.78 | 1.00× |
| `c_f16_y_s_2x2x32x64` | 4.74 | 4.74 | 1.00× |
| `c_f16_y_s_2x2x64x32` | 8.83 | 8.83 | 1.00× |
| `c_f16_y_s_4x2x32x64` | 10.94 | 10.94 | 1.00× |
| `c_f64_v_r_rowmax_wide` | 4.77 | 4.77 | 1.00× |
| `c_f64_v_r_sum_odd` | 4.77 | 4.77 | 1.00× |
| `c_f64_x_r_mid_axis` | 3.01 | 3.01 | 1.00× |
| `c_f64_x_r_rowmax_narrow` | 3.01 | 3.01 | 1.00× |
| `c_f16_y_s_1x4x128x64` | 6.78 | 6.80 | 1.00× |
| `c_f16_w_a_sdpa` | 4.72 | 4.74 | 1.00× |
| `c_f16_y_a_128x64x128x64` | 8.83 | 8.86 | 1.00× |
| `c_f16_x_a_causal` | 6.78 | 6.82 | 1.00× |
| `c_f64_x_r_rows_odd` | 3.01 | 3.02 | 0.99× |
| `c_f16_v_r_sum_odd` | 4.70 | 4.74 | 0.99× |
| `c_f16_v_a_rect` | 8.77 | 8.83 | 0.99× |
| `c_f64_w_r_amax_rows` | 3.01 | 3.04 | 0.99× |
| `c_f64_x_r_last_3d` | 3.01 | 3.04 | 0.99× |
| `c_f16_v_r_sumsq` | 2.94 | 2.98 | 0.99× |
| `c_f16_w_r_amax_rows` | 2.94 | 2.98 | 0.99× |
| `c_f64_x_r_sumexp` | 4.74 | 4.83 | 0.98× |
| `c_f64_x_r_mean_cols` | 3.30 | 3.42 | 0.96× |
| `c_f16_y_s_2x2x32x32` | 4.50 | 4.74 | 0.95× |
| `c_f64_y_a_128x64x128x64` | 4784.38 | 5161.57 | 0.93× |
| `c_f64_z_r_pow_mean` | 4.30 | 4.77 | 0.90× |
| `c_f16_y_a_256x32x256x32` | 19.04 | 21.12 | 0.90× |
| `c_f64_w_a_sdpa` | 178.82 | 201.34 | 0.89× |
| `c_f64_y_a_64x64x256x64` | 6160.67 | 7087.36 | 0.87× |
| `c_f16_x_a_cross` | 7.62 | 8.80 | 0.87× |
| `c_f16_y_a_32x128x256x64` | 25.22 | 29.31 | 0.86× |
| `c_f64_w_r_sum_unpinned` | 21.15 | 25.28 | 0.84× |
| `c_f64_x_r_big_unpinned` | 295.46 | 356.86 | 0.83× |
| `c_f16_y_a_96x64x96x48` | 8.83 | 10.88 | 0.81× |
| `c_f16_x_r_big_unpinned` | 76.45 | 94.85 | 0.81× |
| `c_f16_w_a_512x64` | 58.21 | 72.32 | 0.80× |
| `c_f64_x_a_sdpa_b2h4` | 191.36 | 240.54 | 0.80× |
| `c_f64_y_s_2x2x32x32` | 156.50 | 201.60 | 0.78× |
| `c_f16_y_a_32x64x64x64` | 6.82 | 8.80 | 0.77× |
| `c_f64_x_r_l1` | 5.12 | 6.78 | 0.75× |
| `c_f64_x_a_causal` | 1037.68 | 1394.08 | 0.74× |
| `c_f64_x_a_cross` | 1406.24 | 1918.26 | 0.73× |
| `c_f64_y_s_1x1x256x64` | 14760.94 | 20299.09 | 0.73× |
| `c_f16_x_a_48x80x40` | 10.88 | 14.98 | 0.73× |
| `c_f16_y_a_16x64x512x64` | 27.23 | 37.50 | 0.73× |
| `c_f16_x_a_16` | 4.74 | 6.62 | 0.71× |
| `c_f16_x_a_sdpa_b2h4` | 3.23 | 4.56 | 0.71× |
| `c_f16_x_r_cumsum` | 4.80 | 6.82 | 0.70× |
| `c_f16_y_a_48x32x48x32` | 4.74 | 6.75 | 0.70× |
| `c_f64_y_s_2x2x64x32` | 516.83 | 740.06 | 0.70× |
| `c_f16_y_s_2x4x16x64` | 4.74 | 6.78 | 0.70× |
| `c_f16_y_a_64x64x32x64` | 8.83 | 12.90 | 0.68× |
| `c_f64_x_a_48x80x40` | 601.36 | 881.12 | 0.68× |
| `c_f64_w_r_rows_unpinned` | 3.17 | 4.75 | 0.67× |
| `c_f16_v_a_256x16` | 68.26 | 103.17 | 0.66× |
| `c_f64_y_a_256x32x256x32` | 1936.18 | 2928.40 | 0.66× |
| `c_f64_y_a_64x32x16x32` | 27.62 | 41.92 | 0.66× |
| `c_f64_y_a_16x64x512x64` | 18901.54 | 29606.34 | 0.64× |
| `c_f64_x_r_cumsum` | 6.82 | 10.91 | 0.62× |
| `c_f64_x_a_long_kv` | 5384.50 | 8700.29 | 0.62× |
| `c_f16_v_r_rowmax_wide` | 2.94 | 4.77 | 0.62× |
| `c_f16_x_r_sumexp` | 2.94 | 4.77 | 0.62× |
| `c_f64_v_a_256x16` | 1498.38 | 2434.51 | 0.62× |
| `c_f64_x_a_16` | 15.55 | 25.76 | 0.60× |
| `c_f64_y_s_1x8x64x32` | 557.74 | 954.82 | 0.58× |
| `c_f64_y_a_96x64x96x48` | 822.32 | 1416.56 | 0.58× |
| `c_f16_x_a_long_kv` | 184.93 | 330.43 | 0.56× |
| `c_f16_y_a_64x64x256x64` | 60.10 | 109.02 | 0.55× |
| `c_f64_y_s_1x2x48x64` | 759.39 | 1407.49 | 0.54× |
| `c_f64_w_a_512x64` | 3779.57 | 7132.45 | 0.53× |
| `c_f64_y_a_48x32x48x32` | 94.88 | 180.86 | 0.52× |
| `c_f64_v_a_rect` | 492.03 | 981.47 | 0.50× |
| `c_f64_y_s_4x2x32x64` | 1240.29 | 2628.86 | 0.47× |
| `c_f64_y_a_64x64x32x64` | 293.76 | 635.92 | 0.46× |
| `c_f64_y_s_2x4x16x64` | 250.82 | 543.52 | 0.46× |
| `c_f64_v_a_32x64` | 189.06 | 453.15 | 0.42× |
| `c_f64_y_a_32x64x64x64` | 246.43 | 612.86 | 0.40× |
| `c_f64_y_s_1x4x128x64` | 5745.04 | 17055.26 | 0.34× |
| `c_f64_y_s_2x2x32x64` | 570.66 | 1784.54 | 0.32× |
| `c_f16_v_r_mean_rows` | 4.77 | — | no reference: NVRTC rejects its reference source |
| `c_f16_x_r_mean_cols` | 4.77 | — | no reference: NVRTC rejects its reference source |
| `c_f16_z_r_pow_mean` | 4.42 | — | no reference: NVRTC rejects its reference source |

## Ops no other problem uses (24 problems, 1.00×)

Data movement (cat, stack, roll, a 3-d transpose, expand, repeat_interleave, tril and triu, chunk), indexing by computed integers (index_select, embedding, gather), conv1d, and the comparisons and bool combines the other problems leave out (>=, <, ==, !=, &, |), in f32, f16, f64 and i32 and inside reductions (`tests/expressions_ops.py`). They are a few thousand elements each, so every kernel takes about 3 µs, nearly all of it launch: the batch is there to show these ops compile and come out right, and none is slower than the reference.

| problem | ours (µs) | reference (µs) | ours / reference |
|---|---|---|---|
| `u_p_expand` | 3.04 | 2.98 | 1.02× |
| `u_p_lt_scalar` | 3.07 | 3.01 | 1.02× |
| `u_p_chunk_glu` | 2.94 | 2.91 | 1.01× |
| `u_p_roll_2d` | 2.98 | 2.94 | 1.01× |
| `u_p_tril` | 3.04 | 3.01 | 1.01× |
| `u_r_f64_masked_sum` | 3.04 | 3.01 | 1.01× |
| `u_p_embedding` | 3.10 | 3.07 | 1.01× |
| `u_p_ge_where` | 2.99 | 2.98 | 1.01× |
| `u_p_cat_cols` | 3.02 | 3.01 | 1.01× |
| `u_p_and_mask` | 3.10 | 3.10 | 1.00× |
| `u_p_i32_eq` | 3.01 | 3.01 | 1.00× |
| `u_p_or_mask` | 3.10 | 3.10 | 1.00× |
| `u_p_repeat_interleave` | 2.98 | 2.98 | 1.00× |
| `u_p_roll` | 2.91 | 2.91 | 1.00× |
| `u_r_masked_sum` | 3.26 | 3.26 | 1.00× |
| `u_p_transpose_3d` | 2.96 | 2.98 | 0.99× |
| `u_m_conv1d` | 3.26 | 3.30 | 0.99× |
| `u_p_stack` | 3.04 | 3.07 | 0.99× |
| `u_p_f16_leaky` | 3.01 | 3.04 | 0.99× |
| `u_p_i32_ne` | 3.01 | 3.04 | 0.99× |
| `u_p_index_select` | 3.01 | 3.04 | 0.99× |
| `u_p_triu_diag` | 3.01 | 3.04 | 0.99× |
| `u_p_gather` | 2.98 | 3.01 | 0.99× |
| `u_f_masked_softmax` | 3.02 | 3.07 | 0.98× |

## Compile time

`compile_file` in one Python process, on the 4-core container this repo was developed in:

| kernels | median | 90% under | longest |
|---|---|---|---|
| the 15 open problems | 3 to 4 ms | 0.05 s | 0.08 s |
| all 382 (`problems`, `tests/problems`, `tests/problems_packed`) | 4 ms | 0.15 s | about 2 s |

The longest are f64 attentions whose fully unrolled module, with integer f64 reads, is over the runner's 2,000,000-character limit, so they are compiled again with `cvt` reads (`c_f64_y_s_1x1x256x64`: 4.0 M characters in 1.1 s, then 0.64 M in 0.7 s). A run of `compile.py` adds 0.3 to 0.4 s for starting Python and importing emmy. NVRTC took 0.1 to 0.4 s a run to turn the same kernels' reference CUDA into PTX.

## How these were measured

* **Time:** the median of 100 launches after a warmup (`tools/run_problems.py --iters 100`). Each compiler ran twice, the two alternating; each figure is the lower of its two runs.
* **Ours:** `compile.py` as submitted, f64 computed in f32 (the default). Every change since commit f5af27d, where the f32, dtype and tensor-core rows were measured, leaves the PTX of those problems as it was; the f64 rows were measured again after the default changed, and the 46 whose PTX the f64 reads (integer rounding, fma) changed were measured again with that compiler. The ops batch (`u_*`) was measured next; the integer casts it needed in index expressions leave the PTX of every other problem as it was. Last, the 38 timed kernels whose PTX the 32-bit fragment loads changed (f16 attention and matmul on tensor cores) were measured again with the compiler as submitted, in three alternating runs. All problems pass.
* **Steps of 2 µs:** kernels under about 15 µs read in steps of about 2 µs (2.98, 4.74, 6.78, 8.83, 10.88 µs), and one can land a step higher or lower in one session than in another. `c_f16_x_a_16` reads 0.71× because the reference took 6.7 µs in the session that measured it, against 4.8 µs before; ptxc's 4.74 µs did not change. The other way, `t_s_f16_manual_2x128x64` (6.61, 6.56, 4.80 µs) and `c_f16_x_a_cross` (8.80, 8.64, 7.62 µs) took the lower step in one run of three, so their rows owe it to that run, not to the compiler.
* **Reference:** Emmy's own CUDA for each problem (`*.ref.cu`), compiled to PTX with NVRTC and run under the same launch. That build is a yardstick only; it is not part of the compiler or of this repo.
* **One session:** the runner's speed drifts by about 20% between sessions, so figures from different sessions do not compare; each row's two columns come from one session.
* **Cold times differ:** without `--iters`, `run_problems.py` shows one cold launch per problem, which reads higher (a02: about 41 µs cold against 29.3 µs here).

## After the hackathon: an NVIDIA L40S

Everything above is the hackathon's state, measured on the organizers' RTX 5090 runner, which is gone. This section is the state of commit `f830871`; the compiler has changed again since, and the [next section](#head-to-head-with-the-winning-compilers-an-nvidia-l40s) has its times now. In December 2026 the compiler gained lane sharing (`ptxc/lanes.py`; DESIGN.md, "Lanes that share work") and three smaller changes, and all 347 problems were run again on an NVIDIA L40S (sm_89) rented from Modal (`tools/gpu_runner.py`). Three compilers took turns on one GPU in one container: `compile.py` as it was then ("now" in this section), the hackathon submission (commit 5e09eb8), and Emmy's own CUDA through NVRTC. All 347 pass with both versions of ptxc; the reference fails the same 11 as before.

| set | problems | now / reference | submission / reference | now / submission |
|---|---|---|---|---|
| pointwise | 49 (47 with a reference) | 1.00× | 1.00× | 1.00× |
| reductions | 23 | 0.96× | 0.96× | 1.00× |
| matmul | 23 | 0.88× | 0.93× | 0.95× |
| fused | 22 | 0.96× | 0.96× | 1.00× |
| attention | 32 | 0.20× | 0.55× | 0.36× |
| data types | 19 (16 with a reference) | 1.00× | 1.00× | 1.00× |
| f16 matmul on tensor cores | 9 | 0.99× | 1.00× | 1.00× |
| f16 attention on tensor cores | 9 | 0.81× | 0.84× | 0.97× |
| the open problems in f16, f64 and i32 | 39 (36 with a reference) | 0.80× | 0.92× | 0.89× |
| attention and reductions in f16 and f64 | 98 (95 with a reference) | 0.46× | 0.79× | 0.59× |
| ops no other problem uses | 24 | 1.00× | 1.00× | 1.00× |
| **all f32 (the five categories)** | 149 (147 with a reference) | 0.68× | 0.86× | 0.80× |
| **all** | 347 (336 with a reference) | 0.66× | 0.86× | 0.77× |

What changed against the submission, by problem:

* **Lane sharing: 50 problems**, all attention, 25 of the 32 in f32 and 25 in f64.
* **`.minnctapersm 1`: 197 of the 382 kernels**, those launched as at most 16 blocks whose lanes share nothing. ptxas may then use every register, and keeps more loads under way. It is the only change in 150 problems. Over the 26 of these problems that take more than 4.5 µs it gives 0.91× the submission's time.
* **A row clamp: 30 f16 problems** on tensor cores, where a fragment read past an operand's last row now reads that row (the simulator found the read).
* **One load for a `roll`: 2 problems**, which loaded both candidates of each element, one of them outside the buffer (the simulator found that too).
* **Nothing: 115 problems** are the submission's PTX, byte for byte.

The 32 f32 attention problems together take 640 µs now, 2541 µs with the submission and 4926 µs with the reference. The submission's times on this GPU are close to its times on the RTX 5090 (`a01_attention` 41.5 µs here, 41.6 there; `w_a_512x64` 199 against 171 µs), but times on two GPU models do not compare, and neither do these with the tables above.

### f32 attention (32 problems, 0.20×)

From the largest gain over the submission to none. The last 7 are not shared. Four of them (`v_a_256x16`, `y_a_32x128x256x64`, `y_a_64x32x16x32`, `x_a_48x80x40`) split the keys across threads and combine with a warp shuffle, so the lanes of a warp hold different keys and have nothing alike. In `x_a_cross`, `y_a_16x64x512x64` and `v_a_32x64` a thread holds 3 output columns, a row has 11 or 22 cells, and no aligned group of lanes holds one row.

| problem | now (µs) | submission (µs) | reference (µs) | now / submission | now / reference |
|---|---|---|---|---|---|
| `x_a_long_kv` | 97.46 | 1152.33 | 1977.29 | 0.08× | 0.05× |
| `y_a_64x64x256x64` | 16.41 | 152.04 | 263.51 | 0.11× | 0.06× |
| `w_a_512x64` | 22.69 | 199.45 | 380.00 | 0.11× | 0.06× |
| `y_a_128x64x128x64` | 6.60 | 55.85 | 80.86 | 0.12× | 0.08× |
| `y_a_32x64x64x64` | 5.38 | 40.13 | 65.12 | 0.13× | 0.08× |
| `y_a_256x32x256x32` | 7.94 | 55.70 | 83.55 | 0.14× | 0.10× |
| `a01_attention` | 6.04 | 41.55 | 79.89 | 0.15× | 0.08× |
| `a02_attention_128` | 4.84 | 28.00 | 31.43 | 0.17× | 0.15× |
| `y_a_96x64x96x48` | 7.66 | 42.41 | 60.87 | 0.18× | 0.13× |
| `y_s_2x2x64x32` | 11.29 | 55.65 | 78.95 | 0.20× | 0.14× |
| `v_a_rect` | 8.52 | 32.31 | 38.12 | 0.26× | 0.22× |
| `y_s_2x2x32x32` | 30.95 | 107.21 | 495.33 | 0.29× | 0.06× |
| `w_a_sdpa` | 7.05 | 23.41 | 49.32 | 0.30× | 0.14× |
| `y_s_1x4x128x64` | 11.90 | 38.56 | 122.31 | 0.31× | 0.10× |
| `y_a_64x64x32x64` | 3.24 | 8.21 | 14.77 | 0.40× | 0.22× |
| `x_a_sdpa_b2h4` | 3.40 | 8.39 | 12.51 | 0.41× | 0.27× |
| `y_s_1x2x48x64` | 8.70 | 21.00 | 30.45 | 0.41× | 0.29× |
| `x_a_causal` | 8.64 | 20.39 | 24.66 | 0.42× | 0.35× |
| `y_s_1x1x256x64` | 43.20 | 98.64 | 289.87 | 0.44× | 0.15× |
| `y_s_2x2x32x64` | 4.53 | 10.33 | 29.46 | 0.44× | 0.15× |
| `y_s_1x8x64x32` | 8.02 | 16.99 | 24.82 | 0.47× | 0.32× |
| `y_s_2x4x16x64` | 3.23 | 6.22 | 16.39 | 0.52× | 0.20× |
| `y_s_4x2x32x64` | 6.63 | 11.57 | 34.55 | 0.57× | 0.19× |
| `y_a_48x32x48x32` | 5.75 | 8.16 | 17.45 | 0.70× | 0.33× |
| `x_a_16` | 3.21 | 3.70 | 5.04 | 0.87× | 0.64× |
| `v_a_32x64` | 10.00 | 10.92 | 22.57 | 0.92× | 0.44× |
| `y_a_16x64x512x64` | 221.46 | 228.29 | 432.73 | 0.97× | 0.51× |
| `y_a_32x128x256x64` | 20.23 | 20.28 | 35.24 | 1.00× | 0.57× |
| `v_a_256x16` | 8.70 | 8.71 | 8.47 | 1.00× | 1.03× |
| `x_a_48x80x40` | 5.50 | 5.50 | 7.13 | 1.00× | 0.77× |
| `y_a_64x32x16x32` | 3.43 | 3.42 | 3.82 | 1.00× | 0.90× |
| `x_a_cross` | 27.63 | 26.14 | 109.31 | 1.06× | 0.25× |

### f64 attention with lane sharing (25 problems, 0.11× the submission's time)

f64 gains the most: a lane's share of the dot products is also its share of the f64 reads, which sm_89 converts at 1/64 of the f32 rate.

| problem | now (µs) | submission (µs) | reference (µs) | now / submission | now / reference |
|---|---|---|---|---|---|
| `c_f64_w_a_512x64` | 190.25 | 3993.01 | 8368.19 | 0.05× | 0.02× |
| `c_f64_y_a_32x64x64x64` | 14.15 | 285.78 | 327.26 | 0.05× | 0.04× |
| `c_f64_y_a_96x64x96x48` | 45.23 | 759.85 | 1651.92 | 0.06× | 0.03× |
| `c_f64_v_a_256x16` | 80.93 | 1350.51 | 2797.29 | 0.06× | 0.03× |
| `c_f64_y_a_16x64x512x64` | 1096.99 | 16588.89 | 26921.58 | 0.07× | 0.04× |
| `c_f64_y_s_1x1x256x64` | 859.50 | 12766.39 | 17616.29 | 0.07× | 0.05× |
| `c_f64_y_s_4x2x32x64` | 76.84 | 1121.34 | 2507.19 | 0.07× | 0.03× |
| `c_f64_a01_attention` | 54.12 | 713.65 | 1391.22 | 0.08× | 0.04× |
| `c_f64_v_a_32x64` | 16.64 | 219.29 | 527.34 | 0.08× | 0.03× |
| `c_f64_w_a_sdpa` | 14.79 | 179.54 | 168.46 | 0.08× | 0.09× |
| `c_f64_y_a_64x64x256x64` | 457.88 | 5354.50 | 6325.15 | 0.09× | 0.07× |
| `c_f64_y_s_1x4x128x64` | 574.85 | 5444.34 | 20043.48 | 0.11× | 0.03× |
| `c_f64_y_a_256x32x256x32` | 196.82 | 1787.49 | 3401.44 | 0.11× | 0.06× |
| `c_f64_y_a_64x64x32x64` | 32.07 | 256.66 | 741.54 | 0.12× | 0.04× |
| `c_f64_y_s_2x2x32x64` | 73.10 | 576.02 | 2086.47 | 0.13× | 0.04× |
| `c_f64_y_a_128x64x128x64` | 557.79 | 4385.59 | 4929.49 | 0.13× | 0.11× |
| `c_f64_a02_attention_128` | 76.67 | 578.53 | 1059.02 | 0.13× | 0.07× |
| `c_f64_y_s_1x8x64x32` | 74.83 | 553.20 | 1113.80 | 0.14× | 0.07× |
| `c_f64_y_s_2x4x16x64` | 37.22 | 261.90 | 526.45 | 0.14× | 0.07× |
| `c_f64_x_a_cross` | 214.67 | 1284.73 | 1496.39 | 0.17× | 0.14× |
| `c_f64_x_a_causal` | 166.43 | 978.65 | 1218.53 | 0.17× | 0.14× |
| `c_f64_x_a_sdpa_b2h4` | 32.94 | 171.19 | 172.56 | 0.19× | 0.19× |
| `c_f64_y_a_64x32x16x32` | 5.38 | 22.52 | 33.90 | 0.24× | 0.16× |
| `c_f64_y_s_2x2x64x32` | 125.18 | 497.56 | 849.58 | 0.25× | 0.15× |
| `c_f64_x_a_16` | 18.38 | 17.97 | 29.77 | 1.02× | 0.62× |

### Other problems over 4.5 µs whose time changed by more than 3% (17)

All of these changed by `.minnctapersm 1` alone, or with the row clamp. Kernels under 4.5 µs are left out: they are mostly launch, and move by up to 10% with the container from one run to the next.

| problem | now (µs) | submission (µs) | reference (µs) | now / submission | now / reference |
|---|---|---|---|---|---|
| `w_m_skinny` | 14.48 | 36.72 | 52.16 | 0.39× | 0.28× |
| `c_f16_v_a_256x16` | 46.25 | 79.63 | 110.25 | 0.58× | 0.42× |
| `c_f16_y_a_64x64x256x64` | 48.11 | 71.25 | 114.11 | 0.68× | 0.42× |
| `x_m_100x50x70` | 4.55 | 6.05 | 6.06 | 0.75× | 0.75× |
| `c_f16_y_s_4x2x32x64` | 7.44 | 9.41 | 9.26 | 0.79× | 0.80× |
| `c_f16_x_a_causal` | 3.81 | 4.66 | 4.27 | 0.82× | 0.89× |
| `c_f16_y_s_2x2x64x32` | 5.96 | 7.13 | 8.65 | 0.84× | 0.69× |
| `c_f64_x_a_long_kv` | 5082.97 | 5569.48 | 10140.64 | 0.91× | 0.50× |
| `v_a_32x64` | 10.00 | 10.92 | 22.57 | 0.92× | 0.44× |
| `c_f16_y_a_32x64x64x64` | 5.08 | 5.36 | 5.69 | 0.95× | 0.89× |
| `t_s_f16_causal_1x2x128x64` | 6.20 | 6.46 | 7.13 | 0.96× | 0.87× |
| `v_m_deepk` | 9.34 | 9.65 | 9.78 | 0.97× | 0.96× |
| `t_m_f16_100x70x50` | 4.68 | 4.83 | 4.94 | 0.97× | 0.95× |
| `c_f16_x_a_48x80x40` | 8.99 | 8.70 | 13.99 | 1.03× | 0.64× |
| `c_f16_y_a_128x64x128x64` | 6.41 | 6.19 | 7.55 | 1.04× | 0.85× |
| `c_f16_v_a_rect` | 5.74 | 5.46 | 6.20 | 1.05× | 0.93× |
| `x_a_cross` | 27.63 | 26.14 | 109.31 | 1.06× | 0.25× |

### Slower than the reference on this GPU

On the RTX 5090 no problem was more than 3% slower than the reference. On the L40S, in this run, 3 are, 2 of them over 4.5 µs. The short ones differ from run to run; `c_i32_m01_matmul_512` and `c_f64_x_r_big_unpinned` were there in each of 3 runs, and take the submission's time. They have not been looked into.

| problem | now (µs) | submission (µs) | reference (µs) | now / submission | now / reference |
|---|---|---|---|---|---|
| `c_i32_m01_matmul_512` | 22.65 | 22.64 | 21.08 | 1.00× | 1.07× |
| `u_p_expand` | 3.45 | 3.28 | 3.31 | 1.05× | 1.04× |
| `c_f64_x_r_big_unpinned` | 217.17 | 217.20 | 210.74 | 1.00× | 1.03× |

### How these were measured

* **Time:** `modal run tools/gpu_runner.py --compiler "compile.py,<the submission's compile.py>,tools/reference.py" --rounds 4 --iters 100`. Each kernel is launched 100 times back to back after a warmup, with one wait at the end, and the time is per launch: the median of 9 such rounds. A problem's three compilers run one after another, in alternating order over 4 rounds, and each figure is the lowest of its 4.
* **Same bits:** lane sharing changes which thread computes a value, never how. For each of the 50 problems it changed, `ptxsim` ran the new module and the module with sharing off (`--disable share`) and compared every output bit: 50 the same. All 382 kernels pass in the simulator with its checks on: no access outside a buffer, no shared memory read before it is written or without a barrier, no register read before it is written.
* **Registers:** every module lane sharing changed was assembled and its SASS read for spills. No f32 module spills more than one register. 16 f64 modules spill, 12 of them the `--exact-f64` build, which the timings do not use.

## Head to head with the winning compilers: an NVIDIA L40S

The state of the repository now. The organizers' write-up names two winning compilers, and both are public: [shubham-jadhav-FiatLux/emmy-ptx-compiler](https://github.com/shubham-jadhav-FiatLux/emmy-ptx-compiler) (here *winner 1*, at commit `36a6138`) and [N00bcak/emmy-hackathon-2026](https://github.com/N00bcak/emmy-hackathon-2026) (*winner 2*, at `26da042`). This race has six compilers take turns on one GPU: ptxc now, ptxc as it was at the first race against the winners (commit `373b423`), ptxc as submitted (`5e09eb8`), the two winners with their default flags, and the reference (Emmy's CUDA through NVRTC). The problems are the 347 above and the 11 of the organizers' hidden set, which they published after the event (`problems/hidden`): 358.

| compiler | problems passed | what fails |
|---|---|---|
| ptxc now | 358 | |
| ptxc at the first race | 358 | |
| ptxc as submitted | 358 | |
| winner 1 | 357 | `c_f64_x_a_cross`: ptxas rejects the module |
| winner 2 | 249 | 105 problems outside the five f32 categories, most in f16, f64 or i32, data types the hackathon did not ask for; and 4 of the 149 f32 ones: `x_a_causal` does not compile, and `v_p_gelu_tanh`, `x_p_sin_wide` and `x_p_fma_5000` come out outside this repository's tolerances (by 5e-6, 8e-6 and 1e-6) |
| reference | 347 | the 11 it always fails |

Time as a multiple of another compiler's, geometric mean over the problems both pass (in brackets how many, when not all):

| set | problems | ptxc / reference | winner 1 / reference | winner 2 / reference | ptxc / winner 1 | ptxc / winner 2 |
|---|---|---|---|---|---|---|
| pointwise | 49 | 1.00× | 1.04× | 1.00× (45) | 0.96× | 1.00× (46) |
| reductions | 23 | 0.94× | 0.94× | 0.97× | 1.01× | 0.98× |
| matmul | 23 | 0.87× | 0.91× | 1.01× | 0.96× | 0.85× |
| fused | 22 | 0.95× | 0.95× | 0.99× | 1.00× | 0.96× |
| attention | 32 | 0.13× | 0.14× | 0.27× (31) | 0.91× | 0.48× (31) |
| data types | 19 | 1.01× | 1.01× | 1.02× (13) | 1.00× | 0.98× (16) |
| f16 matmul on tensor cores | 9 | 0.98× | 0.98× | none passes | 1.00× | none passes |
| f16 attention on tensor cores | 9 | 0.82× | 0.97× | 1.02× (1) | 0.84× | 0.31× (1) |
| the open problems in f16, f64 and i32 | 39 | 0.80× | 0.86× | 1.00× (24) | 0.93× | 0.94× (26) |
| attention and reductions in f16 and f64 | 98 | 0.44× | 0.62× | 1.01× (27) | 0.73× | 0.94× (30) |
| ops no other problem uses | 24 | 1.00× | 1.00× | 1.00× (20) | 1.00× | 1.00× (20) |
| the organizers' hidden set | 11 | 0.78× | 0.80× | 0.84× | 0.97× | 0.92× |
| **all f32 (the five categories)** | 149 | 0.62× | 0.64× | 0.75× (144) | 0.96× | 0.82× (145) |
| **all** | 358 | 0.63× | 0.71× | 0.84× (240) | 0.89× | 0.87× (249) |

Over the 240 problems that all six pass, ptxc is 1.37× faster than the reference, winner 1 1.33×, winner 2 1.19×, ptxc at the first race 1.36× and ptxc as submitted 1.12×.

**Against winner 1.** Over the 149 f32 problems ptxc takes 0.96× its time. Of the 35 that take either compiler over 4.5 µs, ptxc is faster by more than 3% on 17, slower by more than 3% on 2 and within 3% on 16 (those 35: 0.84×). At the first race the same count was 11 faster and 16 slower. Outside f32 ptxc leads by more, on the f64 problems above all, where winner 1's lane blocking does not apply.

**Against itself.** Every change since the first race was kept only if no problem got slower: of the 358 problems, 25 over 4.5 µs are faster than at the first race by more than 3% and 0 slower. 37 problems, all under 3.5 µs, read 2% to 6% slower in this run; raced again alone with 8 rounds, each was within 1% of the first race's compiler, so that was the run.

### The hidden set (11 problems)

Eight of the 11 run at the launch floor of this GPU, about 3.3 µs, whatever the compiler. The times differ on the attention problem.

| problem | ptxc now (µs) | ptxc as submitted | winner 1 | winner 2 | reference |
|---|---|---|---|---|---|
| `h_a1_attention_96` | 5.64 | 56.47 | 6.70 | 11.56 | 64.69 |
| `h_m2_matmul_tall` | 9.63 | 9.65 | 9.71 | 9.78 | 9.91 |
| `h_m1_matmul_256` | 4.81 | 5.42 | 5.64 | 5.41 | 5.45 |
| `h_r3_sq_sum` | 3.29 | 3.30 | 3.30 | 3.32 | 3.57 |
| `h_r2_row_mean` | 3.28 | 3.30 | 3.29 | 3.28 | 3.37 |
| `h_p1_sub` | 3.27 | 3.29 | 3.25 | 3.30 | 3.35 |
| `h_f1_layerscale` | 3.35 | 3.33 | 3.34 | 3.30 | 3.33 |
| `h_p2_abs_scale` | 3.28 | 3.29 | 3.27 | 3.32 | 3.33 |
| `h_f2_softmax_512` | 3.27 | 3.32 | 3.31 | 3.30 | 3.32 |
| `h_r1_sum_4096` | 3.31 | 3.29 | 3.27 | 3.31 | 3.31 |
| `h_p3_sigmoid` | 3.26 | 3.24 | 3.25 | 3.26 | 3.23 |

### f32 attention (32 problems)

By ptxc's time over winner 1's.

| problem | ptxc now (µs) | at the first race | winner 1 | winner 2 | reference | now / winner 1 |
|---|---|---|---|---|---|---|
| `w_a_512x64` | 11.47 | 12.12 | 25.89 | 34.15 | 380.53 | 0.44× |
| `a01_attention` | 4.23 | 4.23 | 6.10 | 3.93 | 79.92 | 0.69× |
| `y_s_1x1x256x64` | 27.36 | 40.12 | 38.96 | 129.09 | 290.13 | 0.70× |
| `y_a_64x64x256x64` | 8.90 | 9.38 | 12.63 | 20.48 | 263.71 | 0.70× |
| `y_a_32x128x256x64` | 20.54 | 20.37 | 25.94 | 33.73 | 35.04 | 0.79× |
| `y_s_2x2x64x32` | 6.93 | 7.17 | 8.74 | 7.98 | 79.61 | 0.79× |
| `v_a_rect` | 5.31 | 5.75 | 6.45 | 8.23 | 38.21 | 0.82× |
| `y_a_256x32x256x32` | 4.44 | 4.97 | 5.13 | 7.46 | 83.52 | 0.86× |
| `y_s_2x2x32x32` | 11.65 | 11.63 | 13.04 | 17.07 | 496.88 | 0.89× |
| `y_a_16x64x512x64` | 20.22 | 22.57 | 21.69 | 404.55 | 441.81 | 0.93× |
| `v_a_32x64` | 4.64 | 6.06 | 4.89 | 27.44 | 23.22 | 0.95× |
| `y_a_32x64x64x64` | 3.73 | 3.92 | 3.90 | 4.11 | 66.14 | 0.96× |
| `v_a_256x16` | 8.30 | 8.96 | 8.66 | 9.80 | 8.65 | 0.96× |
| `x_a_48x80x40` | 5.70 | 5.87 | 5.93 | 7.23 | 7.23 | 0.96× |
| `w_a_sdpa` | 4.54 | 4.47 | 4.69 | 10.72 | 49.66 | 0.97× |
| `x_a_long_kv` | 66.80 | 66.84 | 68.02 | 1138.85 | 1958.11 | 0.98× |
| `y_a_96x64x96x48` | 5.33 | 5.71 | 5.40 | 4.54 | 61.27 | 0.99× |
| `y_a_64x32x16x32` | 3.44 | 3.43 | 3.48 | 3.61 | 3.80 | 0.99× |
| `y_a_128x64x128x64` | 4.79 | 5.36 | 4.85 | 4.99 | 80.72 | 0.99× |
| `a02_attention_128` | 3.83 | 3.93 | 3.86 | 4.25 | 31.50 | 0.99× |
| `y_s_1x4x128x64` | 6.83 | 7.44 | 6.88 | 8.89 | 122.47 | 0.99× |
| `y_s_2x4x16x64` | 3.29 | 3.30 | 3.32 | 3.37 | 16.01 | 0.99× |
| `y_s_4x2x32x64` | 4.39 | 4.57 | 4.40 | 61.40 | 34.60 | 1.00× |
| `y_s_2x2x32x64` | 3.26 | 3.32 | 3.25 | 3.49 | 29.61 | 1.00× |
| `y_s_1x2x48x64` | 4.47 | 4.47 | 4.44 | 9.45 | 30.57 | 1.01× |
| `y_a_48x32x48x32` | 3.98 | 4.32 | 3.95 | 26.99 | 17.93 | 1.01× |
| `x_a_sdpa_b2h4` | 3.37 | 3.44 | 3.34 | 3.38 | 12.62 | 1.01× |
| `y_s_1x8x64x32` | 5.45 | 5.68 | 5.39 | 11.01 | 24.97 | 1.01× |
| `x_a_16` | 3.48 | 3.30 | 3.42 | 5.96 | 5.17 | 1.02× |
| `y_a_64x64x32x64` | 3.38 | 3.36 | 3.29 | 3.37 | 15.01 | 1.03× |
| `x_a_causal` | 5.19 | 5.20 | 5.05 | fails | 24.78 | 1.03× |
| `x_a_cross` | 20.26 | 28.16 | 18.98 | 102.40 | 112.81 | 1.07× |

### The 16 problems that trailed winner 1 at the first race

Times in µs. The first two columns are the first race's, the others this one's.

| problem | ptxc then | winner 1 then | ptxc now | winner 1 now | now / winner 1 | what changed |
|---|---|---|---|---|---|---|
| `x_a_cross` | 28.14 | 19.02 | 20.26 | 18.98 | 1.07× | rows of 11 cells shared in parts of 8 and 4 lanes that take turns through the launch (`pad`, `mix`), 32 blocks unrolled |
| `r02_big_sum` | 6.55 | 5.23 | 5.27 | 5.18 | 1.02× | each thread takes runs of 4 neighbours, a vector load, into 4 partials (`deal`, `chains`); the tree folded in registers (`tree`) |
| `v_a_32x64` | 5.96 | 4.76 | 4.64 | 4.89 | 0.95× | the parts of 16 and 8 lanes take turns through the launch (`mix`) |
| `w_m_skinny` | 14.83 | 11.96 | 11.23 | 12.02 | 0.93× | the launch's idle threads join: 4 lanes a cell (`spread`) |
| `m01_matmul_512` | 16.32 | 14.35 | 15.11 | 13.75 | 1.10× | half the block's threads compute two patches each (`jam`) |
| `w_f_swiglu` | 5.82 | 5.17 | 5.08 | 5.21 | 0.98× | the tree folded in registers (`tree`) |
| `y_a_128x64x128x64` | 5.31 | 4.75 | 4.79 | 4.85 | 0.99× | the weights of four keys read as one vector (`tight`) |
| `y_s_1x4x128x64` | 7.41 | 6.81 | 6.83 | 6.88 | 0.99× | the weights of four keys read as one vector (`tight`) |
| `x_f_colnorm` | 5.54 | 5.20 | 5.19 | 5.22 | 0.99× | the tree folded in registers (`tree`) |
| `y_s_1x8x64x32` | 5.77 | 5.43 | 5.45 | 5.39 | 1.01× | the weights of four keys read as one vector (`tight`) |
| `y_a_96x64x96x48` | 5.80 | 5.46 | 5.33 | 5.40 | 0.99× | the weights of four keys read as one vector (`tight`) |
| `w_f_softmax_dim0` | 12.59 | 11.88 | 12.17 | 11.92 | 1.02× | one exp where two were taken (`oneexp`) |
| `v_a_256x16` | 9.19 | 8.70 | 8.30 | 8.66 | 0.96× | one exp where two were taken (`oneexp`) |
| `y_s_4x2x32x64` | 4.57 | 4.38 | 4.39 | 4.40 | 1.00× | the weights of four keys read as one vector (`tight`) |
| `x_a_causal` | 5.11 | 4.94 | 5.19 | 5.05 | 1.03× | nothing: 4 rows a thread, whose weights were a vector already |
| `y_s_1x1x256x64` | 40.18 | 38.94 | 27.36 | 38.96 | 0.70× | 64 blocks unrolled (`unroll`), weights read as vectors (`tight`) |

### Where ptxc trails winner 1 (f32, over 4.5 µs, by more than 3%): 2 problems

| problem | ptxc (µs) | winner 1 (µs) | ptxc / winner 1 | the difference |
|---|---|---|---|---|
| `m01_matmul_512` | 15.11 | 13.75 | 1.10× | both compute two patches a thread on half the block; what is left has not been found (winner 2 takes 13.0 µs here) |
| `x_a_cross` | 20.26 | 18.98 | 1.07× | both share rows of 11 cells in parts of 8 and 4 lanes, unrolled; what is left has not been found |

### Where it leads (same bounds): 17 problems

| problem | ptxc (µs) | winner 1 (µs) | ptxc / winner 1 |
|---|---|---|---|
| `z_p_pow_frac_big` | 3.33 | 22.30 | 0.15× |
| `x_m_linear_bias` | 13.28 | 42.44 | 0.31× |
| `w_a_512x64` | 11.47 | 25.89 | 0.44× |
| `a01_attention` | 4.23 | 6.10 | 0.69× |
| `y_s_1x1x256x64` | 27.36 | 38.96 | 0.70× |
| `y_a_64x64x256x64` | 8.90 | 12.63 | 0.70× |
| `y_a_32x128x256x64` | 20.54 | 25.94 | 0.79× |
| `y_s_2x2x64x32` | 6.93 | 8.74 | 0.79× |
| `v_a_rect` | 5.31 | 6.45 | 0.82× |
| `y_a_256x32x256x32` | 4.44 | 5.13 | 0.86× |
| `y_s_2x2x32x32` | 11.65 | 13.04 | 0.89× |
| `y_a_16x64x512x64` | 20.22 | 21.69 | 0.93× |
| `w_m_skinny` | 11.23 | 12.02 | 0.93× |
| `v_a_32x64` | 4.64 | 4.89 | 0.95× |
| `v_a_256x16` | 8.30 | 8.66 | 0.96× |
| `x_a_48x80x40` | 5.70 | 5.93 | 0.96× |
| `w_a_sdpa` | 4.54 | 4.69 | 0.97× |

### How these were measured

* **One run, six compilers.** `tools/gpu_runner.py --compiler a,b,c,d,e,f --rounds 4 --iters 100` on one NVIDIA L40S from Modal: every problem runs under each compiler in turn in one container, the order reversed on alternate rounds, and a compiler's time is the lowest of its 4 rounds. Times of different runs do not compare (the launch floor moves from container to container), so only ratios within this run are given.
* **The winners' compilers** were cloned at the commits named above and run unchanged with their default flags (`python compile.py kernel.ir.json`), as the organizers' runner called them; each ran as an unprivileged user without network access. Their PTX was assembled by the same ptxas (13.x, `-arch=sm_89`) as ptxc's.
* **Not the organizers' figures.** Their write-up reports the winners as 1.34× and 1.24× faster than their NVCC build over 257 tests on an RTX 5090. The 257 tests are not published (the hidden set in the repository has 11 problems), the GPU here is an L40S, and the reference here is NVRTC's build of Emmy's CUDA. The ranking of the three compilers here is this run's.
* **Results differ in rounding** from the IR's order where a sum is regrouped: attention's softmax by block and keys shared by lanes (`block`, `split`), long sums dealt in vectors (`deal`, `chains`), and cells spread over idle threads (`spread`). `--disable block+split+deal+chains+spread` keeps the order, and the other rewrites keep every bit, which the unit tests check in the simulator. All 358 problems pass their tolerances on the GPU, and every kernel passes in `ptxsim` with its checks on (15/15, 11/11, 23/23 and 332/332 by folder).
