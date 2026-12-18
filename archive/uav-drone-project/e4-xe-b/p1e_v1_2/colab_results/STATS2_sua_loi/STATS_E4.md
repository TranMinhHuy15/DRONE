# STATS E4

```
{
 "learned_ok": "15/15",
 "nominal_val_source": "select_ckpt val (450 tập)",
 "n_episodes": 14328,
 "sources": [
  "cf/first_principles/nominal/s0",
  "cf/first_principles/nominal/s1",
  "cf/first_principles/nominal/s2",
  "cf/first_principles/nominal/s3",
  "cf/first_principles/nominal/s4",
  "mellinger_cmd100",
  "mj/MJC/nominal/s0",
  "mj/MJC/nominal/s1",
  "mj/MJC/nominal/s2",
  "mj/MJC/nominal/s3",
  "mj/MJC/nominal/s4",
  "pyb/PYB/nominal/s0",
  "pyb/PYB/nominal/s1",
  "pyb/PYB/nominal/s2",
  "pyb/PYB/nominal/s3",
  "pyb/PYB/nominal/s4"
 ],
 "TOP": [
  "act_slow",
  "act_none"
 ]
}
```

## E1_matrix.md

RMSE_pad test_id (cm), trung bình 5 seed [CI 95 % bootstrap theo seed]

| nguồn \ đích | pyb | mj | cf |
|---|---|---|---|
| pyb | 7.67 [5.01, 10.33] | 7.96 [5.01, 11.10] | 7.88 [5.05, 10.72] |
| mj | 6.65 [5.24, 9.00] | 7.11 [4.29, 10.53] | 7.32 [4.24, 11.01] |
| cf | 5.64 [4.08, 7.24] | 6.56 [4.47, 8.54] | 6.23 [4.50, 7.94] |


## E2_sensitivity.md

Độ nhạy cơ chế trên sim nguồn (gộp 3 nguồn; đơn vị = nguồn × seed)

| cơ chế | Δ RMSE_pad val (cm) [CI] | Δ RMSE_pad test_id (cm) [CI] | Δ tỉ lệ rơi test_id [CI] | p Holm (test_id) |
|---|---|---|---|---|
| J_only_cf21b | +2.83 [+1.13, +4.72] | +3.14 [+1.50, +5.10] | +0.04 [+0.02, +0.06] | 0.0208 |
| act_none | +3.72 [+3.05, +4.37] | -0.60 [-2.19, +0.97] | -0.04 [-0.06, -0.02] | 0.484 |
| act_slow | +97.29 [+96.73, +97.73] | +92.99 [+91.40, +94.54] | +0.95 [+0.94, +0.97] | 3.1e-21 |
| drag_off | +1.88 [+0.89, +2.99] | +3.44 [+2.34, +4.52] | +0.04 [+0.02, +0.05] | 0.000179 |
| drag_x2 | -0.04 [-0.09, -0.01] | -2.00 [-2.85, -1.17] | -0.02 [-0.03, -0.01] | 0.00282 |
| kM_only_cf21b | +3.50 [+1.65, +6.05] | +2.56 [+0.53, +4.73] | +0.04 [+0.01, +0.06] | 0.11 |
| sens_cf21b | +2.41 [+0.81, +4.39] | +1.95 [+0.21, +3.72] | +0.03 [+0.01, +0.05] | 0.11 |


## ckpt_stability.md

| run | bước | completion | RMSE_pad (cm) | RMSE_c (cm) | comp_orbit | comp_seg7 | comp_sines |
|---|---|---|---|---|---|---|---|
| track_cf_first_principles_nominal_B_s0 | 200000 | 0.933 | 22.14 | 18.25 | 1.00 | 1.00 | 0.83 |
| track_cf_first_principles_nominal_B_s0 | 400000 | 1.000 | 5.01 | 5.01 | 1.00 | 1.00 | 1.00 |
| track_cf_first_principles_nominal_B_s0 | 600000 | 1.000 | 2.91 | 2.91 | 1.00 | 1.00 | 1.00 |
| track_cf_first_principles_nominal_B_s0 | 800000 | 1.000 | 2.29 | 2.29 | 1.00 | 1.00 | 1.00 |
| track_cf_first_principles_nominal_B_s0 | 1000000 | 1.000 | 1.99 | 1.99 | 1.00 | 1.00 | 1.00 |
| track_cf_first_principles_nominal_B_s0 | 1003520 | 0.967 | 3.46 | 1.97 | 1.00 | 0.92 | 1.00 |
| track_cf_first_principles_nominal_B_s1 | 200000 | 0.900 | 19.30 | 13.01 | 1.00 | 1.00 | 0.75 |
| track_cf_first_principles_nominal_B_s1 | 400000 | 0.967 | 7.87 | 6.88 | 1.00 | 1.00 | 0.92 |
| track_cf_first_principles_nominal_B_s1 | 600000 | 1.000 | 4.21 | 4.21 | 1.00 | 1.00 | 1.00 |
| track_cf_first_principles_nominal_B_s1 | 800000 | 0.867 | 10.29 | 2.89 | 0.80 | 1.00 | 0.75 |
| track_cf_first_principles_nominal_B_s1 | 1000000 | 0.967 | 5.18 | 2.80 | 0.80 | 1.00 | 1.00 |
| track_cf_first_principles_nominal_B_s1 | 1003520 | 0.967 | 5.22 | 2.60 | 1.00 | 1.00 | 0.92 |
| track_cf_first_principles_nominal_B_s2 | 200000 | 0.967 | 16.39 | 13.84 | 1.00 | 1.00 | 0.92 |
| track_cf_first_principles_nominal_B_s2 | 400000 | 1.000 | 5.43 | 5.43 | 1.00 | 1.00 | 1.00 |
| track_cf_first_principles_nominal_B_s2 | 600000 | 1.000 | 3.09 | 3.09 | 1.00 | 1.00 | 1.00 |
| track_cf_first_principles_nominal_B_s2 | 800000 | 1.000 | 2.17 | 2.17 | 1.00 | 1.00 | 1.00 |
| track_cf_first_principles_nominal_B_s2 | 1000000 | 1.000 | 1.88 | 1.88 | 1.00 | 1.00 | 1.00 |
| track_cf_first_principles_nominal_B_s2 | 1003520 | 1.000 | 1.87 | 1.87 | 1.00 | 1.00 | 1.00 |
| track_cf_first_principles_nominal_B_s3 | 200000 | 0.833 | 25.43 | 14.50 | 0.80 | 1.00 | 0.67 |
| track_cf_first_principles_nominal_B_s3 | 400000 | 1.000 | 8.17 | 8.17 | 1.00 | 1.00 | 1.00 |
| track_cf_first_principles_nominal_B_s3 | 600000 | 1.000 | 4.68 | 4.68 | 1.00 | 1.00 | 1.00 |
| track_cf_first_principles_nominal_B_s3 | 800000 | 1.000 | 3.25 | 3.25 | 1.00 | 1.00 | 1.00 |
| track_cf_first_principles_nominal_B_s3 | 1000000 | 1.000 | 2.31 | 2.31 | 1.00 | 1.00 | 1.00 |
| track_cf_first_principles_nominal_B_s3 | 1003520 | 1.000 | 2.32 | 2.32 | 1.00 | 1.00 | 1.00 |
| track_cf_first_principles_nominal_B_s4 | 200000 | 0.867 | 25.24 | 16.39 | 1.00 | 1.00 | 0.67 |
| track_cf_first_principles_nominal_B_s4 | 400000 | 1.000 | 7.31 | 7.31 | 1.00 | 1.00 | 1.00 |
| track_cf_first_principles_nominal_B_s4 | 600000 | 1.000 | 4.90 | 4.90 | 1.00 | 1.00 | 1.00 |
| track_cf_first_principles_nominal_B_s4 | 800000 | 1.000 | 3.46 | 3.46 | 1.00 | 1.00 | 1.00 |
| track_cf_first_principles_nominal_B_s4 | 1000000 | 1.000 | 2.74 | 2.74 | 1.00 | 1.00 | 1.00 |
| track_cf_first_principles_nominal_B_s4 | 1003520 | 1.000 | 2.70 | 2.70 | 1.00 | 1.00 | 1.00 |
| track_mj_MJC_nominal_B_s0 | 200000 | 0.733 | 28.93 | 10.47 | 0.80 | 1.00 | 0.42 |
| track_mj_MJC_nominal_B_s0 | 400000 | 0.933 | 10.90 | 5.62 | 1.00 | 1.00 | 0.83 |
| track_mj_MJC_nominal_B_s0 | 600000 | 1.000 | 3.43 | 3.43 | 1.00 | 1.00 | 1.00 |
| track_mj_MJC_nominal_B_s0 | 800000 | 1.000 | 2.93 | 2.93 | 1.00 | 1.00 | 1.00 |
| track_mj_MJC_nominal_B_s0 | 1000000 | 1.000 | 2.41 | 2.41 | 1.00 | 1.00 | 1.00 |
| track_mj_MJC_nominal_B_s0 | 1003520 | 0.967 | 5.55 | 2.39 | 1.00 | 1.00 | 0.92 |
| track_mj_MJC_nominal_B_s1 | 200000 | 0.933 | 22.14 | 17.75 | 1.00 | 1.00 | 0.83 |
| track_mj_MJC_nominal_B_s1 | 400000 | 1.000 | 5.67 | 5.67 | 1.00 | 1.00 | 1.00 |
| track_mj_MJC_nominal_B_s1 | 600000 | 1.000 | 3.73 | 3.73 | 1.00 | 1.00 | 1.00 |
| track_mj_MJC_nominal_B_s1 | 800000 | 1.000 | 2.68 | 2.68 | 1.00 | 1.00 | 1.00 |
| track_mj_MJC_nominal_B_s1 | 1000000 | 1.000 | 2.22 | 2.22 | 1.00 | 1.00 | 1.00 |
| track_mj_MJC_nominal_B_s1 | 1003520 | 1.000 | 2.20 | 2.20 | 1.00 | 1.00 | 1.00 |
| track_mj_MJC_nominal_B_s2 | 200000 | 0.800 | 27.95 | 15.53 | 1.00 | 1.00 | 0.50 |
| track_mj_MJC_nominal_B_s2 | 400000 | 0.867 | 13.91 | 5.75 | 1.00 | 1.00 | 0.67 |
| track_mj_MJC_nominal_B_s2 | 600000 | 0.933 | 5.02 | 3.58 | 1.00 | 1.00 | 0.83 |
| track_mj_MJC_nominal_B_s2 | 800000 | 1.000 | 2.93 | 2.93 | 1.00 | 1.00 | 1.00 |
| track_mj_MJC_nominal_B_s2 | 1000000 | 1.000 | 2.37 | 2.37 | 1.00 | 1.00 | 1.00 |
| track_mj_MJC_nominal_B_s2 | 1003520 | 1.000 | 2.35 | 2.35 | 1.00 | 1.00 | 1.00 |
| track_mj_MJC_nominal_B_s3 | 200000 | 0.800 | 29.47 | 14.06 | 0.80 | 1.00 | 0.58 |
| track_mj_MJC_nominal_B_s3 | 400000 | 1.000 | 6.88 | 6.88 | 1.00 | 1.00 | 1.00 |
| track_mj_MJC_nominal_B_s3 | 600000 | 1.000 | 3.73 | 3.73 | 1.00 | 1.00 | 1.00 |
| track_mj_MJC_nominal_B_s3 | 800000 | 1.000 | 2.69 | 2.69 | 1.00 | 1.00 | 1.00 |
| track_mj_MJC_nominal_B_s3 | 1000000 | 1.000 | 2.28 | 2.28 | 1.00 | 1.00 | 1.00 |
| track_mj_MJC_nominal_B_s3 | 1003520 | 1.000 | 2.30 | 2.30 | 1.00 | 1.00 | 1.00 |
| track_mj_MJC_nominal_B_s4 | 200000 | 0.933 | 21.23 | 17.47 | 0.80 | 1.00 | 0.92 |
| track_mj_MJC_nominal_B_s4 | 400000 | 1.000 | 5.65 | 5.65 | 1.00 | 1.00 | 1.00 |
| track_mj_MJC_nominal_B_s4 | 600000 | 1.000 | 2.97 | 2.97 | 1.00 | 1.00 | 1.00 |
| track_mj_MJC_nominal_B_s4 | 800000 | 1.000 | 2.32 | 2.32 | 1.00 | 1.00 | 1.00 |
| track_mj_MJC_nominal_B_s4 | 1000000 | 0.900 | 11.35 | 1.84 | 0.80 | 1.00 | 0.83 |
| track_mj_MJC_nominal_B_s4 | 1003520 | 0.900 | 11.28 | 1.82 | 0.80 | 1.00 | 0.83 |
| track_pyb_PYB_nominal_B_s0 | 200000 | 0.900 | 22.47 | 15.34 | 0.80 | 1.00 | 0.83 |
| track_pyb_PYB_nominal_B_s0 | 400000 | 0.967 | 5.50 | 5.24 | 1.00 | 1.00 | 0.92 |
| track_pyb_PYB_nominal_B_s0 | 600000 | 0.933 | 7.79 | 3.51 | 1.00 | 1.00 | 0.83 |
| track_pyb_PYB_nominal_B_s0 | 800000 | 0.933 | 6.03 | 2.63 | 1.00 | 1.00 | 0.83 |
| track_pyb_PYB_nominal_B_s0 | 1000000 | 0.933 | 8.11 | 2.08 | 1.00 | 1.00 | 0.83 |
| track_pyb_PYB_nominal_B_s0 | 1003520 | 0.933 | 8.15 | 2.10 | 1.00 | 1.00 | 0.83 |
| track_pyb_PYB_nominal_B_s1 | 200000 | 0.967 | 17.64 | 15.24 | 1.00 | 1.00 | 0.92 |
| track_pyb_PYB_nominal_B_s1 | 400000 | 1.000 | 5.37 | 5.37 | 1.00 | 1.00 | 1.00 |
| track_pyb_PYB_nominal_B_s1 | 600000 | 1.000 | 2.94 | 2.94 | 1.00 | 1.00 | 1.00 |
| track_pyb_PYB_nominal_B_s1 | 800000 | 1.000 | 2.15 | 2.15 | 1.00 | 1.00 | 1.00 |
| track_pyb_PYB_nominal_B_s1 | 1000000 | 1.000 | 1.92 | 1.92 | 1.00 | 1.00 | 1.00 |
| track_pyb_PYB_nominal_B_s1 | 1003520 | 1.000 | 1.92 | 1.92 | 1.00 | 1.00 | 1.00 |
| track_pyb_PYB_nominal_B_s2 | 200000 | 0.800 | 24.73 | 12.54 | 0.80 | 1.00 | 0.58 |
| track_pyb_PYB_nominal_B_s2 | 400000 | 0.933 | 11.21 | 6.19 | 1.00 | 1.00 | 0.83 |
| track_pyb_PYB_nominal_B_s2 | 600000 | 1.000 | 3.66 | 3.66 | 1.00 | 1.00 | 1.00 |
| track_pyb_PYB_nominal_B_s2 | 800000 | 0.967 | 3.88 | 2.43 | 0.80 | 1.00 | 1.00 |
| track_pyb_PYB_nominal_B_s2 | 1000000 | 1.000 | 2.19 | 2.19 | 1.00 | 1.00 | 1.00 |
| track_pyb_PYB_nominal_B_s2 | 1003520 | 1.000 | 2.16 | 2.16 | 1.00 | 1.00 | 1.00 |
| track_pyb_PYB_nominal_B_s3 | 200000 | 0.833 | 26.96 | 14.12 | 0.80 | 1.00 | 0.67 |
| track_pyb_PYB_nominal_B_s3 | 400000 | 0.967 | 9.20 | 7.16 | 1.00 | 1.00 | 0.92 |
| track_pyb_PYB_nominal_B_s3 | 600000 | 1.000 | 3.72 | 3.72 | 1.00 | 1.00 | 1.00 |
| track_pyb_PYB_nominal_B_s3 | 800000 | 0.967 | 5.45 | 2.54 | 1.00 | 1.00 | 0.92 |
| track_pyb_PYB_nominal_B_s3 | 1000000 | 0.967 | 5.28 | 2.35 | 1.00 | 1.00 | 0.92 |
| track_pyb_PYB_nominal_B_s3 | 1003520 | 0.967 | 5.28 | 2.33 | 1.00 | 1.00 | 0.92 |
| track_pyb_PYB_nominal_B_s4 | 200000 | 0.800 | 26.38 | 13.77 | 0.80 | 1.00 | 0.58 |
| track_pyb_PYB_nominal_B_s4 | 400000 | 1.000 | 6.05 | 6.05 | 1.00 | 1.00 | 1.00 |
| track_pyb_PYB_nominal_B_s4 | 600000 | 1.000 | 3.09 | 3.09 | 1.00 | 1.00 | 1.00 |
| track_pyb_PYB_nominal_B_s4 | 800000 | 1.000 | 2.38 | 2.38 | 1.00 | 1.00 | 1.00 |
| track_pyb_PYB_nominal_B_s4 | 1000000 | 0.933 | 7.90 | 1.93 | 1.00 | 1.00 | 0.83 |
| track_pyb_PYB_nominal_B_s4 | 1003520 | 0.967 | 5.34 | 2.08 | 1.00 | 1.00 | 0.92 |
