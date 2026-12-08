# Stage 1 Gaia DR3 Calibration Report

- Clean isolated pairs (`0.5–30 kAU`, `d < 200.0 pc`): **8,601**
- Dual-RV 3D subsample (`sigma_drv <= 0.3 km/s`): **182** (gold `<= 0.2 km/s`: **28**)
- Shifted-sky chance pairs (`2` shifts combined): **14**
- 2D Poisson deviance (`mond_simple` best fit): **482.2** over **356** non-zero cells (`dev/cell = 1.354`)

## Primary 2D Likelihood Across Models

| Model | `alpha_grav` | `z_Newton` | `z_model` | `f_triple` | `gamma_e` |
|---|---:|---:|---:|---:|---:|
| mond_simple | -0.1125 (+0.0947/-0.0858) | -1.17 | -11.56 | 0.200 | 1.732 |
| mond_simple_aqual | -0.1250 (+0.1027/-0.0799) | -1.19 | -11.22 | 0.201 | 1.727 |
| mond_mls | -0.1625 (+0.1243/-0.1027) | -1.31 | -10.19 | 0.200 | 1.728 |
| mond_mls_aqual | -0.1625 (+0.1269/-0.1197) | -1.28 | -9.83 | 0.200 | 1.731 |
| mond_standard | -1.0250 (+0.6732/-0.3005) | -1.61 | -3.67 | 0.202 | 1.676 |
| qumond_fast | -1.4500 (+0.9110/-0.9370) | -1.59 | -2.68 | 0.199 | 1.720 |

## Boufourou, Chae & K37 Estimators

- **Boufourou naive median `gamma`:** `1.1034 +/- 0.0777`
- **Boufourou tail-truncated `gamma` (`v_tilde <= 1.5`):** `0.9485 +/- 0.0865`
- **Boufourou mixture likelihood `gamma`:** `0.9900 (+0.0272/-0.0250)`, `f_triple = 0.182`
- **K37 mass-binned onset scan:** `NO_ONSET_DETECTED`

## Chae 2D Acceleration Bins

| `log10(g_N)` bin | `N` | `gamma_raw` | `gamma_core` | `gamma_mixture` | `f_triple_bin` |
|---|---:|---:|---:|---:|---:|
| `low_accel` | 292 | 1.181 +/- 0.109 | 1.114 | 1.080 (+0.089/-0.062) | 0.157 |
| `transition` | 1,567 | 1.027 +/- 0.035 | 0.968 | 0.945 (+0.035/-0.028) | 0.172 |
| `high_accel_ctrl` | 6,596 | 1.000 +/- 0.019 | 1.000 | 1.005 (+0.022/-0.021) | 0.207 |

## Chae 3D Dual-RV `Gamma` (Noise-Matched Newtonian MC)

| `log10(g_N)` bin | `N_3d` | `Gamma_3d` (all) | `N_clip` | `Gamma_3d` (`v<=2.0`) |
|---|---:|---:|---:|---:|
| `low_accel` | 17 | +0.1165 +/- 0.1004 | 12 | +0.0712 |
| `transition` | 42 | +0.0231 +/- 0.0640 | 38 | -0.0060 |
| `high_accel_ctrl` | 108 | +0.0289 +/- 0.0290 | 106 | +0.0262 |

## Sensitivity Ablations

| Ablation | `N` | `alpha_grav` | `z_Newton` | `z_MOND` | `gamma_naive` | `gamma_mix` |
|---|---:|---:|---:|---:|---:|---:|
| baseline_200pc_strict | 8,601 | -0.112 (+0.095/-0.086) | -1.17 | -11.56 | 1.103 | 0.990 |
| loose_250pc_ruwe1p4 | 20,909 | -0.050 (+0.070/-0.072) | -0.57 | -14.94 | 1.179 | 1.050 |
| d_lt_150pc | 5,266 | -0.012 (+0.100/-0.109) | -0.08 | -8.74 | 1.094 | 1.005 |
| efe_x0.9 | 8,601 | -0.100 (+0.089/-0.096) | -1.11 | -12.21 | 1.103 | 0.990 |
| efe_x1.1 | 8,601 | -0.125 (+0.106/-0.091) | -1.16 | -11.00 | 1.103 | 0.990 |
| ic_separation_a | 8,601 | -0.025 (+0.085/-0.086) | -0.21 | -10.81 | 1.103 | 1.005 |
| no_perspective_corr | 8,605 | -0.012 (+0.085/-0.103) | -0.07 | -10.80 | 1.130 | 1.012 |
| banik_cubic_ml | 7,808 | -0.125 (+0.090/-0.107) | -1.32 | -11.16 | 1.035 | 0.990 |
| monotonic_gamma_e_slope | 8,601 | -0.112 (+0.095/-0.086) | -1.17 | -11.52 | 1.103 | 0.990 |
