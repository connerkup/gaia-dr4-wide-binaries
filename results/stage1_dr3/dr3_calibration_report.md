# Stage 1 Gaia DR3 Calibration Report

- Clean isolated pairs (`0.5–30 kAU`, `d < 200.0 pc`): **8,601**
- Dual-RV 3D subsample (`sigma_drv <= 0.3 km/s`): **182** (gold `<= 0.2 km/s`: **28**)
- Shifted-sky chance pairs (`2` shifts combined): **32**
- 2D Poisson deviance (`mond_simple` best fit): **440.2** over **356** non-zero cells (`dev/cell = 1.236`)

## Primary 2D Likelihood Across Models

| Model | `alpha_grav` | `z_Newton` | `z_model` | `f_triple` | `gamma_e` |
|---|---:|---:|---:|---:|---:|
| mond_simple | -0.0250 (+0.0521/-0.1145) | -0.25 | -10.18 | 0.203 | 1.838 |
| mond_simple_aqual | -0.0250 (+0.0532/-0.1206) | -0.25 | -9.87 | 0.203 | 1.838 |
| mond_mls | -0.0375 (+0.0832/-0.1305) | -0.30 | -8.55 | 0.203 | 1.837 |
| mond_mls_aqual | -0.0375 (+0.0854/-0.1396) | -0.30 | -8.22 | 0.203 | 1.837 |
| mond_standard | -0.0375 (+0.4165/-0.2125) | -0.06 | -2.66 | 0.202 | 1.846 |
| qumond_fast | -0.2500 (+0.4664/-0.0001) | -0.40 | -3.07 | 0.202 | 1.840 |

## Boufourou, Chae & K37 Estimators

- **Boufourou naive median `gamma`:** `1.1034 +/- 0.0777`
- **Boufourou tail-truncated `gamma` (`v_tilde <= 1.5`):** `0.9485 +/- 0.0865`
- **Boufourou mixture likelihood `gamma`:** `0.9975 (+0.0236/-0.0290)`, `f_triple = 0.196`
- **K37 mass-binned onset scan:** `NO_ONSET_DETECTED`

## Chae 2D Acceleration Bins

| `log10(g_N)` bin | `N` | `gamma_raw` | `gamma_core` | `gamma_mixture` | `f_triple_bin` |
|---|---:|---:|---:|---:|---:|
| `low_accel` | 292 | 1.181 +/- 0.109 | 1.114 | 1.080 (+0.084/-0.072) | 0.206 |
| `transition` | 1,567 | 1.027 +/- 0.035 | 0.968 | 0.952 (+0.035/-0.031) | 0.192 |
| `high_accel_ctrl` | 6,596 | 1.000 +/- 0.019 | 1.000 | 1.027 (+0.021/-0.015) | 0.195 |

## Chae 3D Dual-RV `Gamma` (Noise-Matched Newtonian MC)

| `log10(g_N)` bin | `N_3d` | `Gamma_3d` (all) | `N_clip` | `Gamma_3d` (`v<=2.0`) |
|---|---:|---:|---:|---:|
| `low_accel` | 17 | +0.1214 +/- 0.0999 | 12 | +0.0994 |
| `transition` | 42 | +0.0229 +/- 0.0640 | 38 | -0.0086 |
| `high_accel_ctrl` | 108 | +0.0312 +/- 0.0290 | 106 | +0.0284 |

## Sensitivity Ablations

| Ablation | `N` | `alpha_grav` | `z_Newton` | `z_MOND` | `gamma_naive` | `gamma_mix` |
|---|---:|---:|---:|---:|---:|---:|
| baseline_200pc_strict | 8,601 | -0.025 (+0.052/-0.115) | -0.25 | -10.18 | 1.103 | 0.997 |
| loose_250pc_ruwe1p4 | 20,909 | +0.000 (+0.042/-0.029) | +0.00 | -11.60 | 1.179 | 1.050 |
| d_lt_150pc | 5,266 | +0.000 (+0.083/-0.091) | +0.00 | -7.70 | 1.094 | 1.012 |
| efe_x0.9 | 8,601 | -0.025 (+0.050/-0.101) | -0.22 | -10.70 | 1.103 | 0.997 |
| efe_x1.1 | 8,601 | -0.037 (+0.065/-0.114) | -0.26 | -9.79 | 1.103 | 0.997 |
| ic_separation_a | 8,601 | +0.000 (+0.036/-0.134) | +0.00 | -9.15 | 1.103 | 0.997 |
| no_perspective_corr | 8,605 | +0.000 (+0.062/-0.052) | +0.00 | -9.31 | 1.130 | 1.020 |
| banik_cubic_ml | 7,808 | -0.062 (+0.083/-0.114) | -0.54 | -9.86 | 1.035 | 0.990 |
| monotonic_gamma_e_slope | 8,601 | -0.025 (+0.052/-0.115) | -0.25 | -10.01 | 1.103 | 0.997 |
