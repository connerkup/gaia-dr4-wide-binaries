# Stage 1 Gaia DR3 Calibration Report

- Clean isolated pairs (`0.5–30 kAU`, `d < 200.0 pc`): **8,601**
- Dual-RV 3D subsample: **0**
- Shifted-sky chance pairs (`2` shifts combined): **32**

## Primary Estimators

- **Banik 2D forward likelihood (`mond_simple`):** `alpha_grav = -0.0375 (+0.0608/-0.1090)`, `z_Newton = -0.36`, `z_MOND = -10.49`, `f_triple = 0.195`
- **Boufourou naive median `gamma`:** `1.1034 +/- 0.0777`
- **Boufourou tail-truncated `gamma` (`v_tilde <= 1.5`):** `0.9485 +/- 0.0865`
- **Boufourou mixture likelihood `gamma`:** `0.9900 (+0.0278/-0.0247)`, `f_triple = 0.193`
- **K37 mass-binned onset scan:** `NO_ONSET_DETECTED`

## Sensitivity Ablations

| Ablation | `N` | `alpha_grav` | `z_Newton` | `z_MOND` | `gamma_naive` | `gamma_mix` |
|---|---:|---:|---:|---:|---:|---:|
| baseline_200pc_strict | 8,601 | -0.037 (+0.061/-0.109) | -0.36 | -10.49 | 1.103 | 0.990 |
| loose_250pc_ruwe1p4 | 20,909 | +0.000 (+0.037/-0.029) | +0.00 | -12.29 | 1.179 | 1.035 |
| d_lt_150pc | 5,266 | +0.000 (+0.075/-0.094) | +0.00 | -8.02 | 1.094 | 1.012 |
| efe_x0.9 | 8,601 | -0.037 (+0.060/-0.095) | -0.32 | -11.04 | 1.103 | 0.990 |
| efe_x1.1 | 8,601 | -0.050 (+0.074/-0.110) | -0.38 | -10.08 | 1.103 | 0.990 |
| ic_separation_a | 8,601 | +0.000 (+0.037/-0.137) | +0.00 | -9.34 | 1.103 | 0.990 |
| no_perspective_corr | 8,605 | +0.000 (+0.057/-0.055) | +0.00 | -9.60 | 1.130 | 1.020 |
| banik_cubic_ml | 7,808 | -0.062 (+0.082/-0.115) | -0.58 | -10.17 | 1.035 | 0.990 |
| monotonic_gamma_e_slope | 8,601 | -0.037 (+0.061/-0.109) | -0.36 | -10.48 | 1.103 | 0.990 |
