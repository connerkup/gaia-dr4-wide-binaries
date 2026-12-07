# Stage 1 Synthetic Injection-Recovery Validation

All gates passed: `True`

- DR3 undetected triple survival fraction (all): `0.596`
- DR3 undetected triple median inner photocenter kick: `0.416 km/s`

| Scenario | Truth `alpha` | Fit `alpha_grav` | `z_truth` | `gamma_naive` | `gamma_trunc` | `gamma_mix` | `f_trip_fit` |
|---|---:|---:|---:|---:|---:|---:|---:|
| newton_clean | 0.000 | +0.013 (+0.013/-0.008) | +1.55 | 1.016 | 1.016 | 1.005 | 0.000 |
| newton_contaminated | 0.000 | +0.013 (+0.047/-0.060) | +0.21 | 1.220 | 0.977 | 0.982 | 0.250 |
| qumond_fast_contaminated | 0.069 | +0.075 (+0.037/-0.049) | +0.12 | 1.181 | 1.014 | 1.020 | 0.200 |
| mond_simple_contaminated | 1.000 | +0.950 (+0.049/-0.061) | -1.01 | 1.594 | 1.315 | 1.312 | 0.213 |

## Gates

- `newton_clean_alpha_ok`: `True`
- `newton_contam_alpha_ok`: `True`
- `newton_contam_gamma_mix_ok`: `True`
- `newton_contam_shows_triple_median_bias`: `True`
- `mond_simple_alpha_ok`: `True`
- `mond_simple_excludes_newton_gt5sig`: `True`
