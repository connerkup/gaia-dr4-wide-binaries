# Stage 1 Synthetic Injection-Recovery Validation

All gates passed: `True`

- DR3 undetected triple survival fraction (all): `0.407`
- DR3 undetected triple median inner photocenter kick: `0.409 km/s`

| Scenario | Truth `alpha` | Fit `alpha_grav` | `z_truth` | `gamma_naive` | `gamma_trunc` | `gamma_mix` | `f_trip_fit` |
|---|---:|---:|---:|---:|---:|---:|---:|
| newton_clean | 0.000 | +0.000 (+0.027/-0.016) | +0.00 | 1.037 | 1.037 | 1.005 | 0.000 |
| newton_contaminated | 0.000 | -0.025 (+0.039/-0.054) | -0.64 | 1.262 | 1.001 | 0.968 | 0.245 |
| qumond_fast_contaminated | 0.069 | +0.125 (+0.048/-0.037) | +1.53 | 1.270 | 1.086 | 1.057 | 0.193 |
| mond_simple_contaminated | 1.000 | +1.050 (+0.052/-0.043) | +1.17 | 1.523 | 1.307 | 1.357 | 0.198 |

## Gates

- `newton_clean_alpha_ok`: `True`
- `newton_contam_alpha_ok`: `True`
- `newton_contam_gamma_mix_ok`: `True`
- `newton_contam_shows_triple_median_bias`: `True`
- `mond_simple_alpha_ok`: `True`
- `mond_simple_excludes_newton_gt5sig`: `True`
