# Stage 2 Gaia DR4 Unblinded Wide-Binary Gravity Report

- Verified `FREEZE_LOCK.json` root SHA-256: `512f6fc97c6a58af000a7040bb804c332063b889884c95e071dd335109fac2a2`
- Co-primary Banik-matched (`d < 200 pc`): **10,476** pairs (3D dual-RV: **337**, gold: **58**)
- Co-primary Extended (`d < 250 pc`): **14,991** pairs (3D dual-RV: **344**, gold: **58**)

## Co-Primary 2D Likelihood Across Models

| Sample | Model | `alpha_grav` | `z_Newton` | `z_model` | `f_triple` | `dev/cell` |
|---|---|---:|---:|---:|---:|---:|
| 200pc | mond_simple | +0.1375 (+0.0701/-0.0602) | +2.30 | -12.87 | 0.121 | 1.155 |
| 200pc | mond_simple_aqual | +0.1500 (+0.0595/-0.0669) | +2.33 | -12.30 | 0.120 | 1.155 |
| 200pc | mond_mls | +0.1625 (+0.0618/-0.0758) | +2.23 | -10.94 | 0.122 | 1.154 |
| 200pc | mond_mls_aqual | +0.1500 (+0.0818/-0.0642) | +2.20 | -10.44 | 0.123 | 1.153 |
| 200pc | mond_standard | +0.5000 (+0.2763/-0.2757) | +1.80 | -1.90 | 0.125 | 1.155 |
| 200pc | qumond_fast | +1.5000 (+0.5868/-0.7210) | +2.37 | +0.79 | 0.124 | 1.149 |
| 250pc | mond_simple | +0.1500 (+0.0605/-0.0535) | +2.96 | -14.80 | 0.128 | 1.220 |
| 250pc | mond_simple_aqual | +0.1625 (+0.0493/-0.0588) | +2.99 | -14.18 | 0.128 | 1.220 |
| 250pc | mond_mls | +0.1625 (+0.0601/-0.0544) | +2.85 | -12.63 | 0.130 | 1.221 |
| 250pc | mond_mls_aqual | +0.1625 (+0.0687/-0.0549) | +2.80 | -12.02 | 0.130 | 1.222 |
| 250pc | mond_standard | +0.5500 (+0.2295/-0.2299) | +2.36 | -2.03 | 0.133 | 1.227 |
| 250pc | qumond_fast | +1.5500 (+0.5438/-0.5504) | +2.83 | +1.00 | 0.132 | 1.222 |

## DR3-to-DR4 Star-by-Star Longitudinal Audit

| DR3 `v_tilde` stratum | `N` | Flagged Any DR4 (%) | Flagged NSS Internal (%) | Surviving median `d(v_tilde)` | Median `sigma_4 / sigma_3` |
|---|---:|---:|---:|---:|---:|
| `all` | 7,834 | 11.19% | 6.97% | +0.0028 | 0.333 |
| `core_le_1p0` | 7,157 | 10.09% | 6.26% | +0.0028 | 0.332 |
| `mid_1p0_to_1p5` | 540 | 16.11% | 9.63% | +0.0013 | 0.336 |
| `tail_gt_1p5` | 137 | 49.64% | 33.58% | +0.0135 | 0.331 |
