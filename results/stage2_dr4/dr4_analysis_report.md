# Stage 2 Gaia DR4 Unblinded Wide-Binary Gravity Report

- Verified `FREEZE_LOCK.json` root SHA-256: `b8662b55960dca6639c128e667136604cd0e4c551a7592abeb3b7933a3cd29d7`
- Co-primary Banik-matched (`d < 200 pc`): **10,476** pairs (3D dual-RV: **337**, gold: **58**)
- Co-primary Extended (`d < 250 pc`): **14,991** pairs (3D dual-RV: **344**, gold: **58**)

## Co-Primary 2D Likelihood Across Models

| Sample | Model | `alpha_grav` | `z_Newton` | `z_model` | `f_triple` | `dev/cell` |
|---|---|---:|---:|---:|---:|---:|
| 200pc | mond_simple | +0.1875 (+0.0680/-0.0630) | +3.00 | -10.79 | 0.104 | 1.145 |
| 200pc | mond_simple_aqual | +0.2000 (+0.0656/-0.0705) | +3.00 | -10.34 | 0.104 | 1.146 |
| 200pc | mond_mls | +0.2500 (+0.0769/-0.0798) | +3.27 | -8.82 | 0.105 | 1.137 |
| 200pc | mond_mls_aqual | +0.2625 (+0.0802/-0.0841) | +3.27 | -8.31 | 0.105 | 1.137 |
| 200pc | mond_standard | +0.6250 (+0.2384/-0.2379) | +2.64 | -1.57 | 0.112 | 1.141 |
| 200pc | qumond_fast | +0.2500 (+0.2680/-0.2597) | +0.97 | -2.83 | 0.115 | 1.157 |
| 250pc | mond_simple | +0.1750 (+0.0593/-0.0554) | +3.16 | -12.69 | 0.128 | 1.152 |
| 250pc | mond_simple_aqual | +0.1875 (+0.0560/-0.0636) | +3.16 | -12.16 | 0.127 | 1.152 |
| 250pc | mond_mls | +0.2500 (+0.0691/-0.0685) | +3.73 | -10.11 | 0.128 | 1.140 |
| 250pc | mond_mls_aqual | +0.2625 (+0.0722/-0.0724) | +3.73 | -9.52 | 0.128 | 1.140 |
| 250pc | mond_standard | +0.6250 (+0.2079/-0.2088) | +3.01 | -1.80 | 0.135 | 1.148 |
| 250pc | qumond_fast | +0.3250 (+0.2300/-0.2269) | +1.43 | -2.94 | 0.138 | 1.168 |

## DR3-to-DR4 Star-by-Star Longitudinal Audit

| DR3 `v_tilde` stratum | `N` | Flagged Any DR4 (%) | Flagged NSS Internal (%) | Surviving median `d(v_tilde)` | Median `sigma_4 / sigma_3` |
|---|---:|---:|---:|---:|---:|
| `all` | 7,834 | 11.19% | 6.97% | +0.0028 | 0.333 |
| `core_le_1p0` | 7,157 | 10.09% | 6.26% | +0.0028 | 0.332 |
| `mid_1p0_to_1p5` | 540 | 16.11% | 9.63% | +0.0013 | 0.336 |
| `tail_gt_1p5` | 137 | 49.64% | 33.58% | +0.0135 | 0.331 |
