# Gaia DR4 Wide-Binary Gravity Test (`wb-gravity`)

Standalone, pre-registered two-stage pipeline testing gravitational dynamics in Solar-neighborhood wide binaries (`0.5-30 kAU`) using Gaia DR3 (Stage 1 calibration and cryptographic blinding lock) and Gaia DR4 (Stage 2 single-shot unblinded evaluation).

Manuscript: [`paper/main.pdf`](paper/main.pdf) | Freeze manifest: [`FREEZE_LOCK.json`](FREEZE_LOCK.json) (`protocol-v1.5-frozen`, SHA-256 `b8662b55960dca6639c128e667136604cd0e4c551a7592abeb3b7933a3cd29d7`) | Stage 2 report: [`results/stage2_dr4/dr4_analysis_report.md`](results/stage2_dr4/dr4_analysis_report.md).

## Key Findings (Unblinded Gaia DR4)

| Metric | DR3 (`200 pc`) | DR4 (`200 pc`, primary) | DR4 (`250 pc`, co-primary) |
|---|---|---|---|
| Clean wide-binary pairs | `8,601` | `10,476` (`+21.8%`) | `14,991` |
| Shifted-sky chance rate (`+/-1.5 deg` RA) | `32` (`0.19%`) | `50` (`0.24%`) | `52` (`0.17%`) |
| 3D dual-RV subsample (`sigma_v3D <= 0.30 km/s`) | `182` | `337` | `344` |
| Simple QUMOND `alpha_grav` (`z_Newton`, `z_MOND`) | `-0.025 +0.052/-0.115` (`-0.25`, `-10.18`) | `+0.188 +0.068/-0.063` (`+3.00`, `-10.79`) | `+0.175 +0.059/-0.055` (`+3.16`, `-12.69`) |
| Low-accel 2D mixture `gamma_g` (`g_N < 1e-10`) | `0.998 +0.024/-0.029` | `1.103 +0.032/-0.033` | `1.110 +0.035/-0.030` |
| Boufourou separation split `gamma_mix` | `0.997 +0.024/-0.029` | `1.057 +0.022/-0.015` | `1.065 +0.013/-0.018` |
| Mass-binned onset scan (`[0.5, 1.1]`, `[1.5, 2.8] M_sun`) | Diagnostic only | `NO_ONSET_DETECTED` | `NO_ONSET_DETECTED` |

- **Classical EFE-screened MOND boosts are ruled out**: Simple QUMOND is excluded at `10.79 sigma` (`200 pc`) and `12.69 sigma` (`250 pc`), and MLS QUMOND/AQUAL (`+16-17%` asymptotic velocity boost) is excluded at `8.3-10.1 sigma`.
- **DR4 exposes hidden triples driving the DR3 tail**: Cross-matching `7,834` strict DR3 pairs into DR4 shows a `3.0x` gain in `v_tilde` precision (`sigma_4 / sigma_3 = 0.333`) and reveals that `49.6%` (`68/137`) of pairs in the DR3 high-velocity tail (`v_tilde_3 > 1.5`) carry DR4 multiplicity or astrometric-noise vetoes (`33.6%` internal NSS), compared with `10.1%` in the Keplerian core.
- **Origin of the `+3.0 sigma` DR4 offset**: Unclipped 3D dual-RV low-acceleration `Gamma = +0.293 +/- 0.068` (`N=29`) drops to `+0.043 +/- 0.068` (`N=19`) when removing `10` tail outliers with `v_tilde_3D > 2.0`. Post-unblinding stratified fits show faint (`max G >= 13.5`, `N=8,382`, `alpha_grav = +0.088 +0.079/-0.069`, `z_Newton = +1.26`), faint non-twin (`q < 0.85`, `N=6,713`, `alpha_grav = +0.075 +0.075/-0.081`, `z_Newton = +0.88`), DR3-matched (`N=6,424`, `alpha_grav = +0.038 +0.084/-0.105`, `z_Newton = +0.43`), and parallax-bias + 3D dust-corrected non-twin pairs (`N=7,835`, `alpha_grav = +0.062 +0.065/-0.085`, `z_Newton = +0.91`) sit consistent with Newtonian gravity, whereas super-eccentric equal-mass twins (`q >= 0.95`) in bright close bins (removing `q >= 0.85` equalizes bright and faint control bins at `v_tilde = 0.539` vs `0.543`), stronger bright-star close-pair NSS vetoing with wide-separation triple tails, and newly added DR4-only systems drive the residual.

## Models Evaluated

Six modified-gravity models plus Newtonian GR (`newton`, `alpha_grav = 0`, `gamma = 1`) are evaluated under the Solar-neighborhood Galactic external field (`g_e = 1.785 a_0`, `+/-10%` systematics), 3D tangent-plane perspective corrections, empirical shifted-sky chance alignments, and forward-modeled unresolved hierarchical triples (photocenter offset and time-averaged astrometric wobble over `34` months for DR3 and `66` months for DR4):

1. **Simple QUMOND & Simple AQUAL (`mond_simple`, `mond_simple_aqual`)**: `nu(x) = 1/2 + sqrt(1/4 + 1/x)` with `a_0 = 1.2e-10 m/s^2` (`+19.3%` QUMOND / `+18.6%` AQUAL asymptotic velocity boost).
2. **MLS QUMOND & MLS AQUAL (`mond_mls`, `mond_mls_aqual`)**: McGaugh-Lelli-Schombert interpolation `nu(x) = 1 / (1 - exp(-sqrt(x)))` (`+17.0%` QUMOND / `+16.2%` AQUAL).
3. **Standard `n=2` QUMOND (`mond_standard`)**: `nu(x) = sqrt(1/2 + sqrt(1/4 + 1/x^2))` (`+3.6%`).
4. **Fast-return Pythagorean QUMOND (`qumond_fast`)**: `nu(x) = sqrt(x^2 + x/(x+1)) / x` with `a_* = 8.4521e-11 m/s^2` (`+1.3%`).

## Reproducing the Analysis and Manuscript

1. **Verify test suite and Stage 1 blind calibration (DR3 + 4 `N=15,000` mock suites, 6/6 gates):**
   ```powershell
   uv run pytest -v
   uv run python scripts/01_validate_mocks.py
   uv run python scripts/02_pull_dr3.py
   uv run python scripts/03_calibrate_dr3.py
   ```
2. **Verify frozen SHA-256 lock and run Stage 2 Gaia DR4 retrieval and analysis:**
   ```powershell
   uv run python scripts/05_pull_dr4.py --unblind-dr4
   uv run python scripts/06_run_dr4_analysis.py --unblind-dr4
   ```
   *(Do not re-run `scripts/04_freeze_protocol.py` unless intentionally replacing `FREEZE_LOCK.json` for a new protocol version.)*
3. **Regenerate LaTeX tables, vector figures, and compile `paper/main.pdf`:**
   ```powershell
   uv run python paper/build_tables_and_figures.py
   tectonic -X compile paper/main.tex
   ```

## License

Code is licensed under the MIT License; manuscript text, tables, and figures under `paper/` are licensed under CC-BY-4.0 (see [`LICENSE`](LICENSE)).
