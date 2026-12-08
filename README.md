# Gaia DR4 Wide-Binary Gravity Test (`wb-gravity`)

[![CI](https://github.com/connerkup/gaia-dr4-wide-binaries/actions/workflows/ci.yml/badge.svg)](https://github.com/connerkup/gaia-dr4-wide-binaries/actions/workflows/ci.yml)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0006--2869--8764-A6CE39)](https://orcid.org/0009-0006-2869-8764)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24962685.svg)](https://doi.org/10.5281/zenodo.24962685)

Standalone, blinded, two-stage pipeline testing weak-field gravity in Solar-neighborhood wide binaries (`0.5-30 kAU`) across Newtonian gravity and six MOND/QUMOND/AQUAL models using Gaia DR3 (Stage 1 calibration) and Gaia DR4 (Stage 2 evaluation + 11 Non-Single-Star companion catalogs).

- **Manuscript:** [`paper/main.pdf`](paper/main.pdf) ([TeX source](paper/main.tex))
- **Zenodo Archive (All Versions):** [doi.org/10.5281/zenodo.24962685](https://doi.org/10.5281/zenodo.24962685)
- **Pre-registered baseline (`protocol-v1.5-frozen`, untouched):** [`results/stage2_dr4_v1p5_frozen/`](results/stage2_dr4_v1p5_frozen/) (SHA-256 `b8662b55960dca6639c128e667136604cd0e4c551a7592abeb3b7933a3cd29d7`)
- **Post-audit evaluation (`v2.0-post-audit`):** [`FREEZE_LOCK.json`](FREEZE_LOCK.json) (SHA-256 `512f6fc97c6a58af000a7040bb804c332063b889884c95e071dd335109fac2a2`)
- **Stage 2 Reports:** [`results/stage2_dr4/dr4_analysis_report.md`](results/stage2_dr4/dr4_analysis_report.md) | [`results/stage2_dr4/post_unblind_diagnostics.json`](results/stage2_dr4/post_unblind_diagnostics.json)

## Key Findings (Unblinded Gaia DR4, `v2.0-post-audit`)

| Metric | DR3 (`200 pc`) | DR4 (`200 pc`, primary) | DR4 (`250 pc`, co-primary) |
|---|---|---|---|
| Clean wide-binary pairs | `8,601` | `10,476` (`+21.8%`) | `14,991` |
| Shifted-sky chance rate (10 RA shifts) | `14` (`0.016%`) | `29` (`0.028%`) | `44` (`0.029%`) |
| 3D dual-RV subsample (`sigma_v3D <= 0.30 km/s`) | `182` | `337` | `344` |
| Simple QUMOND `alpha_grav` (`z_Newton`, `z_MOND`) | `-0.112 +0.095/-0.086` (`-1.17`, `-11.56`) | `+0.138 +0.070/-0.060` (`+2.30`, `-12.87`) | `+0.150 +0.061/-0.053` (`+2.96`, `-14.80`) |
| Low-accel 2D mixture `gamma_g` (`g_N < 1e-10`) | `1.080 +0.089/-0.062` | `1.103 +0.030/-0.036` | `1.103 +0.035/-0.026` |
| High-accel control `gamma_g` (`g_N >= 1e-9`) | `1.005 +0.022/-0.021` | `1.035 +0.015/-0.017` | `1.027 +0.015/-0.012` |
| Boufourou separation split `gamma_mix` | `0.990 +0.027/-0.025` | `1.050 +0.021/-0.018` | `1.050 +0.015/-0.018` |
| Mass-binned onset scan (`[0.5, 1.1]`, `[1.5, 2.8] M_sun`) | `NO_ONSET_DETECTED` | `NO_ONSET_DETECTED` | `NO_ONSET_DETECTED` |

- **Classical EFE-screened MOND boosts are ruled out**: In `v2.0`, Simple QUMOND (`+19.3%`) is excluded at `12.87 sigma` (`200 pc`) and `14.80 sigma` (`250 pc`), and MLS QUMOND/AQUAL (`+16.2%` to `+17.0%`) is excluded at `10.4-12.6 sigma` (agreeing with the untouched `v1.5-frozen` baseline excluding Simple QUMOND at `10.79 sigma` / `12.69 sigma` and MLS QUMOND at `8.82 sigma` / `10.11 sigma`).
- **DR4 exposes hidden triples driving the DR3 tail**: Cross-matching `7,834` strict DR3 pairs into DR4 achieves a `3.0x` gain in `v_tilde` precision (`sigma_4 / sigma_3 = 0.333`) and shows that `49.64%` (`68/137`) of pairs in the DR3 high-velocity tail (`v_tilde_3 > 1.5`) carry DR4 multiplicity or astrometric-noise vetoes (`33.58%` internal NSS, `+6.57%` partner triples, `+9.49%` RUWE/AEN/flags), compared with `10.09%` in the Keplerian core. Removing DR4 NSS vetoes doubles `alpha_grav` from `+0.138` to `+0.275` (`+5.38 sigma`).
- **Origin of the residual `+2.3 sigma` DR4 offset**: Clipping 9 tail outliers (`v_tilde_3D > 2.0`) reduces the low-acceleration 3D dual-RV anomaly from `+0.209 +/- 0.066` (`N=29`) to `+0.068 +/- 0.058` (`N=20`), while signed dual-RV differences show a `+0.161 km/s` convective-blueshift asymmetry (`+0.241 km/s` in unequal-color pairs). Post-unblinding fits show an unrestricted radial eccentricity slope (`gamma_e` decreasing from `1.882` to `0.494`, `Delta ln L = +4.25`) shifts `alpha_grav` to `+0.062 +0.063/-0.059` (`z_N = +1.06`), DR3-matched pairs sit at `-0.037 +0.119/-0.090` (`z_N = -0.32`), faint non-twins sit at `+0.062 +0.073/-0.085` (`z_N = +0.73`), and subtracting Gaia DR4's `tentative_parallax_bias` yields `+0.050 +0.068/-0.053` overall (`z_N = +0.95`) and `-0.012 +0.079/-0.083` (`z_N = -0.23`, `z_M = -12.78`) for non-twins (`q < 0.85`, `N=7,866`).

## Repository Layout

| Path | Contents |
|---|---|
| `src/wb_gravity/` | Core package: gravity solvers, hierarchical triple forward model, catalog matching, 2D/3D likelihood estimators, TAP client, and SHA-256 blinding guard |
| `scripts/` | Numbered pipeline entry points (`01_validate_mocks.py` through `07_pull_dr4_extinction_diagnostics.py`) |
| `config/` | Frozen protocol parameters (`protocol_v1.json`) |
| `results/stage2_dr4_v1p5_frozen/` | Immutable pre-registered `protocol-v1.5-frozen` outputs |
| `results/stage2_dr4/` | `v2.0-post-audit` Stage 2 outputs, diagnostics, and figures |
| `paper/` | LaTeX manuscript, generated tables/figures script (`build_tables_and_figures.py`), and compiled `main.pdf` |
| `tests/` | Unit and end-to-end smoke tests (`18` tests via `pytest`) |

## Models Evaluated

Six modified-gravity models plus Newtonian GR (`newton`, `alpha_grav = 0`, `gamma = 1`) are evaluated under the Solar-neighborhood Galactic external field (`g_e = 1.785 a_0`, `+/-10%` systematics), curl-free axisymmetric QUMOND/AQUAL multipole force fields, Verlet CRN integration (`200,000` orbits x `24` snapshots/model), 1D optimal-transport quantile warping, 3D tangent-plane and RV perspective corrections, empirical 10-shift chance alignments, and forward-modeled unresolved hierarchical triples:

1. **Simple QUMOND & Simple AQUAL (`mond_simple`, `mond_simple_aqual`)**: `nu(x) = 1/2 + sqrt(1/4 + 1/x)` with `a_0 = 1.2e-10 m/s^2` (`+19.3%` QUMOND / `+18.6%` AQUAL asymptotic velocity boost).
2. **MLS QUMOND & MLS AQUAL (`mond_mls`, `mond_mls_aqual`)**: McGaugh-Lelli-Schombert interpolation `nu(x) = 1 / (1 - exp(-sqrt(x)))` (`+17.0%` QUMOND / `+16.2%` AQUAL).
3. **Standard `n=2` QUMOND (`mond_standard`)**: `nu(x) = sqrt(1/2 + sqrt(1/4 + 1/x^2))` (`+3.6%`).
4. **Fast-return Pythagorean QUMOND (`qumond_fast`)**: `nu(x) = sqrt(1 + 1/(x*(x+1)))` with `a_* = 0.704 a_0 = 8.4521e-11 m/s^2` (`+1.3%`).

## Reproducing the Analysis and Manuscript

Requires Python `>= 3.11` and [`uv`](https://docs.astral.sh/uv/). Network access to the ESA Gaia Archive TAP service (`https://gea.esac.esa.int/tap-server/tap`) is required only for the catalog-pull steps (`02`, `05`, `07`).

1. **Install dependencies and run unit tests + linter + freeze verification:**
   ```bash
   uv sync --extra dev
   uv run ruff check .
   uv run pytest -v
   uv run python -c "from pathlib import Path; from wb_gravity.blinding import assert_dr4_unblinded; print(assert_dr4_unblinded(Path('.'), unblind_flag=True)['root_sha256'])"
   ```
2. **Stage 1 mock validation and Gaia DR3 calibration:**
   ```bash
   uv run python scripts/01_validate_mocks.py
   uv run python scripts/02_pull_dr3.py
   uv run python scripts/03_calibrate_dr3.py
   ```
3. **Stage 2 Gaia DR4 retrieval and unblinded analysis (`FREEZE_LOCK.json` verified):**
   ```bash
   uv run python scripts/05_pull_dr4.py --unblind-dr4
   uv run python scripts/06_run_dr4_analysis.py --unblind-dr4
   uv run python scripts/07_pull_dr4_extinction_diagnostics.py
   ```
   *(Do not re-run `scripts/04_freeze_protocol.py` unless intentionally replacing `FREEZE_LOCK.json` for a new protocol version.)*
4. **Regenerate LaTeX tables, vector figures, and compile `paper/main.pdf`:**
   ```bash
   uv run python paper/build_tables_and_figures.py
   tectonic -X compile paper/main.tex
   ```

## Use of Generative AI Tools

In accordance with arXiv and journal disclosure guidelines, large language model (LLM) coding and writing assistants were used during software engineering, code refactoring, diagnostic script authoring, and manuscript prose editing. All scientific methodology, blinded pre-registration criteria, ESA Gaia Archive queries, statistical analyses, bibliographic citations, and automated unit tests were verified by the author, who takes sole and full responsibility for the work.

## Citation

Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff):

```bibtex
@article{Kupferberg2026_DR4WideBinaries,
  author  = {Kupferberg, Conner},
  title   = {Testing Weak-Field Gravity with Gaia DR4 Wide Binaries: Six-Model Orbit Inference and a DR3-to-DR4 Multiplicity Audit},
  year    = {2026},
  doi     = {10.5281/zenodo.24962685},
  url     = {https://github.com/connerkup/gaia-dr4-wide-binaries}
}
```

## License

Code is licensed under the MIT License; manuscript text, tables, and figures under `paper/` are licensed under CC-BY-4.0 (see [`LICENSE`](LICENSE)).
