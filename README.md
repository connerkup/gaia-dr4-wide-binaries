# Gaia DR4 Wide-Binary Gravity Test (`wb-gravity`)

Standalone, blinded two-stage pipeline for testing gravitational dynamics in Solar-neighborhood wide binaries (`0.5–30 kAU`) using Gaia DR3 (calibration & blinding lock) and Gaia DR4 (single-shot unblinded evaluation).

## Models Evaluated

1. **Newtonian GR (`newton`)**: standard inverse-square gravity (`alpha_grav = 0`, `gamma = 1`).
2. **Simple-function QUMOND/AQUAL MOND (`mond_simple`)**: `nu(x) = 1/2 + sqrt(1/4 + 1/x)` with `a_0 = 1.2e-10 m/s^2` (`alpha_grav = 1`).
3. **MLS MOND (`mond_mls`)**: McGaugh–Lelli–Schombert interpolation `nu(x) = 1 / (1 - exp(-sqrt(x)))` with `a_0 = 1.2e-10 m/s^2`.
4. **Fast-return Pythagorean QUMOND (`qumond_fast`)**: `nu(x) = sqrt(x^2 + x/(x+1)) / x` with `a_star = 8.4521e-11 m/s^2`.

All models include the Solar-neighborhood Galactic external field (`g_e = 1.785 a_0`, with `+/-10%` systematics), 3D tangent-plane perspective corrections, empirical shifted-sky chance alignments, and forward-modeled unresolved hierarchical triples (photocenter offset and time-averaged astrometric wobble over `34` months for DR3 and `66` months for DR4).

## Two-Stage Blinded Protocol

- **Stage 1 (Calibration & Verification — DR3 + Mocks only):**
  1. `uv run pytest -v`
  2. `uv run python scripts/01_validate_mocks.py`
  3. `uv run python scripts/02_pull_dr3.py`
  4. `uv run python scripts/03_calibrate_dr3.py`
- **Stage 2 (Lock & Single DR4 Unblinding — run only after Stage 1 review):**
  1. `uv run python scripts/04_freeze_protocol.py` (writes `FREEZE_LOCK.json` SHA-256 manifest)
  2. `uv run python scripts/05_pull_dr4.py --unblind-dr4` (verifies `FREEZE_LOCK.json` before touching `gaiadr4`)
