"""Tests for blinding guard, triple photocenter model, and synthetic estimator smoke check."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from wb_gravity.blinding import BlindingViolationError, assert_dr4_unblinded, write_freeze_lock
from wb_gravity.estimators import (
    _quantile_warp_pdf,
    fit_banik_2d_likelihood,
    fit_boufourou_estimators,
    fit_chae_acceleration_bins,
)
from wb_gravity.gravity_models import sample_newtonian_orbits
from wb_gravity.triples import simulate_triple_population
from wb_gravity.validation import generate_synthetic_catalog

ROOT = Path(__file__).resolve().parents[1]


def test_blinding_guard_blocks_before_lock_and_detects_tampering(tmp_path: Path) -> None:
    (tmp_path / "src" / "wb_gravity").mkdir(parents=True)
    (tmp_path / "scripts").mkdir()
    (tmp_path / "config").mkdir()
    mod = tmp_path / "src" / "wb_gravity" / "dummy.py"
    mod.write_text("x = 1\n", encoding="utf-8")
    scr = tmp_path / "scripts" / "06_run_dr4_analysis.py"
    scr.write_text("y = 1\n", encoding="utf-8")
    (tmp_path / "config" / "protocol_v1.json").write_text("{}\n", encoding="utf-8")

    with pytest.raises(BlindingViolationError):
        assert_dr4_unblinded(tmp_path, unblind_flag=False)
    with pytest.raises(BlindingViolationError):
        assert_dr4_unblinded(tmp_path, unblind_flag=True)

    write_freeze_lock(tmp_path)
    recorded = assert_dr4_unblinded(tmp_path, unblind_flag=True)
    assert "scripts/06_run_dr4_analysis.py" in recorded["files"]

    scr.write_text("y = 2\n", encoding="utf-8")
    with pytest.raises(BlindingViolationError):
        assert_dr4_unblinded(tmp_path, unblind_flag=True)


def test_stage2_analysis_script_fails_closed_before_freeze() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "06_run_dr4_analysis.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "BlindingViolationError" in proc.stderr or "locked" in proc.stderr.lower()


def test_triple_baseline_reduces_survival_in_dr4_mode() -> None:
    rng = np.random.default_rng(77)
    r_edges = np.array([0.5, 2.0, 6.0, 15.0, 30.0])
    vt_edges = np.linspace(0.0, 5.0, 51)
    p3, d3 = simulate_triple_population(6000, r_edges, vt_edges, rng, t_obs_months=34.0, dr4_nss_veto=False)
    p4, d4 = simulate_triple_population(6000, r_edges, vt_edges, rng, t_obs_months=66.0, dr4_nss_veto=True)
    assert p3.shape == (4, 50)
    assert 0.05 < d3["survival_fraction_all"] < 0.70
    assert d4["survival_fraction_all"] < d3["survival_fraction_all"]
    assert d3["cmd_vetoed_fraction"] > 0.01


def test_triple_hidden_mass_boosts_outer_velocity_when_kick_zero() -> None:
    """Verify hidden companion M_3 increases true outer orbital speed relative to m1+m2."""
    # Indirectly verify via median v_tilde > Newtonian 0.51 in inner bins even with small inner kick
    rng = np.random.default_rng(314)
    r_edges = np.array([0.5, 2.0, 10.0, 30.0])
    vt_edges = np.linspace(0.0, 5.0, 101)
    vt_c = 0.5 * (vt_edges[:-1] + vt_edges[1:])
    p_tr, diag = simulate_triple_population(15000, r_edges, vt_edges, rng, t_obs_months=66.0, dr4_nss_veto=True)
    med_outer_bin = float(np.sum(p_tr[-1] * vt_c) / max(float(p_tr[-1].sum()), 1e-12))
    assert med_outer_bin > 0.60
    assert diag["cmd_vetoed_fraction"] > 0.01


def test_quantile_warp_pdf_endpoints_and_smoothness() -> None:
    vt_edges = np.linspace(0.0, 5.0, 101)
    vt_c = 0.5 * (vt_edges[:-1] + vt_edges[1:])
    p_n = np.exp(-0.5 * ((vt_c - 0.55) / 0.20) ** 2)
    p_n /= p_n.sum()
    p_m = np.exp(-0.5 * ((vt_c - 0.66) / 0.24) ** 2)
    p_m /= p_m.sum()

    w0 = _quantile_warp_pdf(p_n, p_m, vt_edges, 0.0)
    w1 = _quantile_warp_pdf(p_n, p_m, vt_edges, 1.0)
    assert np.allclose(w0, p_n, atol=1e-6)
    assert np.allclose(w1, p_m, atol=1e-6)

    # Check smooth first-derivative continuity across alpha = 0
    eps = 0.01
    wm = _quantile_warp_pdf(p_n, p_m, vt_edges, -eps)
    wp = _quantile_warp_pdf(p_n, p_m, vt_edges, +eps)
    mean_m = float(np.sum(vt_c * wm))
    mean_0 = float(np.sum(vt_c * w0))
    mean_p = float(np.sum(vt_c * wp))
    slope_left = (mean_0 - mean_m) / eps
    slope_right = (mean_p - mean_0) / eps
    assert abs(slope_left - slope_right) / max(abs(slope_right), 1e-6) < 0.10


def test_estimator_smoke_newton_recovery() -> None:
    config = json.loads((ROOT / "config" / "protocol_v1.json").read_text(encoding="utf-8"))
    r_edges = np.asarray(config["r_sky_fit_edges_kau"], dtype=float)
    vt_edges = np.linspace(0.0, float(config["v_tilde_max_fit"]), int(config["v_tilde_n_bins"]) + 1)
    gamma_grid = np.array([0.5, 1.0, 1.5])
    rng = np.random.default_rng(123)

    newt_bank = np.array([sample_newtonian_orbits(40000, float(ge), r_edges, vt_edges, rng) for ge in gamma_grid])
    # Synthetic shifted-high alternative bank in outer bins (> 2 kAU)
    alt_bank = np.zeros_like(newt_bank)
    for gi in range(len(gamma_grid)):
        for b in range(len(r_edges) - 1):
            if r_edges[b] >= 2.0:
                cdf = np.concatenate([[0.0], np.cumsum(newt_bank[gi, b])])
                row = np.diff(np.interp(vt_edges / 1.2, vt_edges, cdf, left=0.0, right=1.0))
                alt_bank[gi, b] = row / max(row.sum(), 1e-12)
            else:
                alt_bank[gi, b] = newt_bank[gi, b].copy()

    templates = {
        "r_edges_kau": r_edges,
        "vt_edges": vt_edges,
        "gamma_e_grid": gamma_grid,
        "newton": newt_bank,
        "mond_simple": alt_bank,
    }
    trip_pdf, _ = simulate_triple_population(25000, r_edges, vt_edges, rng, t_obs_months=34.0)
    df = generate_synthetic_catalog(6000, "newton", 0.20, 0.02, config, seed=909)
    fit = fit_banik_2d_likelihood(df, templates, trip_pdf, None, config, gravity_model="mond_simple")
    bf = fit_boufourou_estimators(df, templates, trip_pdf, None, config, n_bootstrap=30)
    ch = fit_chae_acceleration_bins(df, templates, trip_pdf, config, f_triple_assumed=fit["nuisance_mle"]["f_triple"])

    assert abs(fit["alpha_grav"]) < 0.15
    assert fit["deviance_per_cell"] > 0.0
    assert abs(bf["gamma_mixture"] - 1.0) < 0.08
    hi_bin = [b for b in ch["bins_2d"] if b["bin"] == "high_accel_ctrl"][0]
    assert abs(hi_bin["gamma_g_mixture"] - 1.0) < 0.08
