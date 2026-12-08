"""Tests for QUMOND interpolating laws, multipole field, and orbit integration."""
from __future__ import annotations

import numpy as np

from wb_gravity.gravity_models import (
    QumondAxisymmetricField,
    analytic_asymptotes,
    integrate_qumond_orbits,
    nu_newton,
    nu_qumond_fast,
    nu_simple,
    nu_standard,
    sample_newtonian_orbits,
    solve_newtonian_external_field,
)


def test_banik_eq14_and_eq37_asymptotes() -> None:
    a0 = 1.2e-10
    g_e = 1.785 * a0
    g_ne_s = solve_newtonian_external_field(nu_simple, a0, g_e)
    asy_s = analytic_asymptotes(nu_simple, a0, g_ne_s)
    assert abs(g_ne_s / a0 - 1.1441) < 5e-4
    assert abs(asy_s["eta_inf_qumond"] - 1.4228) < 1e-3

    a_star = 8.4521e-11
    g_ne_f = solve_newtonian_external_field(nu_qumond_fast, a_star, g_e)
    asy_f = analytic_asymptotes(nu_qumond_fast, a_star, g_ne_f)
    assert abs(asy_f["eta_inf_qumond"] - 1.0268) < 1e-3


def test_multipole_field_matches_asymptote_at_large_r() -> None:
    a0 = 1.2e-10
    g_e = 1.785 * a0
    g_ne = solve_newtonian_external_field(nu_simple, a0, g_e)
    field = QumondAxisymmetricField(nu_simple, a0, g_ne)

    mu = np.linspace(-1.0, 1.0, 2001)
    r = 30.0
    pos = np.column_stack([r * np.sqrt(1.0 - mu**2), np.zeros_like(mu), r * mu])
    acc = field.accel_cartesian(pos)
    r_hat = pos / r
    eta_num = float((-np.sum(acc * r_hat, axis=-1) * (r**2)).mean())
    assert abs(eta_num - field.eta_inf_qumond) < 3e-3


def test_newtonian_orbit_sampling_and_qumond_energy_conservation() -> None:
    rng = np.random.default_rng(42)
    r_edges = np.array([0.5, 2.0, 10.0, 30.0])
    vt_edges = np.linspace(0.0, 5.0, 51)
    n_pdf = sample_newtonian_orbits(15000, 1.0, r_edges, vt_edges, rng)
    assert n_pdf.shape == (3, 50)
    assert np.allclose(n_pdf.sum(axis=1), 1.0, atol=1e-6)

    # Newtonian field control check inside QUMOND integrator
    a0 = 1.2e-10
    field_n = QumondAxisymmetricField(nu_newton, a0, 1.785 * a0)
    q_pdf, diag = integrate_qumond_orbits(
        field_n, a0, 500, 1.0, r_edges, vt_edges, rng, n_steps=600, n_snapshots=4
    )
    assert diag["n_nonfinite"] == 0
    assert diag["median_rel_energy_drift"] < 2e-4
    assert q_pdf.shape == (3, 50)


def test_qumond_simple_potential_gradient_and_pericenter_conservation() -> None:
    a0 = 1.2e-10
    g_e = 1.785 * a0
    g_ne = solve_newtonian_external_field(nu_simple, a0, g_e)
    field = QumondAxisymmetricField(nu_simple, a0, g_ne)

    pos = np.array([[1.0, 0.0, 0.5]])
    acc = field.accel_cartesian(pos)[0]
    eps = 1e-5
    grad_phi = np.zeros(3)
    for k in range(3):
        dp = np.zeros(3)
        dp[k] = eps
        p1, p2 = pos + dp, pos - dp
        r1, r2 = float(np.linalg.norm(p1)), float(np.linalg.norm(p2))
        ph1 = float(field.potential(np.array([r1]), np.array([p1[0, 2] / r1]))[0])
        ph2 = float(field.potential(np.array([r2]), np.array([p2[0, 2] / r2]))[0])
        grad_phi[k] = (ph1 - ph2) / (2.0 * eps)
    assert np.allclose(acc, -grad_phi, atol=1e-2)

    rng = np.random.default_rng(123)
    r_edges = np.array([0.5, 2.0, 10.0, 30.0])
    vt_edges = np.linspace(0.0, 5.0, 51)
    vt_c = 0.5 * (vt_edges[:-1] + vt_edges[1:])
    q_pdf, diag = integrate_qumond_orbits(field, a0, 1000, 1.0, r_edges, vt_edges, rng)
    assert diag["n_nonfinite"] == 0
    assert diag["median_rel_energy_drift"] < 1e-3
    assert diag["p95_rel_energy_drift"] < 2e-2
    assert float(q_pdf[:, vt_c > 2.0].sum()) == 0.0


def test_nu_standard_limits_and_aqual_boost_ratio() -> None:
    assert abs(float(nu_standard(1e6)) - 1.0) < 1e-10
    x_deep = 1e-6
    assert abs(float(nu_standard(x_deep)) * np.sqrt(x_deep) - 1.0) < 1e-5

    a0 = 1.2e-10
    g_ne = solve_newtonian_external_field(nu_simple, a0, 1.785 * a0)
    asy = analytic_asymptotes(nu_simple, a0, g_ne)
    ratio = (asy["v_boost_aqual"] - 1.0) / (asy["v_boost_qumond"] - 1.0)
    assert 0.94 < ratio < 0.98

    # Curl-free phantom-rescaled AQUAL field matches Banik Eq. 38 asymptote at large r
    c_aq = (asy["eta_inf_aqual"] - 1.0) / (asy["eta_inf_qumond"] - 1.0)
    field_aq = QumondAxisymmetricField(nu_simple, a0, g_ne, phantom_scale=c_aq)
    mu = np.linspace(-1.0, 1.0, 2001)
    r = 30.0
    pos = np.column_stack([r * np.sqrt(1.0 - mu**2), np.zeros_like(mu), r * mu])
    acc = field_aq.accel_cartesian(pos)
    r_hat = pos / r
    eta_num = float((-np.sum(acc * r_hat, axis=-1) * (r**2)).mean())
    assert abs(eta_num - asy["eta_inf_aqual"]) < 3e-3


def test_crn_matched_verlet_qumond_fast_ordering() -> None:
    a0 = 1.2e-10
    g_e = 1.785 * a0
    r_edges = np.array([0.5, 2.0, 6.0, 30.0])
    vt_edges = np.linspace(0.0, 5.0, 101)

    field_n = QumondAxisymmetricField(nu_newton, a0, g_e)
    pn, _ = integrate_qumond_orbits(
        field_n, a0, 8000, 1.6, r_edges, vt_edges, np.random.default_rng(777), m_tot_msun="empirical"
    )
    a_f = 8.4521e-11
    g_ne_f = solve_newtonian_external_field(nu_qumond_fast, a_f, g_e)
    field_f = QumondAxisymmetricField(nu_qumond_fast, a_f, g_ne_f)
    pf, _ = integrate_qumond_orbits(
        field_f, a_f, 8000, 1.6, r_edges, vt_edges, np.random.default_rng(777), m_tot_msun="empirical"
    )

    med_n = [float(np.interp(0.5, np.concatenate([[0.0], np.cumsum(pn[b])]), vt_edges)) for b in range(3)]
    med_f = [float(np.interp(0.5, np.concatenate([[0.0], np.cumsum(pf[b])]), vt_edges)) for b in range(3)]
    ratio_ctrl = med_f[0] / med_n[0]
    ratio_wide = med_f[2] / med_n[2]
    assert 0.996 <= ratio_ctrl <= 1.005
    assert 1.005 <= ratio_wide <= 1.022
