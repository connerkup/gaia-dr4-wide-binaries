"""Synthetic injection-recovery mock generator for Stage 1 pipeline validation."""
from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from wb_gravity.catalog import AU_M, G_SI, MSUN_KG
from wb_gravity.estimators import (
    fit_banik_2d_likelihood,
    fit_boufourou_estimators,
    fit_chae_acceleration_bins,
    scan_mass_binned_onset,
)
from wb_gravity.gravity_models import (
    NU_REGISTRY,
    QumondAxisymmetricField,
    integrate_qumond_orbits,
    sample_newtonian_orbits,
    solve_newtonian_external_field,
)
from wb_gravity.triples import simulate_triple_population


def _sample_from_2d_pdf(
    pdf: np.ndarray,
    r_edges: np.ndarray,
    vt_edges: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample continuous (r_sky_kau, v_tilde) pairs from a 2D (r, vt) probability grid."""
    # Draw r_sky roughly following Gaia wide-binary separation distribution (~ r^-0.6 in log r)
    log_r = rng.uniform(math.log(r_edges[0]), math.log(r_edges[-1]), size=n_samples)
    r_sky = np.exp(log_r)
    r_idx = np.clip(np.searchsorted(r_edges, r_sky, side="right") - 1, 0, len(r_edges) - 2)

    vt = np.zeros(n_samples, dtype=float)
    dvt = float(vt_edges[1] - vt_edges[0])
    for b in range(len(r_edges) - 1):
        m = r_idx == b
        k = int(m.sum())
        if k == 0:
            continue
        p_row = np.maximum(pdf[b], 0.0)
        p_row = p_row / max(float(p_row.sum()), 1e-12)
        bins_chosen = rng.choice(len(p_row), size=k, p=p_row)
        vt[m] = vt_edges[bins_chosen] + rng.uniform(0.0, dvt, size=k)
    return r_sky, vt


def generate_synthetic_catalog(
    n_pairs: int,
    gravity_model: str,
    f_triple: float,
    f_chance_10kau: float,
    config: Dict[str, Any],
    seed: int = 1001,
    gamma_e: float = 1.0,
) -> pd.DataFrame:
    """Generate an independent synthetic wide-binary catalog with Ricean noise & triples."""
    rng = np.random.default_rng(seed)
    r_edges = np.asarray(config["r_sky_fit_edges_kau"], dtype=float)
    vt_edges = np.linspace(0.0, float(config["v_tilde_max_fit"]), int(config["v_tilde_n_bins"]) + 1)

    a_slope = float(config.get("semi_major_axis_slope", -1.6))
    # Independent orbit simulation (separate seed from template bank)
    if gravity_model == "newton":
        wb_pdf = sample_newtonian_orbits(1_000_000, gamma_e, r_edges, vt_edges, rng, a_slope=a_slope)
    else:
        a_scale = float(config["models"][gravity_model]["a_m_s2"])
        efe_cfg = config["galactic_efe"]
        g_e = float(efe_cfg["g_e_over_a0"]) * float(efe_cfg["a0_m_s2"])
        nu = NU_REGISTRY[gravity_model]
        g_ne = solve_newtonian_external_field(nu, a_scale, g_e)
        field = QumondAxisymmetricField(nu, a_scale, g_ne)
        wb_pdf, _ = integrate_qumond_orbits(field, a_scale, 40000, gamma_e, r_edges, vt_edges, rng, a_slope=a_slope)

    trip_pdf, _ = simulate_triple_population(
        60000,
        r_edges,
        vt_edges,
        rng,
        t_obs_months=float(config["t_obs_months_dr3"]),
        ruwe_max=float(config["ruwe_max"]),
        a_slope=a_slope,
    )

    # Assign component types per radial bin
    log_r = rng.uniform(math.log(r_edges[0]), math.log(r_edges[-1]), size=n_pairs)
    r_sky = np.exp(log_r)
    r_idx = np.clip(np.searchsorted(r_edges, r_sky, side="right") - 1, 0, len(r_edges) - 2)
    r_centers = np.sqrt(r_edges[:-1] * r_edges[1:])
    dvt = float(vt_edges[1] - vt_edges[0])

    vt_true = np.zeros(n_pairs, dtype=float)
    is_triple = np.zeros(n_pairs, dtype=bool)
    is_chance = np.zeros(n_pairs, dtype=bool)

    for b in range(len(r_edges) - 1):
        m = r_idx == b
        k = int(m.sum())
        if k == 0:
            continue
        p_ch_b = min(f_chance_10kau * (r_centers[b] / 10.0) ** 1.5, 0.40)
        p_tr_b = f_triple * (1.0 - p_ch_b)
        u = rng.uniform(size=k)
        ch_m = u < p_ch_b
        tr_m = (u >= p_ch_b) & (u < p_ch_b + p_tr_b)
        wb_m = ~(ch_m | tr_m)

        idxs = np.where(m)[0]
        if np.any(wb_m):
            pw = wb_pdf[b] / max(float(wb_pdf[b].sum()), 1e-12)
            c = rng.choice(len(pw), size=int(wb_m.sum()), p=pw)
            vt_true[idxs[wb_m]] = vt_edges[c] + rng.uniform(0.0, dvt, size=int(wb_m.sum()))
        if np.any(tr_m):
            pt = trip_pdf[b] / max(float(trip_pdf[b].sum()), 1e-12)
            c = rng.choice(len(pt), size=int(tr_m.sum()), p=pt)
            vt_true[idxs[tr_m]] = vt_edges[c] + rng.uniform(0.0, dvt, size=int(tr_m.sum()))
            is_triple[idxs[tr_m]] = True
        if np.any(ch_m):
            # Chance alignments rise in phase space; sample linearly weighted v_tilde in [0, 5]
            u_ch = rng.uniform(size=int(ch_m.sum()))
            vt_true[idxs[ch_m]] = float(config["v_tilde_max_fit"]) * np.sqrt(u_ch)
            is_chance[idxs[ch_m]] = True

    # Realistic measurement noise in 2D tangent plane
    sigma_vt = np.clip(0.012 + 0.002 * r_sky, 0.01, 0.085)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n_pairs)
    vx = vt_true * np.cos(phi) + rng.normal(0.0, sigma_vt)
    vy = vt_true * np.sin(phi) + rng.normal(0.0, sigma_vt)
    vt_obs = np.clip(np.hypot(vx, vy), 0.0, float(config["v_tilde_max_fit"]) - 1e-4)

    m_tot = rng.uniform(0.75, 2.25, size=n_pairs)
    g_n = G_SI * (m_tot * MSUN_KG) / ((r_sky * 1000.0 * AU_M) ** 2)

    return pd.DataFrame(
        {
            "r_sky_kau": r_sky,
            "v_tilde": vt_obs,
            "sigma_v_tilde": sigma_vt,
            "mass_tot": m_tot,
            "g_n_m_s2": g_n,
            "dual_rv_3d": False,
            "v_tilde_3d": np.nan,
            "is_triple_truth": is_triple,
            "is_chance_truth": is_chance,
        }
    )


def run_mock_suite(
    templates: Dict[str, Any],
    triple_pdf: np.ndarray,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Run all 4 estimators across 4 synthetic scenarios and verify recovery gates."""
    scenarios = [
        ("newton_clean", "newton", 0.0, 0.0, 0.0, 1.0, 501),
        ("newton_contaminated", "newton", 0.25, 0.03, 0.0, 1.0, 502),
        ("qumond_fast_contaminated", "qumond_fast", 0.20, 0.03, 0.069, 1.027, 503),
        ("mond_simple_contaminated", "mond_simple", 0.20, 0.03, 1.0, 1.423, 504),
    ]

    results: Dict[str, Any] = {}
    for name, grav, f_tr, f_ch, exp_alpha, exp_gamma, seed in scenarios:
        df = generate_synthetic_catalog(
            n_pairs=15000,
            gravity_model=grav,
            f_triple=f_tr,
            f_chance_10kau=f_ch,
            config=config,
            seed=seed,
        )
        banik = fit_banik_2d_likelihood(df, templates, triple_pdf, None, config, gravity_model="mond_simple")
        bouf = fit_boufourou_estimators(df, templates, triple_pdf, None, config, n_bootstrap=100)
        chae = fit_chae_acceleration_bins(df, templates, triple_pdf, config, f_triple_assumed=banik["nuisance_mle"]["f_triple"])
        k37 = scan_mass_binned_onset(df, config)

        # Pull z-score against expected alpha_grav using the side pointing toward exp_alpha
        sig_exp = banik["err_plus"] if exp_alpha > banik["alpha_grav"] else banik["err_minus"]
        z_vs_truth = (banik["alpha_grav"] - exp_alpha) / max(sig_exp, 1e-4)

        results[name] = {
            "truth": {
                "gravity_model": grav,
                "f_triple": f_tr,
                "f_chance_10kau": f_ch,
                "expected_alpha_simple": exp_alpha,
                "expected_gamma_low_accel": exp_gamma,
            },
            "banik_2d": {k: v for k, v in banik.items() if not k.startswith("profile_") and k != "best_fit_pdf"},
            "boufourou": bouf,
            "chae": chae,
            "k37_onset": k37,
            "z_alpha_vs_truth": float(z_vs_truth),
        }

    # Explicit Stage 1 recovery gates
    nc = results["newton_contaminated"]
    ms = results["mond_simple_contaminated"]
    gates = {
        "newton_clean_alpha_ok": abs(results["newton_clean"]["z_alpha_vs_truth"]) <= 2.5,
        "newton_contam_alpha_ok": abs(nc["z_alpha_vs_truth"]) <= 2.5,
        "newton_contam_gamma_mix_ok": abs(nc["boufourou"]["gamma_mixture"] - 1.0) <= 0.04,
        "newton_contam_shows_triple_median_bias": (
            nc["boufourou"]["gamma_naive_median"] > nc["boufourou"]["gamma_mixture"]
        ),
        "mond_simple_alpha_ok": abs(ms["z_alpha_vs_truth"]) <= 2.5,
        "mond_simple_excludes_newton_gt5sig": abs(ms["banik_2d"]["z_newton"]) > 5.0,
    }
    return {"scenarios": results, "gates": gates, "all_gates_passed": all(gates.values())}
