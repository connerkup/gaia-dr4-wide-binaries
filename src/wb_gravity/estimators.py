"""Statistical estimators: Banik 2D likelihood, Boufourou mixture/truncated, Chae bins, K37 onset."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize, minimize_scalar
from scipy.special import i0e
from scipy.stats import chi2

from wb_gravity.catalog import AU_M, G_SI, MSUN_KG
from wb_gravity.gravity_models import (
    E_MAX,
    _random_rotation_matrices,
    solve_kepler_mean_anomaly,
)


def _convolve_rows(pdf: np.ndarray, vt_edges: np.ndarray, sigma_vt_per_bin: np.ndarray) -> np.ndarray:
    """Convolve each radial bin's v_tilde PDF with exact 2D Ricean velocity measurement error."""
    vt_c = 0.5 * (vt_edges[:-1] + vt_edges[1:])
    dvt = float(vt_edges[1] - vt_edges[0])
    v_obs = vt_c[:, None]
    v_true = vt_c[None, :]
    out = np.zeros_like(pdf)
    for i in range(pdf.shape[0]):
        sig = float(sigma_vt_per_bin[i])
        if sig < 1e-4:
            row = pdf[i].copy()
        else:
            sig2 = sig * sig
            arg = (v_obs * v_true) / sig2
            kernel = (v_obs / sig2) * np.exp(-0.5 * ((v_obs - v_true) ** 2) / sig2) * i0e(arg) * dvt
            col_sums = np.maximum(kernel.sum(axis=0, keepdims=True), 1e-15)
            kernel /= col_sums
            row = kernel @ pdf[i]
        s = float(row.sum())
        out[i] = row / s if s > 0 else np.full_like(row, 1.0 / len(row))
    return out


def _interp_template(bank: np.ndarray, gamma_grid: np.ndarray, gamma_e: float) -> np.ndarray:
    """Linearly interpolate (G, R, V) template bank along eccentricity index gamma_e."""
    ge = float(np.clip(gamma_e, gamma_grid[0], gamma_grid[-1]))
    idx = int(np.searchsorted(gamma_grid, ge, side="right")) - 1
    idx = max(0, min(idx, len(gamma_grid) - 2))
    t = (ge - gamma_grid[idx]) / max(float(gamma_grid[idx + 1] - gamma_grid[idx]), 1e-9)
    return (1.0 - t) * bank[idx] + t * bank[idx + 1]


def _chance_pdf_from_bg(
    chance_bg: Optional[pd.DataFrame],
    r_edges: np.ndarray,
    vt_edges: np.ndarray,
) -> np.ndarray:
    """Build smooth empirical chance-alignment (r_sky, v_tilde) PDF from shifted-sky pairs."""
    n_r = len(r_edges) - 1
    n_v = len(vt_edges) - 1
    if chance_bg is not None and len(chance_bg) >= 30:
        hist, _, _ = np.histogram2d(
            chance_bg["r_sky_kau"].to_numpy(dtype=float),
            chance_bg["v_tilde"].to_numpy(dtype=float),
            bins=[r_edges, vt_edges],
        )
        # Smooth along v_tilde and enforce rising ~v_tilde phase-space prior where counts are sparse
        hist = gaussian_filter1d(hist + 0.15, sigma=1.5, axis=1)
    else:
        # Phase-space uniform 2D random velocity distribution P(v_tilde) ~ v_tilde
        vc = 0.5 * (vt_edges[:-1] + vt_edges[1:])
        hist = np.broadcast_to(vc[None, :], (n_r, n_v)).copy()
    return hist / np.maximum(hist.sum(axis=1, keepdims=True), 1e-12)


def _sigma_from_profile(grid_x: np.ndarray, logl: np.ndarray) -> Tuple[float, float, float]:
    """Extract peak and asymmetric 1-sigma (Delta ln L = -0.5) errors from profile curve."""
    idx_best = int(np.argmax(logl))
    x_best = float(grid_x[idx_best])
    ll_max = float(logl[idx_best])
    target = ll_max - 0.5

    err_minus = float(x_best - grid_x[0])
    for k in range(idx_best, 0, -1):
        if logl[k] >= target and logl[k - 1] < target:
            frac = (target - logl[k - 1]) / max(float(logl[k] - logl[k - 1]), 1e-12)
            x_lo = float(grid_x[k - 1] + frac * (grid_x[k] - grid_x[k - 1]))
            err_minus = float(x_best - x_lo)
            break

    err_plus = float(grid_x[-1] - x_best)
    for k in range(idx_best, len(grid_x) - 1):
        if logl[k] >= target and logl[k + 1] < target:
            frac = (logl[k] - target) / max(float(logl[k] - logl[k + 1]), 1e-12)
            x_hi = float(grid_x[k] + frac * (grid_x[k + 1] - grid_x[k]))
            err_plus = float(x_hi - x_best)
            break

    return x_best, max(err_plus, 1e-4), max(err_minus, 1e-4)


def _quantile_warp_pdf(
    p_n: np.ndarray,
    p_m: np.ndarray,
    vt_edges: np.ndarray,
    alpha: float,
    eps_floor: float = 1e-10,
) -> np.ndarray:
    """Interpolate smoothly between p_n (alpha=0) and p_m (alpha=1) via 1D optimal-transport quantile warping."""
    if abs(alpha) < 1e-12:
        p = np.maximum(p_n, eps_floor)
        return p / max(float(p.sum()), 1e-12)
    if abs(alpha - 1.0) < 1e-12:
        p = np.maximum(p_m, eps_floor)
        return p / max(float(p.sum()), 1e-12)

    pn = np.maximum(p_n, 1e-12)
    pn /= float(pn.sum())
    pm = np.maximum(p_m, 1e-12)
    pm /= float(pm.sum())

    cdf_n = np.concatenate([[0.0], np.cumsum(pn)])
    cdf_n[-1] = 1.0
    cdf_m = np.concatenate([[0.0], np.cumsum(pm)])
    cdf_m[-1] = 1.0

    # Exact union of CDF probability knots preserves every bin and tail without grid aliasing
    u = np.unique(np.concatenate([cdf_n, cdf_m]))
    q_n = np.interp(u, cdf_n, vt_edges)
    q_m = np.interp(u, cdf_m, vt_edges)
    q_a = np.maximum((1.0 - alpha) * q_n + alpha * q_m, 0.0)
    q_a[0] = 0.0
    q_a = np.maximum.accumulate(q_a)

    cdf_a = np.interp(vt_edges, q_a, u, left=0.0, right=1.0)
    cdf_a[0] = 0.0
    cdf_a[-1] = 1.0
    p_wb = np.maximum(np.diff(cdf_a), eps_floor)
    return p_wb / max(float(p_wb.sum()), 1e-12)


def fit_banik_2d_likelihood(
    pairs: pd.DataFrame,
    templates: Dict[str, Any],
    triple_pdf: np.ndarray,
    chance_bg: Optional[pd.DataFrame],
    config: Dict[str, Any],
    gravity_model: str = "mond_simple",
    allow_monotonic_ge_slope: bool = False,
    allow_free_ge_slope: bool = False,
) -> Dict[str, Any]:
    """Fit Banik-style 2D (r_sky, v_tilde) forward-model likelihood for alpha_grav."""
    r_edges = np.asarray(templates["r_edges_kau"], dtype=float)
    vt_edges = np.asarray(templates["vt_edges"], dtype=float)
    gamma_grid = np.asarray(templates["gamma_e_grid"], dtype=float)

    r_vals = pairs["r_sky_kau"].to_numpy(dtype=float)
    vt_vals = pairs["v_tilde"].to_numpy(dtype=float)
    svt_vals = pairs["sigma_v_tilde"].to_numpy(dtype=float)

    counts, _, _ = np.histogram2d(r_vals, vt_vals, bins=[r_edges, vt_edges])
    sigma_per_bin = np.zeros(len(r_edges) - 1, dtype=float)
    for b in range(len(r_edges) - 1):
        m = (r_vals >= r_edges[b]) & (r_vals < r_edges[b + 1])
        sigma_per_bin[b] = float(np.median(svt_vals[m])) if np.any(m) else 0.03

    r_centers = np.sqrt(r_edges[:-1] * r_edges[1:])
    r_pivot = np.clip((np.log10(r_centers) - np.log10(2.0)) / (np.log10(30.0) - np.log10(2.0)), 0.0, 1.0)

    trip_conv = _convolve_rows(triple_pdf, vt_edges, sigma_per_bin)
    chance_pdf = _chance_pdf_from_bg(chance_bg, r_edges, vt_edges)

    newt_conv = np.array([_convolve_rows(templates["newton"][i], vt_edges, sigma_per_bin) for i in range(len(gamma_grid))])
    alt_conv = np.array(
        [_convolve_rows(templates[gravity_model][i], vt_edges, sigma_per_bin) for i in range(len(gamma_grid))]
    )

    eps_floor = 1e-10
    ge_max = float(gamma_grid[-1])
    if gravity_model == "qumond_fast":
        alpha_lo, alpha_hi, n_alpha = -4.00, 4.00, 161
    elif gravity_model == "mond_standard":
        alpha_lo, alpha_hi, n_alpha = -2.50, 2.50, 201
    else:
        alpha_lo, alpha_hi, n_alpha = -0.50, 1.50, 161

    def _model_pdf(alpha: float, f_trip: float, ge_base: float, delta_ge: float, f_ch: float) -> np.ndarray:
        pdf_bin = np.zeros_like(counts, dtype=float)
        for b in range(len(r_edges) - 1):
            ge_b = float(np.clip(ge_base + delta_ge * float(r_pivot[b]), 0.0, ge_max))
            p_n = _interp_template(newt_conv, gamma_grid, ge_b)[b]
            p_m = _interp_template(alt_conv, gamma_grid, ge_b)[b]
            p_wb = _quantile_warp_pdf(p_n, p_m, vt_edges, alpha, eps_floor=eps_floor)
            w_ch_b = float(np.clip(f_ch * (r_centers[b] / 10.0) ** 1.5, 0.0, 0.45))
            w_tr_b = float(np.clip(f_trip, 0.0, 0.60)) * (1.0 - w_ch_b)
            w_wb_b = max(1.0 - w_ch_b - w_tr_b, 0.0)
            row = w_wb_b * p_wb + w_tr_b * trip_conv[b] + w_ch_b * chance_pdf[b]
            pdf_bin[b] = np.maximum(row, eps_floor)
            pdf_bin[b] /= pdf_bin[b].sum()
        return pdf_bin

    def _neg_ll(alpha: float, nuis: np.ndarray) -> float:
        ft = float(np.clip(nuis[0], 0.0, 0.55))
        ge = float(np.clip(nuis[1], 0.0, ge_max))
        fc = float(np.clip(nuis[2], 0.0, 0.25))
        if allow_free_ge_slope:
            dge = float(np.clip(nuis[3], -1.5, 0.80))
        elif allow_monotonic_ge_slope:
            dge = float(np.clip(nuis[3], 0.0, 0.60))
        else:
            dge = 0.0
        a_c = float(np.clip(alpha, alpha_lo, alpha_hi + 0.05))
        p = _model_pdf(a_c, ft, ge, dge, fc)
        return -float(np.sum(counts * np.log(p)))

    if allow_free_ge_slope:
        nuis0_init = np.array([0.20, 1.5, 0.02, -0.3])
        nuis_bounds = [(0.0, 0.55), (0.0, ge_max), (0.0, 0.25), (-1.5, 0.80)]
    elif allow_monotonic_ge_slope:
        nuis0_init = np.array([0.20, 1.2, 0.02, 0.15])
        nuis_bounds = [(0.0, 0.55), (0.0, ge_max), (0.0, 0.25), (0.0, 0.60)]
    else:
        nuis0_init = np.array([0.20, 1.2, 0.02])
        nuis_bounds = [(0.0, 0.55), (0.0, ge_max), (0.0, 0.25)]

    mle_starts = [
        minimize(
            lambda th: _neg_ll(float(th[0]), th[1:]),
            np.concatenate([[a0], nuis0_init]),
            method="Powell",
            bounds=[(alpha_lo, alpha_hi + 0.05)] + nuis_bounds,
        )
        for a0 in (0.05, 0.95)
    ]
    res_mle = min(mle_starts, key=lambda r: float(r.fun))
    best_nuis_mle = res_mle.x[1:].copy()

    # Profile likelihood over fine alpha_grav grid using bounded Powell (exact 0.0 and 1.0 knots)
    alpha_grid = np.linspace(alpha_lo, alpha_hi, n_alpha)
    prof_ll = np.zeros_like(alpha_grid)
    prof_nuis = np.zeros((len(alpha_grid), len(nuis0_init)), dtype=float)
    nuis_cur = best_nuis_mle.copy()
    for ai, a_val in enumerate(alpha_grid):
        r_p = minimize(
            lambda nuis: _neg_ll(float(a_val), nuis),
            nuis_cur,
            method="Powell",
            bounds=nuis_bounds,
        )
        prof_ll[ai] = -float(r_p.fun)
        prof_nuis[ai] = r_p.x
        nuis_cur = r_p.x

    alpha_best, err_plus, err_minus = _sigma_from_profile(alpha_grid, prof_ll)

    idx_best = int(np.argmax(prof_ll))
    ll_max = float(prof_ll[idx_best])
    ll_0 = float(prof_ll[int(np.argmin(np.abs(alpha_grid - 0.0)))])
    ll_1 = float(prof_ll[int(np.argmin(np.abs(alpha_grid - 1.0)))])
    best_nuis = prof_nuis[idx_best]
    z_newton = math.copysign(math.sqrt(max(2.0 * (ll_max - ll_0), 0.0)), alpha_best)
    z_alt = math.copysign(math.sqrt(max(2.0 * (ll_max - ll_1), 0.0)), alpha_best - 1.0)
    z_alt_vs_newton = math.copysign(math.sqrt(max(2.0 * abs(ll_1 - ll_0), 0.0)), ll_1 - ll_0)

    ge_low = float(best_nuis[1])
    delta_ge_best = float(best_nuis[3]) if (allow_monotonic_ge_slope or allow_free_ge_slope) else 0.0
    ge_high = ge_low + delta_ge_best
    best_pdf = _model_pdf(alpha_best, float(best_nuis[0]), ge_low, delta_ge_best, float(best_nuis[2]))
    exp_counts = counts.sum(axis=1, keepdims=True) * best_pdf
    m_nz = counts > 0
    poisson_deviance = float(
        2.0
        * np.sum(
            counts[m_nz] * np.log(counts[m_nz] / np.maximum(exp_counts[m_nz], 1e-12))
            - (counts[m_nz] - exp_counts[m_nz])
        )
    )
    n_nonzero_cells = int(m_nz.sum())
    return {
        "gravity_model": gravity_model,
        "alpha_grav": alpha_best,
        "err_plus": err_plus,
        "err_minus": err_minus,
        "z_newton": z_newton,
        "z_alt_model": z_alt,
        "z_alt_vs_newton": z_alt_vs_newton,
        "ll_max": ll_max,
        "ll_newton": ll_0,
        "ll_alt_model": ll_1,
        "poisson_deviance": poisson_deviance,
        "n_nonzero_cells": n_nonzero_cells,
        "deviance_per_cell": poisson_deviance / max(n_nonzero_cells, 1),
        "nuisance_mle": {
            "f_triple": float(best_nuis[0]),
            "gamma_e_low": ge_low,
            "gamma_e_high": ge_high,
            "f_chance_10kau": float(best_nuis[2]),
        },
        "n_pairs": int(len(pairs)),
        "profile_grid": alpha_grid.tolist(),
        "profile_logl": prof_ll.tolist(),
        "best_fit_pdf": best_pdf.tolist(),
    }


def fit_boufourou_estimators(
    pairs: pd.DataFrame,
    templates: Dict[str, Any],
    triple_pdf: np.ndarray,
    chance_bg: Optional[pd.DataFrame],
    config: Dict[str, Any],
    n_bootstrap: int = 200,
) -> Dict[str, Any]:
    """Compute Boufourou (2026) naive-median, tail-truncated, and mixture gamma estimators."""
    r_edges = np.asarray(templates["r_edges_kau"], dtype=float)
    vt_edges = np.asarray(templates["vt_edges"], dtype=float)
    gamma_grid = np.asarray(templates["gamma_e_grid"], dtype=float)

    ctrl_lo, ctrl_hi = [float(x) for x in config["control_bin_kau"]]
    test_lo, test_hi = [float(x) for x in config["test_bin_kau"]]
    vt_trunc = float(config["v_tilde_max_trunc"])

    r_vals = pairs["r_sky_kau"].to_numpy(dtype=float)
    vt_vals = pairs["v_tilde"].to_numpy(dtype=float)
    gn_vals = pairs["g_n_m_s2"].to_numpy(dtype=float)

    ctrl_mask = (r_vals >= ctrl_lo) & (r_vals < ctrl_hi)
    test_mask = (r_vals >= test_lo) & (r_vals <= test_hi) & (gn_vals < 2e-10)

    # 1. Naive full-median ratio squared: gamma = (med(v_tilde_test) / med(v_tilde_ctrl))^2
    med_ctrl = float(np.median(vt_vals[ctrl_mask])) if np.any(ctrl_mask) else 0.72
    med_test = float(np.median(vt_vals[test_mask])) if np.any(test_mask) else med_ctrl
    gamma_naive = (med_test / max(med_ctrl, 1e-6)) ** 2

    # 2. Tail-truncated core estimator (v_tilde <= vt_trunc)
    ctrl_core = vt_vals[ctrl_mask & (vt_vals <= vt_trunc)]
    test_core = vt_vals[test_mask & (vt_vals <= vt_trunc)]
    core_ctrl = float(np.median(ctrl_core)) if len(ctrl_core) >= 20 else med_ctrl
    core_test = float(np.median(test_core)) if len(test_core) >= 20 else core_ctrl
    gamma_trunc = (core_test / max(core_ctrl, 1e-6)) ** 2

    # 3. Mixture likelihood in low-acceleration bins (fitting gamma_eff, f_triple, gamma_e, f_ch)
    test_bin_idx = [i for i in range(len(r_edges) - 1) if r_edges[i] >= test_lo - 1e-6]
    sigma_per_bin = np.zeros(len(r_edges) - 1, dtype=float)
    svt_vals = pairs["sigma_v_tilde"].to_numpy(dtype=float)
    for b in range(len(r_edges) - 1):
        m = (r_vals >= r_edges[b]) & (r_vals < r_edges[b + 1])
        sigma_per_bin[b] = float(np.median(svt_vals[m])) if np.any(m) else 0.03

    newt_bank_conv = np.array(
        [_convolve_rows(templates["newton"][i], vt_edges, sigma_per_bin) for i in range(len(gamma_grid))]
    )
    trip_conv = _convolve_rows(triple_pdf, vt_edges, sigma_per_bin)
    chance_pdf = _chance_pdf_from_bg(chance_bg, r_edges, vt_edges)

    counts_test, _, _ = np.histogram2d(r_vals, vt_vals, bins=[r_edges, vt_edges])
    counts_sub = counts_test[test_bin_idx]
    r_centers = np.sqrt(r_edges[:-1] * r_edges[1:])
    ge_max = float(gamma_grid[-1])

    def _mix_neg_ll(gamma_eff: float, f_trip: float, ge: float, f_ch: float, c_mat: np.ndarray) -> float:
        ge_c = float(np.clip(ge, 0.0, ge_max))
        ft_c = float(np.clip(f_trip, 0.0, 0.55))
        fc_c = float(np.clip(f_ch, 0.0, 0.25))
        s_g = math.sqrt(float(np.clip(gamma_eff, 0.70, 1.70)))
        newt_ge = _interp_template(newt_bank_conv, gamma_grid, ge_c)
        ll = 0.0
        for row_k, b in enumerate(test_bin_idx):
            cdf = np.concatenate([[0.0], np.cumsum(newt_ge[b])])
            cdf_scaled = np.interp(vt_edges / s_g, vt_edges, cdf, left=0.0, right=1.0)
            p_wb = np.maximum(np.diff(cdf_scaled), 1e-10)
            p_wb /= p_wb.sum()
            w_ch = float(np.clip(fc_c * (r_centers[b] / 10.0) ** 1.5, 0.0, 0.40))
            w_tr = ft_c * (1.0 - w_ch)
            w_wb = max(1.0 - w_ch - w_tr, 0.0)
            row_p = np.maximum(w_wb * p_wb + w_tr * trip_conv[b] + w_ch * chance_pdf[b], 1e-10)
            row_p /= row_p.sum()
            ll += float(np.sum(c_mat[row_k] * np.log(row_p)))
        return -ll

    # Anchor eccentricity index from the Newtonian 0.5-2.0 kAU control bins first
    ctrl_bin_idx = [i for i in range(len(r_edges) - 1) if r_edges[i + 1] <= ctrl_hi + 1e-6]
    ge_anchor = 1.2
    if ctrl_bin_idx:
        counts_ctrl = counts_test[ctrl_bin_idx]

        def _ctrl_nll(th: np.ndarray) -> float:
            ft_c = float(np.clip(th[0], 0.0, 0.55))
            ge_c = float(np.clip(th[1], 0.0, ge_max))
            newt_c = _interp_template(newt_bank_conv, gamma_grid, ge_c)
            ll_c = 0.0
            for rk, b in enumerate(ctrl_bin_idx):
                row_c = np.maximum((1.0 - ft_c) * newt_c[b] + ft_c * trip_conv[b], 1e-10)
                row_c /= row_c.sum()
                ll_c += float(np.sum(counts_ctrl[rk] * np.log(row_c)))
            return -ll_c

        r_ctrl = minimize(_ctrl_nll, np.array([0.20, 1.1]), method="Powell", bounds=[(0.0, 0.55), (0.0, ge_max)])
        ge_anchor = float(np.clip(r_ctrl.x[1], 0.0, ge_max))

    mix_nuis_bounds = [(0.0, 0.55), (0.0, 0.25)]
    res_mix = minimize(
        lambda th: _mix_neg_ll(float(th[0]), float(th[1]), ge_anchor, float(th[2]), counts_sub),
        np.array([1.0, 0.18, 0.02]),
        method="Powell",
        bounds=[(0.75, 1.65)] + mix_nuis_bounds,
    )

    # Profile error on gamma_mix over 121-point grid
    g_grid = np.linspace(0.75, 1.65, 121)
    g_prof = np.zeros_like(g_grid)
    nuis_g = np.array([float(np.clip(res_mix.x[1], 0.0, 0.55)), float(np.clip(res_mix.x[2], 0.0, 0.25))])
    for gi, gv in enumerate(g_grid):
        rp = minimize(
            lambda nuis: _mix_neg_ll(float(gv), float(nuis[0]), ge_anchor, float(nuis[1]), counts_sub),
            nuis_g,
            method="Powell",
            bounds=mix_nuis_bounds,
        )
        g_prof[gi] = -float(rp.fun)
        nuis_g = rp.x
    gamma_mix, g_err_p, g_err_m = _sigma_from_profile(g_grid, g_prof)
    rp_best = minimize(
        lambda nuis: _mix_neg_ll(gamma_mix, float(nuis[0]), ge_anchor, float(nuis[1]), counts_sub),
        nuis_g,
        method="Powell",
        bounds=mix_nuis_bounds,
    )

    # Bootstrap uncertainties for naive & truncated estimators
    rng = np.random.default_rng(int(config["seed"]) + 7)
    ctrl_idx = np.where(ctrl_mask)[0]
    test_idx = np.where(test_mask)[0]
    b_naive, b_trunc = [], []
    if len(ctrl_idx) >= 20 and len(test_idx) >= 20:
        for _ in range(n_bootstrap):
            c_s = vt_vals[rng.choice(ctrl_idx, size=len(ctrl_idx), replace=True)]
            t_s = vt_vals[rng.choice(test_idx, size=len(test_idx), replace=True)]
            b_naive.append((np.median(t_s) / max(np.median(c_s), 1e-6)) ** 2)
            cc = c_s[c_s <= vt_trunc]
            tc = t_s[t_s <= vt_trunc]
            if len(cc) > 5 and len(tc) > 5:
                b_trunc.append((np.median(tc) / max(np.median(cc), 1e-6)) ** 2)

    return {
        "n_control": int(ctrl_mask.sum()),
        "n_test": int(test_mask.sum()),
        "gamma_naive_median": float(gamma_naive),
        "gamma_naive_err": float(np.std(b_naive)) if b_naive else float("nan"),
        "gamma_tail_truncated": float(gamma_trunc),
        "gamma_trunc_err": float(np.std(b_trunc)) if b_trunc else float("nan"),
        "gamma_mixture": gamma_mix,
        "gamma_mixture_err_plus": g_err_p,
        "gamma_mixture_err_minus": g_err_m,
        "f_triple_fit": float(rp_best.x[0]),
        "gamma_e_fit": ge_anchor,
        "f_chance_10kau_fit": float(rp_best.x[1]),
    }


def _mc_newton_3d_medians(
    sigma_sky_vt: np.ndarray,
    sigma_z_vt: np.ndarray,
    gamma_e: float,
    rng: np.random.Generator,
    n_mc: int = 30000,
) -> Tuple[float, float]:
    """Noise-matched 3D Newtonian Keplerian v_tilde_3d medians (unclipped and <=2.0 clipped)."""
    u_e = rng.uniform(0.0, 1.0, size=n_mc)
    ecc = E_MAX * (u_e ** (1.0 / (1.0 + float(gamma_e))))
    mean_anom = rng.uniform(0.0, 2.0 * np.pi, size=n_mc)
    E = solve_kepler_mean_anomaly(mean_anom, ecc)
    ce, se = np.cos(E), np.sin(E)
    r_rel = 1.0 - ecc * ce
    sq1e = np.sqrt(1.0 - ecc**2)
    pos_orb = np.stack([ce - ecc, sq1e * se, np.zeros_like(E)], axis=-1)
    vel_orb = np.stack([-se, sq1e * ce, np.zeros_like(E)], axis=-1) / r_rel[:, None]
    R = _random_rotation_matrices(rng, n_mc)
    pos_3d = np.einsum("nij,nj->ni", R, pos_orb)
    vel_3d = np.einsum("nij,nj->ni", R, vel_orb)
    r_sky_rel = np.maximum(np.hypot(pos_3d[:, 0], pos_3d[:, 1]), 1e-6)
    vx_t = vel_3d[:, 0] * np.sqrt(r_sky_rel)
    vy_t = vel_3d[:, 1] * np.sqrt(r_sky_rel)
    vz_t = vel_3d[:, 2] * np.sqrt(r_sky_rel)

    idx = rng.integers(0, len(sigma_sky_vt), size=n_mc)
    ss = sigma_sky_vt[idx]
    sz = sigma_z_vt[idx]
    v3_obs = np.sqrt(
        (vx_t + rng.normal(0.0, ss)) ** 2
        + (vy_t + rng.normal(0.0, ss)) ** 2
        + (vz_t + rng.normal(0.0, sz)) ** 2
    )
    med_all = float(np.median(v3_obs))
    clipped = v3_obs[v3_obs <= 2.0]
    med_clip = float(np.median(clipped)) if len(clipped) > 20 else med_all
    return med_all, med_clip


def fit_chae_acceleration_bins(
    pairs: pd.DataFrame,
    templates: Dict[str, Any],
    triple_pdf: np.ndarray,
    config: Dict[str, Any],
    f_triple_assumed: Optional[float] = None,
    chance_bg: Optional[pd.DataFrame] = None,
    gamma_e_assumed: float = 1.4,
    f_chance_assumed: float = 0.03,
) -> Dict[str, Any]:
    """Compute Chae-style 2D raw/core/forward-mixture gamma_g and noise-matched 3D dual-RV Gamma."""
    log_gn = np.log10(np.maximum(pairs["g_n_m_s2"].to_numpy(dtype=float), 1e-14))
    vt = pairs["v_tilde"].to_numpy(dtype=float)
    r_vals = pairs["r_sky_kau"].to_numpy(dtype=float)
    svt = (
        pairs["sigma_v_tilde"].to_numpy(dtype=float)
        if "sigma_v_tilde" in pairs.columns
        else np.full(len(pairs), 0.03, dtype=float)
    )

    r_edges = np.asarray(templates["r_edges_kau"], dtype=float)
    vt_edges = np.asarray(templates["vt_edges"], dtype=float)
    gamma_grid = np.asarray(templates["gamma_e_grid"], dtype=float)
    r_centers = np.sqrt(r_edges[:-1] * r_edges[1:])
    ge_use = float(np.clip(gamma_e_assumed, gamma_grid[0], gamma_grid[-1]))

    sigma_per_bin = np.zeros(len(r_edges) - 1, dtype=float)
    for b in range(len(r_edges) - 1):
        mb = (r_vals >= r_edges[b]) & (r_vals < r_edges[b + 1])
        sigma_per_bin[b] = float(np.median(svt[mb])) if np.any(mb) else 0.03

    newt_ge_conv = _convolve_rows(_interp_template(templates["newton"], gamma_grid, ge_use), vt_edges, sigma_per_bin)
    trip_conv = _convolve_rows(triple_pdf, vt_edges, sigma_per_bin)
    chance_pdf = _chance_pdf_from_bg(chance_bg, r_edges, vt_edges)

    # Reference Newtonian core median from high-acceleration calibration bin [-9.0, -7.5]
    hi_mask = (log_gn >= -9.0) & (log_gn <= -7.5)
    vt_core_ref = float(np.median(vt[(hi_mask) & (vt <= 1.5)])) if np.any(hi_mask & (vt <= 1.5)) else 0.72
    vt_med_ref = float(np.median(vt[hi_mask])) if np.any(hi_mask) else 0.74

    bins_spec = [
        ("low_accel", -11.5, -10.0),
        ("transition", -10.0, -9.0),
        ("high_accel_ctrl", -9.0, -7.5),
    ]
    rows: List[Dict[str, Any]] = []
    rng = np.random.default_rng(int(config["seed"]) + 13)
    f_ch_use = float(np.clip(f_chance_assumed, 0.0, 0.25))
    g_grid = np.linspace(0.75, 1.65, 121)

    for label, lo, hi in bins_spec:
        m = (log_gn >= lo) & (log_gn < hi)
        n = int(m.sum())
        if n < 20:
            rows.append({"bin": label, "log_gn_range": [lo, hi], "n": n, "gamma_g_raw": float("nan")})
            continue
        sub = vt[m]
        gamma_raw = float((np.median(sub) / max(vt_med_ref, 1e-6)) ** 2)
        sub_core = sub[sub <= 1.5]
        gamma_core = float((np.median(sub_core) / max(vt_core_ref, 1e-6)) ** 2) if len(sub_core) >= 10 else gamma_raw

        # Exact per-g_N-bin forward mixture fit over active (r_sky, v_tilde) cells
        c_bin, _, _ = np.histogram2d(r_vals[m], sub, bins=[r_edges, vt_edges])
        active_b = np.where(c_bin.sum(axis=1) > 0)[0]

        def _bin_nll(g_eff: float, f_tr: float, b_list: np.ndarray = active_b, c_m: np.ndarray = c_bin) -> float:
            s_g = math.sqrt(g_eff)
            ll_val = 0.0
            for b in b_list:
                cdf = np.concatenate([[0.0], np.cumsum(newt_ge_conv[b])])
                p_wb = np.maximum(np.diff(np.interp(vt_edges / s_g, vt_edges, cdf, left=0.0, right=1.0)), 1e-10)
                p_wb /= p_wb.sum()
                w_ch = float(np.clip(f_ch_use * (r_centers[b] / 10.0) ** 1.5, 0.0, 0.40))
                w_tr = f_tr * (1.0 - w_ch)
                w_wb = max(1.0 - w_ch - w_tr, 0.0)
                row_p = np.maximum(w_wb * p_wb + w_tr * trip_conv[b] + w_ch * chance_pdf[b], 1e-10)
                row_p /= row_p.sum()
                ll_val += float(np.sum(c_m[b] * np.log(row_p)))
            return -ll_val

        ft_bounds = (
            (max(0.0, float(f_triple_assumed) - 0.12), min(0.55, float(f_triple_assumed) + 0.12))
            if f_triple_assumed is not None
            else (0.0, 0.55)
        )
        prof_g = np.zeros_like(g_grid)
        ft_at_g = np.zeros_like(g_grid)
        for gi, gv in enumerate(g_grid):
            r1 = minimize_scalar(
                lambda ft_v, gv_f=float(gv): _bin_nll(gv_f, float(ft_v)),
                bounds=ft_bounds,
                method="bounded",
            )
            prof_g[gi] = -float(r1.fun)
            ft_at_g[gi] = float(r1.x)
        g_mix_b, g_ep_b, g_em_b = _sigma_from_profile(g_grid, prof_g)
        ft_best_b = float(ft_at_g[int(np.argmax(prof_g))])

        boot = []
        boot_core = []
        for _ in range(150):
            s = rng.choice(sub, size=n, replace=True)
            boot.append((np.median(s) / max(vt_med_ref, 1e-6)) ** 2)
            sc = s[s <= 1.5]
            if len(sc) >= 10:
                boot_core.append((np.median(sc) / max(vt_core_ref, 1e-6)) ** 2)
        rows.append(
            {
                "bin": label,
                "log_gn_range": [lo, hi],
                "n": n,
                "gamma_g_raw": gamma_raw,
                "gamma_g_err": float(np.std(boot)),
                "gamma_g_core_truncated": gamma_core,
                "gamma_g_core_err": float(np.std(boot_core)) if boot_core else float("nan"),
                "gamma_g_mixture": g_mix_b,
                "gamma_g_mixture_err_plus": g_ep_b,
                "gamma_g_mixture_err_minus": g_em_b,
                "f_triple_bin_fit": ft_best_b,
            }
        )

    # 3D dual-RV subsample Gamma = log10(v_3d / v_3d_N_noise_matched_median)
    rv_mask = pairs["dual_rv_3d"].fillna(False).to_numpy(dtype=bool)
    gold_cap = float(config.get("dual_rv_sigma_gold_kms", 0.20))
    sdrv_col = (
        pairs["sigma_drv_kms"].to_numpy(dtype=float)
        if "sigma_drv_kms" in pairs.columns
        else np.full(len(pairs), 99.0, dtype=float)
    )
    gold_mask = rv_mask & np.isfinite(sdrv_col) & (sdrv_col <= gold_cap)

    def _run_3d_subset(sub_mask: np.ndarray) -> List[Dict[str, Any]]:
        out_3d: List[Dict[str, Any]] = []
        if sub_mask.sum() < 5:
            return out_3d
        vt3 = pairs.loc[sub_mask, "v_tilde_3d"].to_numpy(dtype=float)
        lgn3 = log_gn[sub_mask]
        ss3 = svt[sub_mask]
        vc3 = pairs.loc[sub_mask, "v_circ_kms"].to_numpy(dtype=float)
        sz3 = sdrv_col[sub_mask] / np.maximum(vc3, 1e-4)
        for label, lo, hi in bins_spec:
            m3 = (lgn3 >= lo) & (lgn3 < hi)
            if m3.sum() >= 5:
                med_mc_all, med_mc_clip = _mc_newton_3d_medians(ss3[m3], sz3[m3], ge_use, rng)
                vals_all = np.log10(np.maximum(vt3[m3] / max(med_mc_all, 1e-6), 1e-4))
                clip_m = m3 & (vt3 <= 2.0)
                if clip_m.sum() >= 5:
                    vals_clip = np.log10(np.maximum(vt3[clip_m] / max(med_mc_clip, 1e-6), 1e-4))
                    gamma_clip = float(np.median(vals_clip))
                    gamma_clip_err = float(1.253 * np.std(vals_clip) / math.sqrt(len(vals_clip)))
                    n_clip = int(clip_m.sum())
                else:
                    gamma_clip = float("nan")
                    gamma_clip_err = float("nan")
                    n_clip = int(clip_m.sum())
                out_3d.append(
                    {
                        "bin": label,
                        "n_3d": int(m3.sum()),
                        "n_3d_clipped_vt2": n_clip,
                        "mc_ref_vtilde_3d_median": med_mc_all,
                        "Gamma_3d_noise_matched": float(np.median(vals_all)),
                        "Gamma_3d_clipped_vt2": gamma_clip,
                        "Gamma_3d_err": float(1.253 * np.std(vals_all) / math.sqrt(len(vals_all))),
                        "Gamma_3d_clipped_err": gamma_clip_err,
                    }
                )
        return out_3d

    gamma_3d_rows = _run_3d_subset(rv_mask)
    gamma_3d_gold_rows = _run_3d_subset(gold_mask)

    # Convective-blueshift / spectral-type RV zero-point diagnostics
    dual_rv_sys: Dict[str, Any] = {"n_dual_rv": int(rv_mask.sum())}
    if rv_mask.sum() >= 5 and "drv_kms" in pairs.columns:
        drv_3d = pairs.loc[rv_mask, "drv_kms"].to_numpy(dtype=float)
        dual_rv_sys["median_drv_kms"] = float(np.nanmedian(drv_3d))
        dual_rv_sys["frac_drv_positive"] = float(np.nanmean(drv_3d > 0.0))
        if {"bp_rp_1", "bp_rp_2"}.issubset(pairs.columns):
            dcol = np.abs(
                pairs.loc[rv_mask, "bp_rp_2"].to_numpy(dtype=float)
                - pairs.loc[rv_mask, "bp_rp_1"].to_numpy(dtype=float)
            )
            m_tw = np.isfinite(dcol) & (dcol < 0.1)
            m_uq = np.isfinite(dcol) & (dcol >= 0.3)
            if m_tw.any():
                dual_rv_sys["n_twins_dcol_lt_0p1"] = int(m_tw.sum())
                dual_rv_sys["median_drv_twins_dcol_lt_0p1"] = float(np.nanmedian(drv_3d[m_tw]))
                dual_rv_sys["frac_drv_pos_twins"] = float(np.nanmean(drv_3d[m_tw] > 0.0))
            if m_uq.any():
                dual_rv_sys["n_unequal_dcol_ge_0p3"] = int(m_uq.sum())
                dual_rv_sys["median_drv_unequal_dcol_ge_0p3"] = float(np.nanmedian(drv_3d[m_uq]))
                dual_rv_sys["frac_drv_pos_unequal"] = float(np.nanmean(drv_3d[m_uq] > 0.0))
        m_low3 = rv_mask & (log_gn >= -11.5) & (log_gn < -10.0)
        if m_low3.any() and "v_circ_kms" in pairs.columns:
            vc_low = pairs.loc[m_low3, "v_circ_kms"].to_numpy(dtype=float)
            dual_rv_sys["median_sigma_z_over_vcirc_low_accel"] = float(
                np.nanmedian(sdrv_col[m_low3] / np.maximum(vc_low, 1e-4))
            )

    return {
        "bins_2d": rows,
        "bins_3d_dual_rv": gamma_3d_rows,
        "bins_3d_dual_rv_gold": gamma_3d_gold_rows,
        "dual_rv_systematics": dual_rv_sys,
        "n_dual_rv_3d": int(rv_mask.sum()),
        "n_dual_rv_3d_gold": int(gold_mask.sum()),
    }


def scan_mass_binned_onset(
    pairs: pd.DataFrame,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Scan for any mass-independent vs A*sqrt(M) onset separation (K37 diagnostic)."""
    mass_bins = config["k_onset_mass_bins_msun"]
    m_tot = pairs["mass_tot"].to_numpy(dtype=float)
    r_kau = pairs["r_sky_kau"].to_numpy(dtype=float)
    vt = pairs["v_tilde"].to_numpy(dtype=float)

    # Reference Newtonian core median from [0.5, 2.0] kAU
    ctrl_lo, ctrl_hi = [float(x) for x in config["control_bin_kau"]]
    bin_results: List[Dict[str, Any]] = []
    scan_grid = np.linspace(1.5, 22.0, 22)

    for b_lo, b_hi in mass_bins:
        mm = (m_tot >= b_lo) & (m_tot < b_hi)
        if mm.sum() < 100:
            bin_results.append({"mass_bin_msun": [b_lo, b_hi], "n": int(mm.sum()), "onset_detected": False})
            continue
        m_med = float(np.median(m_tot[mm]))
        ctrl = mm & (r_kau >= ctrl_lo) & (r_kau < ctrl_hi) & (vt <= 1.5)
        ref_med = float(np.median(vt[ctrl])) if ctrl.sum() >= 20 else 0.72

        # Profile change-point scan comparing flat Newtonian core vs post-onset shift > 1.05
        best_chi2_gain = 0.0
        best_r_kau = float("nan")
        r_vals_b = r_kau[mm]
        vt_vals_b = vt[mm]
        for rc in scan_grid:
            hi_m = (r_vals_b >= rc) & (vt_vals_b <= 1.5)
            lo_m = (r_vals_b < rc) & (vt_vals_b <= 1.5)
            if hi_m.sum() < 20 or lo_m.sum() < 20:
                continue
            med_hi = float(np.median(vt_vals_b[hi_m]))
            med_lo = float(np.median(vt_vals_b[lo_m]))
            se = math.sqrt(
                (1.253 * np.std(vt_vals_b[hi_m]) / math.sqrt(hi_m.sum())) ** 2
                + (1.253 * np.std(vt_vals_b[lo_m]) / math.sqrt(lo_m.sum())) ** 2
            )
            z_step = (med_hi - med_lo) / max(se, 1e-4)
            if z_step > 3.0 and (med_hi / max(ref_med, 1e-6)) ** 2 > 1.08:
                gain = z_step**2
                if gain > best_chi2_gain:
                    best_chi2_gain = gain
                    best_r_kau = float(rc)

        bin_results.append(
            {
                "mass_bin_msun": [b_lo, b_hi],
                "n": int(mm.sum()),
                "median_mass_msun": m_med,
                "onset_detected": best_chi2_gain > 9.0,
                "onset_kau": best_r_kau,
                "onset_au": best_r_kau * 1000.0 if np.isfinite(best_r_kau) else float("nan"),
                "chi2_gain": float(best_chi2_gain),
            }
        )

    detected_bins = [b for b in bin_results if b.get("onset_detected")]
    if len(detected_bins) < 2:
        return {"status": "NO_ONSET_DETECTED", "bins": bin_results}

    y = np.array([b["onset_au"] for b in detected_bins], dtype=float)
    sig = np.full_like(y, 1500.0)
    mass = np.array([b["median_mass_msun"] for b in detected_bins], dtype=float)
    w = 1.0 / sig**2
    c_amp = float(np.sum(w * y) / np.sum(w))
    chi2_c = float(np.sum(w * (y - c_amp) ** 2))
    a_amp = float(np.sum(w * np.sqrt(mass) * y) / np.sum(w * mass))
    chi2_m = float(np.sum(w * (y - a_amp * np.sqrt(mass)) ** 2))
    dof = len(y) - 1
    return {
        "status": "ONSET_FITTED",
        "bins": bin_results,
        "constant_C_au": c_amp,
        "p_constant": float(chi2.sf(chi2_c, dof)),
        "p_sqrt_mass": float(chi2.sf(chi2_m, dof)),
    }


def g_n_m_s2(m_tot_msun: float, r_au: float) -> float:
    return G_SI * (m_tot_msun * MSUN_KG) / ((r_au * AU_M) ** 2)
