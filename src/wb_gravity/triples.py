"""Generative hierarchical-triple photocenter kinematics and Gaia detectability model."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from wb_gravity.catalog import G_AU_MSUN_KMS2
from wb_gravity.gravity_models import (
    DEFAULT_A_SLOPE,
    _random_rotation_matrices,
    solve_kepler_mean_anomaly,
)


def _ms_luminosity_ratio(m_a: np.ndarray, m_b: np.ndarray, is_dark: np.ndarray) -> np.ndarray:
    """Approximate Gaia G-band luminosity ratio L_B / L_A for MS or dark/WD companions."""
    l_a = np.where(m_a > 0.43, m_a**3.5, 0.23 * (m_a**2.3))
    l_b = np.where(m_b > 0.43, m_b**3.5, 0.23 * (m_b**2.3))
    return np.where(is_dark, 0.0, l_b / np.maximum(l_a, 1e-6))


def simulate_triple_population(
    n_triples: int,
    r_sky_edges_kau: np.ndarray,
    v_tilde_edges: np.ndarray,
    rng: np.random.Generator,
    t_obs_months: float = 34.0,
    ruwe_max: float = 1.2,
    gamma_e_outer: float = 1.5,
    dr4_nss_veto: bool = False,
    a_slope: float = DEFAULT_A_SLOPE,
    dist_max_pc: float = 200.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Simulate hierarchical triples with photocenter time-averaging and Gaia detectability.

    Inner orbital periods follow Raghavan et al. (2010) log-normal statistics within the
    Moe & Di Stefano (2017) / Tokovinin (2014) hierarchical multiplicity framework.

    Returns
    -------
    pdf : (n_r_bins, n_vt_bins) normalized probability grid of *undetected* residual triples.
    diag : diagnostics including undetected fraction and median photocenter kick.
    """
    t_obs_yr = float(t_obs_months) / 12.0
    n_epochs = max(12, int(round(15.0 * t_obs_yr)))

    # Draw visible binary component masses and inner hidden companion BEFORE outer orbit
    # so the hidden companion M_3 gravitates in the outer wide orbit.
    m1 = rng.uniform(0.55, 1.35, size=n_triples)
    m2 = rng.uniform(0.35, 1.05, size=n_triples)
    host_is_primary = rng.uniform(size=n_triples) < 0.5
    host_m = np.where(host_is_primary, m1, m2)
    is_dark = rng.uniform(size=n_triples) < 0.06  # ~6% WD / dark compact remnant
    q_in = np.where(
        is_dark,
        np.clip(rng.normal(0.60, 0.10, size=n_triples), 0.35, 1.1) / np.maximum(host_m, 0.4),
        rng.uniform(0.08, 0.95, size=n_triples),
    )
    m_comp = host_m * q_in
    m_in_tot = host_m + m_comp
    lum_ratio = _ms_luminosity_ratio(host_m, m_comp, is_dark)

    # Outer wide binary (Newtonian host kinematics over [0.4, 40] kAU with true total mass m1+m2+m3)
    m_out_true = m1 + m2 + m_comp
    u_eo = rng.uniform(0.0, 1.0, size=n_triples)
    e_out = np.minimum(u_eo ** (1.0 / (1.0 + gamma_e_outer)), 0.96)
    a_out_au = np.exp(rng.uniform(np.log(350.0), np.log(80000.0), size=n_triples))
    w_a_out = (a_out_au / 350.0) ** (a_slope + 1.0)
    m_anom_o = rng.uniform(0.0, 2.0 * np.pi, size=n_triples)
    E_o = solve_kepler_mean_anomaly(m_anom_o, e_out)

    sq1eo = np.sqrt(1.0 - e_out**2)
    r_rel_o = 1.0 - e_out * np.cos(E_o)
    pos_o = np.stack([np.cos(E_o) - e_out, sq1eo * np.sin(E_o), np.zeros_like(E_o)], axis=-1) * a_out_au[:, None]
    vel_o = (
        np.stack([-np.sin(E_o), sq1eo * np.cos(E_o), np.zeros_like(E_o)], axis=-1)
        * np.sqrt(G_AU_MSUN_KMS2 * m_out_true / a_out_au)[:, None]
        / r_rel_o[:, None]
    )
    R_o = _random_rotation_matrices(rng, n_triples)
    pos_o3 = np.einsum("nij,nj->ni", R_o, pos_o)
    vel_o3 = np.einsum("nij,nj->ni", R_o, vel_o)
    r_sky_au = np.hypot(pos_o3[:, 0], pos_o3[:, 1])
    v_out_sky = vel_o3[:, :2]  # (N, 2) km/s

    # Photocenter factor: displacement of photocenter from primary in units of total inner separation
    delta_photo = np.abs(q_in / (1.0 + q_in) - lum_ratio / (1.0 + lum_ratio))

    # Draw inner period from Raghavan et al. (2010) log-normal, truncated to dynamically stable inner orbits
    log_p_days = rng.normal(5.03, 2.28, size=n_triples)
    p_yr = np.clip(10.0**log_p_days / 365.25, 0.01, 5e4)
    a_in_au = (m_in_tot * (p_yr**2)) ** (1.0 / 3.0)
    a_stable_max = 0.15 * a_out_au * (1.0 - e_out)
    a_in_au = np.minimum(a_in_au, a_stable_max)
    p_yr = np.sqrt((a_in_au**3) / np.maximum(m_in_tot, 0.1))

    e_in = np.sqrt(rng.uniform(0.0, 1.0, size=n_triples)) * 0.85
    phi0 = rng.uniform(0.0, 2.0 * np.pi, size=n_triples)
    R_in = _random_rotation_matrices(rng, n_triples)

    # Sample photocenter trajectory across n_epochs over [0, t_obs_yr]
    tau = np.linspace(-0.5 * t_obs_yr, 0.5 * t_obs_yr, n_epochs)[None, :]  # (1, K)
    m_anom_in = phi0[:, None] + (2.0 * np.pi / np.maximum(p_yr[:, None], 1e-4)) * tau
    E_in = solve_kepler_mean_anomaly(m_anom_in, e_in[:, None], n_iter=8)
    sq1ei = np.sqrt(1.0 - e_in[:, None] ** 2)
    # Orbital plane positions (N, K, 3) in AU
    pos_in_orb = np.stack(
        [np.cos(E_in) - e_in[:, None], sq1ei * np.sin(E_in), np.zeros_like(E_in)],
        axis=-1,
    ) * a_in_au[:, None, None]
    pos_in_sky = np.einsum("nij,nkj->nki", R_in, pos_in_orb)[..., :2] * delta_photo[:, None, None]

    # Linear fit slope (AU/yr -> km/s) and RMS residual (AU) over observation baseline
    t_centered = tau[0]
    denom = float(np.sum(t_centered**2))
    slope_au_yr = np.sum(pos_in_sky * t_centered[None, :, None], axis=1) / denom  # (N, 2)
    dv_in_kms = slope_au_yr * 4.740470463533348

    fit_line = slope_au_yr[:, None, :] * t_centered[None, :, None] + np.mean(
        pos_in_sky, axis=1, keepdims=True
    )
    res_au = np.linalg.norm(pos_in_sky - fit_line, axis=-1)  # (N, K)
    rms_au = np.sqrt(np.mean(res_au**2, axis=1))

    # System distance distribution (uniform in volume out to dist_max_pc)
    dist_pc = float(dist_max_pc) * (rng.uniform(0.008, 1.0, size=n_triples) ** (1.0 / 3.0))
    theta_in_arcsec = a_in_au / dist_pc
    rms_mas = (rms_au / dist_pc) * 1000.0

    # Magnitude-dependent Gaia single-transit along-scan precision
    mg_host = np.where(
        host_m > 0.43,
        4.67 - 7.5 * np.log10(np.maximum(host_m, 0.1)),
        4.67 - 7.5 * math.log10(0.43) - 5.2 * np.log10(np.maximum(host_m, 0.1) / 0.43),
    )
    mg_host = np.clip(mg_host, 1.0, 13.5)
    g_host = mg_host + 5.0 * np.log10(np.maximum(dist_pc, 1.0) / 10.0)
    sigma_al_mas = np.clip(0.055 * np.sqrt(1.0 + 10.0 ** (0.4 * (g_host - 13.0))), 0.055, 0.55)

    # Gaia detectability cuts:
    # 1. Resolved inner pair: theta > 0.7" (0.45" in DR4) and flux ratio < 4 mag
    delta_mag = np.where(is_dark, 99.0, -2.5 * np.log10(np.maximum(lum_ratio, 1e-9)))
    res_lim = 0.45 if dr4_nss_veto else 0.70
    detected_resolved = (theta_in_arcsec > res_lim) & (delta_mag < 4.0)

    # 2. Astrometric excess wobble -> RUWE proxy using G-dependent transit precision
    ruwe_proxy = np.sqrt(1.0 + (rms_mas / sigma_al_mas) ** 2)
    detected_ruwe = ruwe_proxy > ruwe_max

    # 3. DR4 NSS acceleration / 2-body detection (non-linear astrometric signal across 66m)
    if dr4_nss_veto:
        # Approximate acceleration SNR across baseline > 5 sigma -> flagged in nss_two_body/accel
        t_half = 0.5 * t_obs_yr
        quad_coef = np.sum(pos_in_sky * (t_centered[None, :, None] ** 2 - np.mean(t_centered**2)), axis=1)
        accel_mas_yr2 = (
            np.linalg.norm(quad_coef, axis=-1)
            / float(np.sum((t_centered**2 - np.mean(t_centered**2)) ** 2))
            * 1000.0
            / dist_pc
        )
        accel_amp_mas = 0.5 * accel_mas_yr2 * (t_half**2)
        detected_nss = (accel_amp_mas / sigma_al_mas) * np.sqrt(n_epochs / 6.0) > 5.0
    else:
        detected_nss = np.zeros(n_triples, dtype=bool)

    # 4. Photometric CMD excess against |Delta M_G| < 0.8 mag MS ridge with 0.18 mag intrinsic MS scatter
    dmg_bright = -2.5 * np.log10(1.0 + lum_ratio)
    ms_scatter = rng.normal(0.0, 0.18, size=n_triples)
    detected_cmd = (~is_dark) & (np.abs(dmg_bright + ms_scatter) >= 0.8)

    detected = detected_resolved | detected_ruwe | detected_nss | detected_cmd
    undetected = ~detected

    # Apparent mass estimated from blended photocenter flux on the SAME host component
    m_host_est = host_m * ((1.0 + lum_ratio) ** (1.0 / 3.5))
    m_tot_est = np.where(host_is_primary, m_host_est + m2, m1 + m_host_est)
    # Use consistent observed total mass to normalize v_tilde
    v_tot_sky = v_out_sky + dv_in_kms
    v_sky_mag = np.hypot(v_tot_sky[:, 0], v_tot_sky[:, 1])
    v_circ_est = np.sqrt(G_AU_MSUN_KMS2 * m_tot_est / np.maximum(r_sky_au, 1.0))
    v_tilde_tri = v_sky_mag / v_circ_est

    r_sky_kau = r_sky_au / 1000.0
    r_min, r_max = float(r_sky_edges_kau[0]), float(r_sky_edges_kau[-1])
    in_window = undetected & (r_sky_kau >= r_min) & (r_sky_kau <= r_max) & (v_tilde_tri <= v_tilde_edges[-1])

    hist, _, _ = np.histogram2d(
        r_sky_kau[in_window],
        v_tilde_tri[in_window],
        bins=[r_sky_edges_kau, v_tilde_edges],
        weights=w_a_out[in_window],
    )
    row_sums = hist.sum(axis=1, keepdims=True)
    pdf = np.divide(hist, np.maximum(row_sums, 1e-12))

    in_sep = (r_sky_kau >= r_min) & (r_sky_kau <= r_max)
    w_sep = max(float(np.sum(w_a_out[in_sep])), 1e-12)
    diag = {
        "t_obs_months": t_obs_months,
        "dist_max_pc": float(dist_max_pc),
        "dr4_nss_veto": dr4_nss_veto,
        "n_simulated": int(n_triples),
        "n_in_sep_window": int(in_sep.sum()),
        "survival_fraction_all": float(np.sum(w_a_out[in_sep] * undetected[in_sep]) / w_sep),
        "survival_fraction_in_vfit": float(np.sum(w_a_out[in_window]) / w_sep),
        "cmd_vetoed_fraction": float(np.sum(w_a_out[in_sep] * detected_cmd[in_sep]) / w_sep),
        "median_dv_in_kms_undetected": float(np.median(np.linalg.norm(dv_in_kms[in_window], axis=-1)))
        if in_window.any()
        else 0.0,
    }
    return pdf, diag


def load_or_build_triple_pdf(
    cache_path: Optional[Path],
    config: Dict[str, Any],
    r_edges: np.ndarray,
    vt_edges: np.ndarray,
    dr4_mode: bool = False,
    n_triples: int = 250_000,
    seed_offset: int = 199,
    dist_max_pc: float = 200.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load cached triple PDF or simulate and persist a high-resolution (250k) triple population."""
    if cache_path is not None and cache_path.is_file():
        data = np.load(cache_path, allow_pickle=False)
        diag = json.loads(str(data["diag_json"].item()))
        return np.asarray(data["pdf"], dtype=float), diag

    rng = np.random.default_rng(int(config["seed"]) + seed_offset + (1000 if dr4_mode else 0))
    t_obs = float(config["t_obs_months_dr4"] if dr4_mode else config["t_obs_months_dr3"])
    pdf, diag = simulate_triple_population(
        n_triples,
        r_edges,
        vt_edges,
        rng,
        t_obs_months=t_obs,
        ruwe_max=float(config["ruwe_max"]),
        dr4_nss_veto=dr4_mode,
        a_slope=float(config.get("semi_major_axis_slope", DEFAULT_A_SLOPE)),
        dist_max_pc=dist_max_pc,
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, pdf=pdf, diag_json=np.array(json.dumps(diag)))
    return pdf, diag
