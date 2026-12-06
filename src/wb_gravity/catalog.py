"""Wide-binary pair finding, empirical mass-luminosity, and 3D perspective kinematics."""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

# IAU 2006 / Hipparcos constants
K_KMS_PER_MASYR_KPC: float = 4.740470463533348
AU_PER_PC: float = 206264.80624709636
G_AU_MSUN_KMS2: float = 887.128265  # G * M_sun in (AU * (km/s)^2 / M_sun)
G_SI: float = 6.67430e-11
MSUN_KG: float = 1.98847e30
AU_M: float = 1.495978707e11

# Standard J2000 ICRS -> Galactic rotation matrix (IAU 1958 / Hipparcos epoch J2000)
_R_ICRS_TO_GAL = np.array(
    [
        [-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
        [0.4941094278755837, -0.4448296299600112, 0.7469822444972189],
        [-0.8676661490190047, -0.1980763734312015, 0.4559837761750669],
    ],
    dtype=float,
)

# Pecaut & Mamajek (2013, 2022) empirical main-sequence Gaia EDR3/DR3 grid:
# Columns: (M_G [mag], BP - RP [mag], Mass [M_sun])
_PM_GRID = np.array(
    [
        [0.65, -0.02, 2.25],
        [1.15, 0.08, 2.02],
        [1.80, 0.19, 1.85],
        [2.55, 0.39, 1.59],
        [3.40, 0.57, 1.33],
        [4.25, 0.75, 1.08],
        [4.67, 0.82, 1.00],
        [4.98, 0.86, 0.96],
        [5.68, 1.00, 0.88],
        [6.13, 1.11, 0.82],
        [7.01, 1.42, 0.70],
        [7.62, 1.65, 0.63],
        [8.17, 1.84, 0.57],
        [9.24, 2.16, 0.44],
        [10.12, 2.47, 0.36],
        [11.24, 2.86, 0.23],
        [12.40, 3.30, 0.16],
        [13.70, 3.85, 0.10],
    ],
    dtype=float,
)

_PCHIP_MG_TO_MASS = PchipInterpolator(_PM_GRID[:, 0], _PM_GRID[:, 2], extrapolate=False)
_PCHIP_BPRP_TO_MG = PchipInterpolator(_PM_GRID[:, 1], _PM_GRID[:, 0], extrapolate=False)

# Banik-style cubic polynomial over 0.6 <= M_G <= 11.1 anchored to the same empirical MS sequence
_CUBIC_MASK = (_PM_GRID[:, 0] >= 0.6) & (_PM_GRID[:, 0] <= 11.25)
_CUBIC_COEFFS = np.polyfit(_PM_GRID[_CUBIC_MASK, 0], np.log10(_PM_GRID[_CUBIC_MASK, 2]), 3)


def icrs_to_galactic(ra_deg: np.ndarray, dec_deg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert ICRS (ra, dec) in degrees to Galactic (l, b) in degrees."""
    ra = np.deg2rad(np.asarray(ra_deg, dtype=float))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=float))
    cosd = np.cos(dec)
    xyz_icrs = np.stack([cosd * np.cos(ra), cosd * np.sin(ra), np.sin(dec)], axis=-1)
    xyz_gal = xyz_icrs @ _R_ICRS_TO_GAL.T
    b_rad = np.arcsin(np.clip(xyz_gal[..., 2], -1.0, 1.0))
    l_rad = np.mod(np.arctan2(xyz_gal[..., 1], xyz_gal[..., 0]), 2.0 * np.pi)
    return np.rad2deg(l_rad), np.rad2deg(b_rad)


def _icrs_basis(ra_deg: np.ndarray, dec_deg: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return orthonormal triad (r_hat, e_alpha, e_delta) each of shape (..., 3)."""
    ra = np.deg2rad(np.asarray(ra_deg, dtype=float))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=float))
    ca, sa = np.cos(ra), np.sin(ra)
    cd, sd = np.cos(dec), np.sin(dec)
    r_hat = np.stack([cd * ca, cd * sa, sd], axis=-1)
    e_alpha = np.stack([-sa, ca, np.zeros_like(ca)], axis=-1)
    e_delta = np.stack([-sd * ca, -sd * sa, cd], axis=-1)
    return r_hat, e_alpha, e_delta


def great_circle_sep_rad(
    ra1_deg: np.ndarray, dec1_deg: np.ndarray, ra2_deg: np.ndarray, dec2_deg: np.ndarray
) -> np.ndarray:
    """Exact Vincenty great-circle angular separation in radians."""
    a1 = np.deg2rad(np.asarray(ra1_deg, dtype=float))
    d1 = np.deg2rad(np.asarray(dec1_deg, dtype=float))
    a2 = np.deg2rad(np.asarray(ra2_deg, dtype=float))
    d2 = np.deg2rad(np.asarray(dec2_deg, dtype=float))
    da = a2 - a1
    num = np.hypot(
        np.cos(d2) * np.sin(da),
        np.cos(d1) * np.sin(d2) - np.sin(d1) * np.cos(d2) * np.cos(da),
    )
    den = np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(da)
    return np.arctan2(num, den)


def estimate_masses(
    abs_g: np.ndarray,
    bp_rp: np.ndarray,
    method: str = "pecaut_mamajek",
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate stellar masses [M_sun] and CMD ridge offset delta_M_G [mag]."""
    mg = np.asarray(abs_g, dtype=float)
    color = np.asarray(bp_rp, dtype=float)

    if method == "pecaut_mamajek":
        mg_clipped = np.clip(mg, _PM_GRID[0, 0], _PM_GRID[-1, 0])
        mass = _PCHIP_MG_TO_MASS(mg_clipped)
        oob = (mg < _PM_GRID[0, 0]) | (mg > _PM_GRID[-1, 0]) | ~np.isfinite(mg)
        mass = np.where(oob, np.nan, mass)
    elif method == "banik_cubic":
        mass = np.where(
            (mg >= 0.6) & (mg <= 11.25),
            10.0 ** np.polyval(_CUBIC_COEFFS, np.clip(mg, 0.6, 11.25)),
            np.nan,
        )
    else:
        raise ValueError(f"Unknown mass-luminosity method: {method}")

    c_clipped = np.clip(color, _PM_GRID[0, 1], _PM_GRID[-1, 1])
    mg_ridge = _PCHIP_BPRP_TO_MG(c_clipped)
    c_oob = (color < _PM_GRID[0, 1]) | (color > _PM_GRID[-1, 1]) | ~np.isfinite(color)
    delta_mg_ms = np.where(c_oob, np.nan, mg - mg_ridge)
    return mass, delta_mg_ms


def _pm_cov(pmra_err: np.ndarray, pmdec_err: np.ndarray, corr: np.ndarray) -> np.ndarray:
    """Build (N, 2, 2) proper-motion covariance matrices [mas/yr]^2."""
    c = np.where(np.isfinite(corr), np.clip(corr, -0.99, 0.99), 0.0)
    cov = np.zeros((len(pmra_err), 2, 2), dtype=float)
    cov[:, 0, 0] = pmra_err**2
    cov[:, 1, 1] = pmdec_err**2
    cov[:, 0, 1] = cov[:, 1, 0] = c * pmra_err * pmdec_err
    return cov


def compute_relative_kinematics(
    pairs_df: pd.DataFrame,
    apply_perspective: bool = True,
    ml_method: str = "pecaut_mamajek",
    dual_rv_sigma_max_kms: float = 0.15,
) -> pd.DataFrame:
    """Compute exact perspective-corrected sky velocities, masses, and v_tilde for pairs."""
    df = pairs_df.copy()
    ra1 = df["ra_1"].to_numpy(dtype=float)
    dec1 = df["dec_1"].to_numpy(dtype=float)
    ra2 = df["ra_2"].to_numpy(dtype=float)
    dec2 = df["dec_2"].to_numpy(dtype=float)

    p1 = df["parallax_1"].to_numpy(dtype=float)
    p2 = df["parallax_2"].to_numpy(dtype=float)
    pe1 = df["parallax_error_1"].to_numpy(dtype=float)
    pe2 = df["parallax_error_2"].to_numpy(dtype=float)

    w1 = 1.0 / np.maximum(pe1, 1e-4) ** 2
    w2 = 1.0 / np.maximum(pe2, 1e-4) ** 2
    p_sys = (w1 * p1 + w2 * p2) / (w1 + w2)
    p_sys_err = 1.0 / np.sqrt(w1 + w2)
    d_kpc = 1.0 / p_sys
    d_pc = 1000.0 * d_kpc

    theta_rad = great_circle_sep_rad(ra1, dec1, ra2, dec2)
    theta_arcsec = np.rad2deg(theta_rad) * 3600.0
    r_sky_au = theta_arcsec * 1000.0 / p_sys
    r_sky_kau = r_sky_au / 1000.0

    # Absolute magnitudes & masses using system parallax
    mg1 = df["phot_g_mean_mag_1"].to_numpy(dtype=float) + 5.0 * np.log10(p_sys / 100.0)
    mg2 = df["phot_g_mean_mag_2"].to_numpy(dtype=float) + 5.0 * np.log10(p_sys / 100.0)
    m1, dmg1 = estimate_masses(mg1, df["bp_rp_1"].to_numpy(dtype=float), method=ml_method)
    m2, dmg2 = estimate_masses(mg2, df["bp_rp_2"].to_numpy(dtype=float), method=ml_method)
    m_tot = m1 + m2

    pmra1 = df["pmra_1"].to_numpy(dtype=float)
    pmdec1 = df["pmdec_1"].to_numpy(dtype=float)
    pmra2 = df["pmra_2"].to_numpy(dtype=float)
    pmdec2 = df["pmdec_2"].to_numpy(dtype=float)

    pmra_e1 = df["pmra_error_1"].to_numpy(dtype=float)
    pmdec_e1 = df["pmdec_error_1"].to_numpy(dtype=float)
    corr1 = df.get("pmra_pmdec_corr_1", pd.Series(0.0, index=df.index)).to_numpy(dtype=float)
    pmra_e2 = df["pmra_error_2"].to_numpy(dtype=float)
    pmdec_e2 = df["pmdec_error_2"].to_numpy(dtype=float)
    corr2 = df.get("pmra_pmdec_corr_2", pd.Series(0.0, index=df.index)).to_numpy(dtype=float)

    rv1 = df["radial_velocity_1"].to_numpy(dtype=float)
    rv2 = df["radial_velocity_2"].to_numpy(dtype=float)
    rve1 = df["radial_velocity_error_1"].to_numpy(dtype=float)
    rve2 = df["radial_velocity_error_2"].to_numpy(dtype=float)

    # System RV for perspective projection
    rv_ok1 = np.isfinite(rv1) & np.isfinite(rve1) & (rve1 > 0) & (rve1 < 10.0)
    rv_ok2 = np.isfinite(rv2) & np.isfinite(rve2) & (rve2 > 0) & (rve2 < 10.0)
    wrv1 = np.where(rv_ok1, 1.0 / np.maximum(rve1, 0.05) ** 2, 0.0)
    wrv2 = np.where(rv_ok2, 1.0 / np.maximum(rve2, 0.05) ** 2, 0.0)
    wsum = wrv1 + wrv2
    rv_sys_err = np.where(wsum > 0, 1.0 / np.sqrt(np.maximum(wsum, 1e-12)), 30.0)

    scale = d_kpc * K_KMS_PER_MASYR_KPC  # (km/s) / (mas/yr)

    if apply_perspective:
        r1, ea1, ed1 = _icrs_basis(ra1, dec1)
        r2, ea2, ed2 = _icrs_basis(ra2, dec2)

        # Build 3D velocity of star 1; transport star 2's RV onto star 1's radial direction r1
        v_tan1 = scale[:, None] * (pmra1[:, None] * ea1 + pmdec1[:, None] * ed1)
        r1_dot_r2 = np.maximum(np.einsum("ni,ni->n", r1, r2), 0.5)
        rv1_from_2 = (np.nan_to_num(rv2) - np.einsum("ni,ni->n", v_tan1, r2)) / r1_dot_r2
        rv_at_1 = np.where(
            wsum > 0,
            (wrv1 * np.nan_to_num(rv1) + wrv2 * rv1_from_2) / np.maximum(wsum, 1e-12),
            0.0,
        )
        v_sys_3d = v_tan1 + rv_at_1[:, None] * r1
        v_tan2 = scale[:, None] * (pmra2[:, None] * ea2 + pmdec2[:, None] * ed2)

        dv_ea2 = np.einsum("ni,ni->n", v_tan2 - v_sys_3d, ea2)
        dv_ed2 = np.einsum("ni,ni->n", v_tan2 - v_sys_3d, ed2)

        # 2x2 Jacobians mapping star 1's PM to star 2's tangent plane
        j11 = np.einsum("ni,ni->n", ea1, ea2)
        j12 = np.einsum("ni,ni->n", ed1, ea2)
        j21 = np.einsum("ni,ni->n", ea1, ed2)
        j22 = np.einsum("ni,ni->n", ed1, ed2)
        j_mat = np.zeros((len(df), 2, 2), dtype=float)
        j_mat[:, 0, 0] = j11
        j_mat[:, 0, 1] = j12
        j_mat[:, 1, 0] = j21
        j_mat[:, 1, 1] = j22

        # Radial-velocity perspective sensitivity vector (r1 projected on ea2, ed2)
        rv_proj = np.stack(
            [np.einsum("ni,ni->n", r1, ea2), np.einsum("ni,ni->n", r1, ed2)],
            axis=-1,
        )
    else:
        dv_ea2 = scale * (pmra2 - pmra1)
        dv_ed2 = scale * (pmdec2 - pmdec1)
        j_mat = np.broadcast_to(np.eye(2), (len(df), 2, 2)).copy()
        rv_proj = np.zeros((len(df), 2), dtype=float)

    dv_vec = np.stack([dv_ea2, dv_ed2], axis=-1)
    v_sky = np.hypot(dv_ea2, dv_ed2)

    cov1 = _pm_cov(pmra_e1, pmdec_e1, corr1)
    cov2 = _pm_cov(pmra_e2, pmdec_e2, corr2)
    cov_pm = (scale[:, None, None] ** 2) * (cov2 + j_mat @ cov1 @ np.swapaxes(j_mat, 1, 2))
    cov_rv = (rv_sys_err[:, None, None] ** 2) * (rv_proj[:, :, None] * rv_proj[:, None, :])
    cov_tot = cov_pm + cov_rv

    # Propagate along unit direction of dv_vec (plus parallax uncertainty on scale)
    u = np.divide(dv_vec, np.maximum(v_sky, 1e-9)[:, None])
    var_dir = np.einsum("ni,nij,nj->n", u, cov_tot, u)
    var_iso = 0.5 * (cov_tot[:, 0, 0] + cov_tot[:, 1, 1])
    var_sky = np.where(v_sky > 1e-6, var_dir, var_iso) + (v_sky * p_sys_err / p_sys) ** 2
    sigma_v_sky = np.sqrt(np.maximum(var_sky, 0.0))

    v_circ = np.sqrt(G_AU_MSUN_KMS2 * m_tot / np.maximum(r_sky_au, 1e-6))
    v_tilde = v_sky / v_circ
    sigma_v_tilde = sigma_v_sky / v_circ

    # Newtonian internal acceleration at projected separation: g_N = G * M_tot / r_sky^2
    r_sky_m = r_sky_au * AU_M
    g_n_m_s2 = G_SI * (m_tot * MSUN_KG) / (r_sky_m**2)

    # Dual-RV 3D kinematics when both stars have high-precision RVs
    dual_rv_ok = (
        np.isfinite(rv1)
        & np.isfinite(rv2)
        & (rve1 > 0)
        & (rve2 > 0)
        & (np.hypot(rve1, rve2) < dual_rv_sigma_max_kms)
    )
    drv = np.where(dual_rv_ok, rv2 - rv1, np.nan)
    sigma_drv = np.where(dual_rv_ok, np.hypot(rve1, rve2), np.nan)
    v_3d = np.where(dual_rv_ok, np.hypot(v_sky, drv), np.nan)
    v_tilde_3d = v_3d / v_circ

    df["parallax_sys"] = p_sys
    df["parallax_sys_err"] = p_sys_err
    df["dist_pc"] = d_pc
    df["theta_arcsec"] = theta_arcsec
    df["r_sky_au"] = r_sky_au
    df["r_sky_kau"] = r_sky_kau
    df["M_G_1"] = mg1
    df["M_G_2"] = mg2
    df["mass_1"] = m1
    df["mass_2"] = m2
    df["mass_tot"] = m_tot
    df["delta_mg_ms_1"] = dmg1
    df["delta_mg_ms_2"] = dmg2
    df["dv_ra_kms"] = dv_ea2
    df["dv_dec_kms"] = dv_ed2
    df["v_sky_kms"] = v_sky
    df["sigma_v_sky_kms"] = sigma_v_sky
    df["v_circ_kms"] = v_circ
    df["v_tilde"] = v_tilde
    df["sigma_v_tilde"] = sigma_v_tilde
    df["g_n_m_s2"] = g_n_m_s2
    df["has_rv_persp"] = wsum > 0
    df["dual_rv_3d"] = dual_rv_ok
    df["drv_kms"] = drv
    df["sigma_drv_kms"] = sigma_drv
    df["v_3d_kms"] = v_3d
    df["v_tilde_3d"] = v_tilde_3d
    return df


def _unit_vectors(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    cd = np.cos(dec)
    return np.column_stack([cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)])


def find_wide_binaries(
    stars: pd.DataFrame,
    config: Dict[str, Any],
    apply_perspective: bool = True,
    ml_method: str = "pecaut_mamajek",
    ra_shift_deg: float = 0.0,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Identify isolated Solar-neighborhood wide binaries and track cutflow counts.

    If ``ra_shift_deg != 0``, matches shifted stars against the unshifted background
    to construct an empirical chance-alignment catalog.
    """
    cutflow: Dict[str, int] = {"input_stars": int(len(stars))}
    df = stars.copy().reset_index(drop=True)

    if "l" not in df.columns or "b" not in df.columns or df["b"].isna().any():
        l_calc, b_calc = icrs_to_galactic(df["ra"].to_numpy(), df["dec"].to_numpy())
        df["l"] = l_calc
        df["b"] = b_calc

    if "phot_bp_rp_excess_factor" not in df.columns or df["phot_bp_rp_excess_factor"].isna().all():
        if {"phot_bp_mean_flux", "phot_rp_mean_flux", "phot_g_mean_flux"}.issubset(df.columns):
            df["phot_bp_rp_excess_factor"] = (
                df["phot_bp_mean_flux"] + df["phot_rp_mean_flux"]
            ) / np.maximum(df["phot_g_mean_flux"], 1e-12)
        else:
            df["phot_bp_rp_excess_factor"] = np.nan

    p_min = 1000.0 / float(config["distance_max_pc"])
    b_min = float(config["abs_b_min_deg"])
    g_max = float(config["g_mag_max"])

    base_mask = (
        np.isfinite(df["ra"])
        & np.isfinite(df["dec"])
        & np.isfinite(df["parallax"])
        & np.isfinite(df["parallax_error"])
        & (df["parallax"] > p_min)
        & (df["parallax_error"] > 0)
        & (df["phot_g_mean_mag"] < g_max)
        & (np.abs(df["b"]) > b_min)
        & np.isfinite(df["pmra"])
        & np.isfinite(df["pmdec"])
        & np.isfinite(df["pmra_error"])
        & np.isfinite(df["pmdec_error"])
    )
    df = df.loc[base_mask].reset_index(drop=True)
    cutflow["base_astrometry_stars"] = int(len(df))

    if len(df) < 2:
        return pd.DataFrame(), cutflow

    # Build unit-sphere KD-tree on catalog
    xyz_ref = _unit_vectors(df["ra"].to_numpy(dtype=float), df["dec"].to_numpy(dtype=float))
    tree_ref = cKDTree(xyz_ref)
    all_p = df["parallax"].to_numpy(dtype=float)
    all_pe = df["parallax_error"].to_numpy(dtype=float)

    r_min_kau, r_max_kau = [float(x) for x in config["r_sky_kau_range"]]

    # Query in overlapping parallax shells so distant 4-mas stars are not searched with 5-deg cones
    shells = [
        (0.0, 9.0, 10.0),
        (7.5, 18.0, 20.0),
        (15.5, 36.0, 40.0),
        (32.0, 80.0, 88.0),
        (70.0, 210.0, 225.0),
        (180.0, 1e6, 900.0),
    ]
    i_chunks, j_chunks = [], []
    if ra_shift_deg == 0.0:
        for p_lo, p_hi, p_rad in shells:
            m_sh = np.where((all_p >= p_lo) & (all_p <= p_hi))[0]
            if len(m_sh) < 2:
                continue
            theta_sh = min((r_max_kau * 1000.0 * 1.15 * p_rad / 1000.0) / AU_PER_PC, np.deg2rad(5.0))
            chord_sh = 2.0 * np.sin(0.5 * theta_sh)
            sub_pairs = cKDTree(xyz_ref[m_sh]).query_pairs(r=chord_sh, output_type="ndarray")
            if len(sub_pairs) > 0:
                i_chunks.append(m_sh[sub_pairs[:, 0]])
                j_chunks.append(m_sh[sub_pairs[:, 1]])
    else:
        ra_shifted = np.mod(df["ra"].to_numpy(dtype=float) + ra_shift_deg, 360.0)
        xyz_shift = _unit_vectors(ra_shifted, df["dec"].to_numpy(dtype=float))
        for p_lo, p_hi, p_rad in shells:
            m_q = np.where((all_p >= p_lo) & (all_p <= p_hi))[0]
            m_t = np.where((all_p >= max(0.0, p_lo - 2.0)) & (all_p <= p_hi + 2.0))[0]
            if len(m_q) == 0 or len(m_t) == 0:
                continue
            theta_sh = min((r_max_kau * 1000.0 * 1.15 * p_rad / 1000.0) / AU_PER_PC, np.deg2rad(5.0))
            chord_sh = 2.0 * np.sin(0.5 * theta_sh)
            hits = cKDTree(xyz_shift[m_q]).query_ball_tree(cKDTree(xyz_ref[m_t]), r=chord_sh)
            il, jl = [], []
            for local_q, neigh in enumerate(hits):
                gq = m_q[local_q]
                for local_t in neigh:
                    gt = m_t[local_t]
                    if gq != gt:
                        il.append(gq)
                        jl.append(gt)
            if il:
                i_chunks.append(np.asarray(il, dtype=np.int64))
                j_chunks.append(np.asarray(jl, dtype=np.int64))

    if not i_chunks:
        return pd.DataFrame(), cutflow
    i_raw = np.concatenate(i_chunks)
    j_raw = np.concatenate(j_chunks)
    if ra_shift_deg == 0.0:
        a_min = np.minimum(i_raw, j_raw)
        b_max = np.maximum(i_raw, j_raw)
        _, uniq_idx = np.unique(a_min.astype(np.int64) * len(df) + b_max.astype(np.int64), return_index=True)
        i_idx = a_min[uniq_idx]
        j_idx = b_max[uniq_idx]
    else:
        _, uniq_idx = np.unique(i_raw.astype(np.int64) * len(df) + j_raw.astype(np.int64), return_index=True)
        i_idx = i_raw[uniq_idx]
        j_idx = j_raw[uniq_idx]

    cutflow["spatial_candidate_pairs"] = int(len(i_idx))

    # Parallax consistency filter (allows radial separation tolerance up to ~2*r_sky in pc)
    p1 = df["parallax"].to_numpy(dtype=float)[i_idx]
    p2 = df["parallax"].to_numpy(dtype=float)[j_idx]
    pe1 = df["parallax_error"].to_numpy(dtype=float)[i_idx]
    pe2 = df["parallax_error"].to_numpy(dtype=float)[j_idx]
    p_mean = 0.5 * (p1 + p2)
    sep_rad = great_circle_sep_rad(
        df["ra"].to_numpy()[i_idx],
        df["dec"].to_numpy()[i_idx],
        df["ra"].to_numpy()[j_idx],
        df["dec"].to_numpy()[j_idx],
    )
    r_est_au = np.rad2deg(sep_rad) * 3600.0 * 1000.0 / p_mean
    d_est_pc = 1000.0 / p_mean
    dp_depth = 2.0 * (r_est_au / AU_PER_PC) / (d_est_pc**2) * 1000.0
    plx_tol = np.sqrt(9.0 * (pe1**2 + pe2**2) + dp_depth**2)
    plx_ok = (np.abs(p1 - p2) <= plx_tol) & (r_est_au >= r_min_kau * 1000.0 * 0.85) & (
        r_est_au <= r_max_kau * 1000.0 * 1.15
    )

    i_idx = i_idx[plx_ok]
    j_idx = j_idx[plx_ok]
    cutflow["parallax_consistent_pairs"] = int(len(i_idx))
    if len(i_idx) == 0:
        return pd.DataFrame(), cutflow

    # Assemble pair DataFrame (brighter component as star 1)
    g1 = df["phot_g_mean_mag"].to_numpy(dtype=float)[i_idx]
    g2 = df["phot_g_mean_mag"].to_numpy(dtype=float)[j_idx]
    swap = g2 < g1
    idx1 = np.where(swap, j_idx, i_idx)
    idx2 = np.where(swap, i_idx, j_idx)

    left = df.iloc[idx1].reset_index(drop=True).add_suffix("_1")
    right = df.iloc[idx2].reset_index(drop=True).add_suffix("_2")
    pairs = pd.concat([left, right], axis=1)
    pairs["_idx1"] = idx1
    pairs["_idx2"] = idx2

    if ra_shift_deg != 0.0:
        pairs["ra_1"] = np.mod(pairs["ra_1"].to_numpy(dtype=float) + ra_shift_deg, 360.0)

    pairs = compute_relative_kinematics(
        pairs,
        apply_perspective=apply_perspective,
        ml_method=ml_method,
        dual_rv_sigma_max_kms=float(config.get("dual_rv_sigma_max_kms", 0.15)),
    )

    # Filter to exact projected separation window [r_min_kau, r_max_kau] & v_sky < 15 km/s pre-cut
    sep_mask = (pairs["r_sky_kau"] >= r_min_kau) & (pairs["r_sky_kau"] <= r_max_kau) & (pairs["v_sky_kms"] < 15.0)
    pairs = pairs.loc[sep_mask].reset_index(drop=True)
    cutflow["in_sep_window_pairs"] = int(len(pairs))
    if len(pairs) == 0:
        return pairs, cutflow

    # Crowding / third-companion isolation cut (applied on real catalog pairs)
    if ra_shift_deg == 0.0:
        # Remove stars that participate in >1 candidate pair (hierarchical groups / clusters)
        counts = pd.Series(np.concatenate([pairs["_idx1"].to_numpy(), pairs["_idx2"].to_numpy()])).value_counts()
        multi_stars = set(counts[counts > 1].index.tolist())
        iso_mask = ~pairs["_idx1"].isin(multi_stars) & ~pairs["_idx2"].isin(multi_stars)

        # Vectorized batch neighbor search for third-companion isolation
        theta_rad_arr = np.deg2rad(pairs["theta_arcsec"].to_numpy() / 3600.0)
        search_rad = np.maximum(2.0 * theta_rad_arr, np.deg2rad(30.0 / 3600.0))
        chords_lim = 2.0 * np.sin(0.5 * search_rad)
        k1_arr = pairs["_idx1"].to_numpy(dtype=np.int64)
        k2_arr = pairs["_idx2"].to_numpy(dtype=np.int64)
        p_sys_arr = pairs["parallax_sys"].to_numpy(dtype=float)
        pe_sys_arr = pairs["parallax_sys_err"].to_numpy(dtype=float)

        has_third = np.zeros(len(pairs), dtype=bool)
        iso_arr = iso_mask.to_numpy()
        active_rows = np.where(iso_arr)[0]
        if len(active_rows) > 0:
            nbrs_1 = tree_ref.query_ball_point(xyz_ref[k1_arr[active_rows]], r=chords_lim[active_rows], workers=-1)
            nbrs_2 = tree_ref.query_ball_point(xyz_ref[k2_arr[active_rows]], r=chords_lim[active_rows], workers=-1)
            five_arcsec_chord = float(np.deg2rad(5.0 / 3600.0))
            for pos_r, row_k in enumerate(active_rows):
                k1, k2 = int(k1_arr[row_k]), int(k2_arr[row_k])
                ps, pes = p_sys_arr[row_k], pe_sys_arr[row_k]
                for anchor, nbrs in ((k1, nbrs_1[pos_r]), (k2, nbrs_2[pos_r])):
                    for nb in nbrs:
                        if nb == k1 or nb == k2:
                            continue
                        if np.linalg.norm(xyz_ref[nb] - xyz_ref[anchor]) < five_arcsec_chord:
                            has_third[row_k] = True
                            break
                        if abs(all_p[nb] - ps) < 4.0 * float(np.hypot(all_pe[nb], pes)) + 1.0:
                            has_third[row_k] = True
                            break
                    if has_third[row_k]:
                        break

        pairs = pairs.loc[iso_arr & (~has_third)].reset_index(drop=True)
    cutflow["isolated_pairs"] = int(len(pairs))
    if len(pairs) == 0:
        return pairs, cutflow

    # Quality cuts (astrometric SNR, RUWE, AEN, NSS, MS ridge, velocity precision)
    snr_min = float(config["parallax_snr_min"])
    ruwe_max = float(config["ruwe_max"])
    aen_max = float(config["aen_max_mas"])
    vis_min = float(config["vis_periods_min"])
    ipd_max = float(config["ipd_multi_peak_max"])
    sv_max = float(config["sigma_v_max_kms"])
    sv_vc_max = float(config["sigma_v_over_vc_max"])
    v_fit_max = float(config["v_tilde_max_fit"])

    q_plx = (pairs["parallax_over_error_1"] >= snr_min) & (pairs["parallax_over_error_2"] >= snr_min)
    cutflow["after_parallax_snr_20"] = int(q_plx.sum())

    q_ruwe = (pairs["ruwe_1"] < ruwe_max) & (pairs["ruwe_2"] < ruwe_max)
    cutflow["after_ruwe"] = int((q_plx & q_ruwe).sum())

    aen_ok = (pairs["astrometric_excess_noise_1"].fillna(0.0) < aen_max) & (
        pairs["astrometric_excess_noise_2"].fillna(0.0) < aen_max
    )
    vis_ok = (pairs["visibility_periods_used_1"].fillna(vis_min) >= vis_min) & (
        pairs["visibility_periods_used_2"].fillna(vis_min) >= vis_min
    )
    ipd_ok = (pairs["ipd_frac_multi_peak_1"].fillna(0.0) <= ipd_max) & (
        pairs["ipd_frac_multi_peak_2"].fillna(0.0) <= ipd_max
    )
    nss_ok = (pairs["non_single_star_1"].fillna(0) == 0) & (pairs["non_single_star_2"].fillna(0) == 0)
    q_astro = q_plx & q_ruwe & aen_ok & vis_ok & ipd_ok & nss_ok
    cutflow["after_aen_vis_ipd_nss"] = int(q_astro.sum())

    dmg_max = float(config.get("delta_mg_ms_max", 0.8))
    q_ms = (
        np.isfinite(pairs["mass_tot"])
        & (np.abs(pairs["delta_mg_ms_1"]) < dmg_max)
        & (np.abs(pairs["delta_mg_ms_2"]) < dmg_max)
    )
    if config.get("bp_rp_excess_filter", True):
        ex1 = pairs["phot_bp_rp_excess_factor_1"]
        ex2 = pairs["phot_bp_rp_excess_factor_2"]
        lim1 = 1.30 + 0.06 * (pairs["bp_rp_1"] ** 2)
        lim2 = 1.30 + 0.06 * (pairs["bp_rp_2"] ** 2)
        q_ms = q_ms & (ex1.isna() | (ex1 < lim1)) & (ex2.isna() | (ex2 < lim2))
    cutflow["after_main_sequence_cmd"] = int((q_astro & q_ms).sum())

    q_kin = (
        (pairs["sigma_v_sky_kms"] <= sv_max)
        & (pairs["sigma_v_tilde"] <= sv_vc_max)
        & (pairs["v_tilde"] <= v_fit_max)
    )
    final_mask = q_astro & q_ms & q_kin
    cutflow["final_clean_pairs"] = int(final_mask.sum())

    clean = pairs.loc[final_mask].drop(columns=["_idx1", "_idx2"]).reset_index(drop=True)
    return clean, cutflow


def build_shifted_sky_background(
    stars: pd.DataFrame,
    config: Dict[str, Any],
    shifts_deg: Tuple[float, ...] = (1.5, -1.5),
    apply_perspective: bool = True,
    ml_method: str = "pecaut_mamajek",
) -> pd.DataFrame:
    """Construct empirical chance-alignment background via RA-shifted sky matching."""
    frames = []
    for s in shifts_deg:
        bg, _ = find_wide_binaries(
            stars,
            config,
            apply_perspective=apply_perspective,
            ml_method=ml_method,
            ra_shift_deg=s,
        )
        if len(bg) > 0:
            bg["shift_deg"] = s
            frames.append(bg)
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    combined["chance_weight"] = 1.0 / len(shifts_deg)
    return combined
