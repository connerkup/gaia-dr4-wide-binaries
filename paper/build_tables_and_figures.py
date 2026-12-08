"""Generate auto-populated LaTeX tables and publication-grade figures for the DR4 paper.

This script lives under ``paper/`` outside the frozen codebase (``src/``, ``scripts/``,
``config/``) so ``FREEZE_LOCK.json`` remains unmodified and cryptographically valid.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from wb_gravity.blinding import assert_dr4_unblinded  # noqa: E402
from wb_gravity.catalog import G_AU_MSUN_KMS2, compute_relative_kinematics, estimate_masses  # noqa: E402
from wb_gravity.estimators import (  # noqa: E402
    _chance_pdf_from_bg,
    _convolve_rows,
    _interp_template,
    _quantile_warp_pdf,
    fit_banik_2d_likelihood,
)
from wb_gravity.gravity_models import (  # noqa: E402
    NU_REGISTRY,
    analytic_asymptotes,
    build_template_bank,
    solve_newtonian_external_field,
)
from wb_gravity.triples import load_or_build_triple_pdf  # noqa: E402

PAPER_DIR = ROOT / "paper"
GEN_DIR = PAPER_DIR / "generated"
FIG_DIR = PAPER_DIR / "figures"

# Colorblind-safe Okabe-Ito palette
C_NAVY = "#0072B2"
C_VERMILION = "#D55E00"
C_TEAL = "#009E73"
C_ORANGE = "#E69F00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#4D4D4D"

MODEL_ORDER = (
    ("mond_simple", "Simple QUMOND"),
    ("mond_simple_aqual", "Simple AQUAL"),
    ("mond_mls", "MLS QUMOND"),
    ("mond_mls_aqual", "MLS AQUAL"),
    ("mond_standard", r"Standard ($n=2$) QUMOND"),
    ("qumond_fast", "Fast-return QUMOND"),
)

ABLATION_LABELS = {
    "baseline_200pc_strict": r"Baseline ($d<200\,$pc, strict)",
    "extended_250pc_strict": r"Co-primary ($d<250\,$pc, strict)",
    "no_dr4_nss_veto": r"No DR4 NSS / source flags",
    "ultra_clean_supp_rv": r"Ultra-clean (+4 supplemental NSS, RV GOF$\le$5)",
    "d_lt_150pc": r"Tighter volume ($d<150\,$pc)",
    "loose_250pc_ruwe1p4": r"Loose cuts ($d<250\,$pc, RUWE$<1.4$)",
    "efe_x0.9": r"Galactic EFE $\times 0.9$",
    "efe_x1.1": r"Galactic EFE $\times 1.1$",
    "ic_separation_a": r"Sky separation as semi-major axis $a$",
    "no_perspective_corr": r"No 3D perspective correction",
    "banik_cubic_ml": r"Cubic $M_G$--mass relation",
    "monotonic_gamma_e_slope": r"Monotonic increasing $\gamma_e(r)$ ($\Delta\gamma_e \ge 0$)",
}


def _mpl(text: str) -> str:
    """Convert LaTeX table shorthands into matplotlib-mathtext-safe strings."""
    return (
        re.sub(r"\\texttt\{([^}]*)\}", r"\1", text)
        .replace(r"\lessgtr", r"\neq")
        .replace(r"\_", "_")
        .replace(r"\,", " ")
        .replace(r"\le", r"\leq")
        .replace(r"\ge", r"\geq")
        .replace("--", "-")
    )


def _setup_mpl() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def _fmt_pm(val: float, ep: float, em: float, digits: int = 3, signed: bool = True) -> str:
    sign = "+" if signed else ""
    fmt = f"{{:{sign}.{digits}f}}"
    return f"${fmt.format(val)}^{{+{ep:.{digits}f}}}_{{-{em:.{digits}f}}}$"


def _fmt_z(z: float) -> str:
    return f"${z:+.2f}$"


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return float("nan")
    return float(np.corrcoef(x[m], y[m])[0, 1])


def compute_post_unblind_diagnostics(
    dr3: pd.DataFrame,
    dr4_200: pd.DataFrame,
    bg_200: pd.DataFrame,
    tpl: Dict[str, Any],
    tr4: np.ndarray,
    cfg: Dict[str, Any],
    ext_df: pd.DataFrame,
    dr4_rep: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute post-unblinding sub-sample diagnostics, extinction/Teff audit, and parallax bias tests."""
    # Merge DR4 Gaia ap_xp extinction and astrophysical parameters (teff, logg, mh)
    ext1 = ext_df.drop_duplicates("source_id").rename(
        columns={
            "source_id": "source_id_1",
            "ag": "ag_1",
            "ebpminrp": "ebpminrp_1",
            "extinction_origin": "ext_origin_1",
            "teff": "teff_1",
            "logg": "logg_1",
            "mh": "mh_1",
        }
    )
    ext2 = ext_df.drop_duplicates("source_id").rename(
        columns={
            "source_id": "source_id_2",
            "ag": "ag_2",
            "ebpminrp": "ebpminrp_2",
            "extinction_origin": "ext_origin_2",
            "teff": "teff_2",
            "logg": "logg_2",
            "mh": "mh_2",
        }
    )
    dr4_ext = dr4_200.merge(ext1, on="source_id_1", how="left").merge(ext2, on="source_id_2", how="left")

    ag1 = dr4_ext["ag_1"].to_numpy(dtype=float)
    ag2 = dr4_ext["ag_2"].to_numpy(dtype=float)
    eb1 = dr4_ext["ebpminrp_1"].to_numpy(dtype=float)
    eb2 = dr4_ext["ebpminrp_2"].to_numpy(dtype=float)
    both_ag = np.isfinite(ag1) & np.isfinite(ag2)
    both_eb = np.isfinite(eb1) & np.isfinite(eb2)
    ag_pair = np.where(both_ag, 0.5 * (ag1 + ag2), np.where(np.isfinite(ag1), ag1, ag2))
    eb_pair = np.where(both_eb, 0.5 * (eb1 + eb2), np.where(np.isfinite(eb1), eb1, eb2))
    d_pc = dr4_ext["dist_pc"].to_numpy(dtype=float)
    lb_m = (d_pc < 80.0) & np.isfinite(ag_pair)
    far_m = (d_pc >= 80.0) & np.isfinite(ag_pair)

    ap_xp_audit = {
        "n_pairs_total": int(len(dr4_ext)),
        "cov_both_ag_pct": float(100.0 * both_ag.mean()),
        "cov_both_ebpminrp_pct": float(100.0 * both_eb.mean()),
        "median_ag_1": float(np.nanmedian(ag1)),
        "median_ebpminrp_1": float(np.nanmedian(eb1)),
        "median_ag_pair_all": float(np.nanmedian(ag_pair)),
        "median_ag_pair_d_lt_80pc": float(np.nanmedian(ag_pair[lb_m])) if np.any(lb_m) else float("nan"),
        "median_ag_pair_d_80_200pc": float(np.nanmedian(ag_pair[far_m])) if np.any(far_m) else float("nan"),
        "median_abs_ag1_minus_ag2": float(np.nanmedian(np.abs(ag1[both_ag] - ag2[both_ag]))),
        "pearson_corr_ag1_ag2": _safe_pearson(ag1, ag2),
    }

    # Dual-RV convective blueshift / spectral-type zero-point audit (with Gaia DR4 Teff)
    drv_mask = dr4_ext["dual_rv_3d"].to_numpy(dtype=bool)
    rv_sub = dr4_ext.loc[drv_mask].copy()
    t1 = rv_sub["teff_1"].to_numpy(dtype=float)
    t2 = rv_sub["teff_2"].to_numpy(dtype=float)
    dt = t1 - t2
    drv_raw = rv_sub["drv_raw_kms"].to_numpy(dtype=float)
    drv_persp = rv_sub["drv_kms"].to_numpy(dtype=float)
    dcol = rv_sub["bp_rp_2"].to_numpy(dtype=float) - rv_sub["bp_rp_1"].to_numpy(dtype=float)
    valid_t = np.isfinite(dt) & np.isfinite(drv_persp)
    dt_hi = valid_t & (dt >= 300.0)
    dt_tw = valid_t & (np.abs(dt) < 150.0)
    col_hi = np.isfinite(dcol) & np.isfinite(drv_persp) & (dcol >= 0.3)
    col_tw = np.isfinite(dcol) & np.isfinite(drv_persp) & (dcol < 0.1)

    dual_rv_teff_audit = {
        "n_dual_rv_total": int(len(rv_sub)),
        "n_dual_rv_both_teff": int(valid_t.sum()),
        "median_drv_raw_kms": float(np.nanmedian(drv_raw)),
        "median_drv_persp_kms": float(np.nanmedian(drv_persp)),
        "frac_drv_persp_pos": float(np.mean(drv_persp > 0.0)),
        "median_teff1_minus_teff2_k": float(np.nanmedian(dt[valid_t])),
        "n_dteff_ge_300k": int(dt_hi.sum()),
        "median_drv_dteff_ge_300k": float(np.nanmedian(drv_persp[dt_hi])),
        "frac_pos_dteff_ge_300k": float(np.mean(drv_persp[dt_hi] > 0.0)),
        "n_dteff_abs_lt_150k": int(dt_tw.sum()),
        "median_drv_dteff_abs_lt_150k": float(np.nanmedian(drv_persp[dt_tw])),
        "frac_pos_dteff_abs_lt_150k": float(np.mean(drv_persp[dt_tw] > 0.0)),
        "n_dcol_ge_0p3": int(col_hi.sum()),
        "median_drv_dcol_ge_0p3": float(np.nanmedian(drv_persp[col_hi])),
        "frac_pos_dcol_ge_0p3": float(np.mean(drv_persp[col_hi] > 0.0)),
        "n_dcol_lt_0p1": int(col_tw.sum()),
        "median_drv_dcol_lt_0p1": float(np.nanmedian(drv_persp[col_tw])),
        "frac_pos_dcol_lt_0p1": float(np.mean(drv_persp[col_tw] > 0.0)),
    }

    # Exact subsample partitions on DR4 200 pc
    dr3_keys = set(zip(dr3["source_id_1"].astype(int), dr3["source_id_2"].astype(int))) | set(
        zip(dr3["source_id_2"].astype(int), dr3["source_id_1"].astype(int))
    )
    in_dr3 = np.array(
        [(int(a), int(b)) in dr3_keys for a, b in zip(dr4_ext["source_id_1"], dr4_ext["source_id_2"])]
    )
    gmax = np.maximum(
        dr4_ext["phot_g_mean_mag_1"].to_numpy(dtype=float),
        dr4_ext["phot_g_mean_mag_2"].to_numpy(dtype=float),
    )
    m1 = dr4_ext["mass_1"].to_numpy(dtype=float)
    m2 = dr4_ext["mass_2"].to_numpy(dtype=float)
    q = np.minimum(m1, m2) / np.maximum(m1, m2)
    r_arr = dr4_ext["r_sky_kau"].to_numpy(dtype=float)
    vt_arr = dr4_ext["v_tilde"].to_numpy(dtype=float)

    bright_m = gmax < 13.5
    faint_m = gmax >= 13.5

    subsample_details = {
        "bright_ctrl_frac_q_ge_0p85": float(np.mean(q[bright_m & (r_arr >= 0.5) & (r_arr < 2.0)] >= 0.85)),
        "faint_ctrl_frac_q_ge_0p85": float(np.mean(q[faint_m & (r_arr >= 0.5) & (r_arr < 2.0)] >= 0.85)),
        "twin_frac_0p5_1p0_kau": float(np.mean(q[(r_arr >= 0.5) & (r_arr < 1.0)] >= 0.95)),
        "twin_frac_10_30_kau": float(np.mean(q[(r_arr >= 10.0) & (r_arr <= 30.0)] >= 0.95)),
        "twin_med_vt_0p5_1p0_kau": float(np.median(vt_arr[(r_arr >= 0.5) & (r_arr < 1.0) & (q >= 0.95)])),
        "nontwin_med_vt_0p5_1p0_kau": float(np.median(vt_arr[(r_arr >= 0.5) & (r_arr < 1.0) & (q < 0.95)])),
        "bright_nontwin_wide_gt1p0_pct": float(100.0 * np.mean(vt_arr[bright_m & (q < 0.85) & (r_arr >= 10.0)] > 1.0)),
        "bright_nontwin_wide_gt1p5_pct": float(100.0 * np.mean(vt_arr[bright_m & (q < 0.85) & (r_arr >= 10.0)] > 1.5)),
        "faint_nontwin_wide_gt1p0_pct": float(100.0 * np.mean(vt_arr[faint_m & (q < 0.85) & (r_arr >= 10.0)] > 1.0)),
        "faint_nontwin_wide_gt1p5_pct": float(100.0 * np.mean(vt_arr[faint_m & (q < 0.85) & (r_arr >= 10.0)] > 1.5)),
    }

    # 1. Exact parallax zero-point recalibration via compute_relative_kinematics()
    plx_df = dr4_ext.copy()
    b1 = np.where(np.isfinite(plx_df["tentative_parallax_bias_1"]), plx_df["tentative_parallax_bias_1"].to_numpy(dtype=float), 0.0)
    b2 = np.where(np.isfinite(plx_df["tentative_parallax_bias_2"]), plx_df["tentative_parallax_bias_2"].to_numpy(dtype=float), 0.0)
    plx_df["parallax_1"] = plx_df["parallax_1"].to_numpy(dtype=float) - b1
    plx_df["parallax_2"] = plx_df["parallax_2"].to_numpy(dtype=float) - b2
    plx_df = compute_relative_kinematics(
        plx_df,
        apply_perspective=True,
        ml_method="pecaut_mamajek",
        dual_rv_sigma_max_kms=float(cfg.get("dual_rv_sigma_max_kms", 0.30)),
    )
    dmg_max = float(cfg.get("delta_mg_ms_max", 0.8))
    sv_max = float(cfg["sigma_v_max_kms"])
    sv_vc_max = float(cfg["sigma_v_over_vc_max"])
    v_fit_max = float(cfg["v_tilde_max_fit"])
    r_lo, r_hi = [float(x) for x in cfg["r_sky_kau_range"]]
    plx_valid = (
        np.isfinite(plx_df["mass_tot"])
        & np.isfinite(plx_df["v_tilde"])
        & (plx_df["r_sky_kau"] >= r_lo)
        & (plx_df["r_sky_kau"] <= r_hi)
        & (plx_df["v_tilde"] <= v_fit_max)
        & (np.abs(plx_df["delta_mg_ms_1"]) < dmg_max)
        & (np.abs(plx_df["delta_mg_ms_2"]) < dmg_max)
        & (plx_df["sigma_v_sky_kms"] <= sv_max)
        & (plx_df["sigma_v_tilde"] <= sv_vc_max)
    )
    df_plx = plx_df.loc[plx_valid].reset_index(drop=True)
    gmax_plx = np.maximum(df_plx["phot_g_mean_mag_1"].to_numpy(dtype=float), df_plx["phot_g_mean_mag_2"].to_numpy(dtype=float))
    q_plx = np.minimum(df_plx["mass_1"].to_numpy(dtype=float), df_plx["mass_2"].to_numpy(dtype=float)) / np.maximum(
        df_plx["mass_1"].to_numpy(dtype=float), df_plx["mass_2"].to_numpy(dtype=float)
    )
    df_plx_nt = df_plx.loc[q_plx < 0.85].reset_index(drop=True)
    gmax_plx_nt = gmax_plx[q_plx < 0.85]

    # 2. Gaia DR4 ap_xp extinction sensitivity (explicitly upper-bound / systematics-degenerate)
    df_apxp = dr4_ext.copy()
    ag_sub = np.where(np.isfinite(ag_pair), ag_pair, 0.0)
    eb_sub = np.where(np.isfinite(eb_pair), eb_pair, 0.0)
    mg1_ext = df_apxp["M_G_1"].to_numpy(dtype=float) - ag_sub
    mg2_ext = df_apxp["M_G_2"].to_numpy(dtype=float) - ag_sub
    c1_ext = df_apxp["bp_rp_1"].to_numpy(dtype=float) - eb_sub
    c2_ext = df_apxp["bp_rp_2"].to_numpy(dtype=float) - eb_sub
    m1_e, _ = estimate_masses(mg1_ext, c1_ext, method="pecaut_mamajek")
    m2_e, _ = estimate_masses(mg2_ext, c2_ext, method="pecaut_mamajek")
    mt_e = m1_e + m2_e
    df_apxp["mass_1"] = m1_e
    df_apxp["mass_2"] = m2_e
    df_apxp["mass_tot"] = mt_e
    df_apxp["v_circ_kms"] = np.sqrt(G_AU_MSUN_KMS2 * mt_e / np.maximum(df_apxp["r_sky_au"].to_numpy(dtype=float), 1.0))
    df_apxp["v_tilde"] = df_apxp["v_sky_kms"].to_numpy(dtype=float) / df_apxp["v_circ_kms"].to_numpy(dtype=float)
    df_apxp["sigma_v_tilde"] = df_apxp["sigma_v_sky_kms"].to_numpy(dtype=float) / df_apxp["v_circ_kms"].to_numpy(dtype=float)
    ap_ok = np.isfinite(mt_e) & np.isfinite(df_apxp["v_tilde"]) & (df_apxp["v_tilde"] <= v_fit_max) & (df_apxp["sigma_v_tilde"] <= sv_vc_max)
    df_apxp = df_apxp.loc[ap_ok].reset_index(drop=True)
    gmax_apxp = np.maximum(df_apxp["phot_g_mean_mag_1"].to_numpy(dtype=float), df_apxp["phot_g_mean_mag_2"].to_numpy(dtype=float))

    unified_specs = [
        (key, label, dr4_ext.loc[mask].reset_index(drop=True), gmax[mask])
        for key, label, mask in [
            ("in_DR3", "DR4 pairs also in DR3 strict sample", in_dr3),
            ("new_in_DR4", "DR4-only pairs (newly admitted)", ~in_dr3),
            ("bright_Gmax<13.5", r"Bright pairs ($\max G < 13.5$)", bright_m),
            ("faint_Gmax>=13.5", r"Faint pairs ($\max G \ge 13.5$)", faint_m),
            ("in_DR3_bright", r"DR3-matched $\cap$ bright ($\max G < 13.5$)", in_dr3 & bright_m),
            ("in_DR3_faint", r"DR3-matched $\cap$ faint ($\max G \ge 13.5$)", in_dr3 & faint_m),
            ("new_DR4_bright", r"DR4-only $\cap$ bright ($\max G < 13.5$)", (~in_dr3) & bright_m),
            ("new_DR4_faint", r"DR4-only $\cap$ faint ($\max G \ge 13.5$)", (~in_dr3) & faint_m),
            ("non_twins_q<0.85", r"Non-twins ($q < 0.85$)", q < 0.85),
            ("twins_q>=0.95", r"Equal-mass twins ($q \ge 0.95$)", q >= 0.95),
            ("bright_non_twins_q<0.85", r"Bright non-twins ($\max G < 13.5,\, q < 0.85$)", bright_m & (q < 0.85)),
            ("faint_non_twins_q<0.85", r"Faint non-twins ($\max G \ge 13.5,\, q < 0.85$)", faint_m & (q < 0.85)),
            ("local_bubble_d<100pc", r"Local Bubble ($d < 100\,$pc, low dust)", d_pc < 100.0),
        ]
    ] + [
        ("plx_bias_corr", r"Parallax zero-point corr. ($\varpi - \Delta\varpi_{\mathrm{bias}}$)", df_plx, gmax_plx),
        ("dust_dr4_ap_xp", r"Gaia DR4 XP $A_G$ sensitivity (upper bound)", df_apxp, gmax_apxp),
        ("plx_bias_nontwins", r"Parallax bias corr. + non-twins ($q < 0.85$)", df_plx_nt, gmax_plx_nt),
    ]

    rows: List[Dict[str, Any]] = []
    for key, label, sub, gmax_sub in unified_specs:
        fit = fit_banik_2d_likelihood(sub, tpl, tr4, bg_200, cfg, gravity_model="mond_simple")
        r_sub = sub["r_sky_kau"].to_numpy(dtype=float)
        vt_sub = sub["v_tilde"].to_numpy(dtype=float)
        ctrl_m = (r_sub >= 0.5) & (r_sub < 2.0)
        wide_m = (r_sub >= 5.0) & (r_sub <= 30.0)
        ctrl_med = float(np.median(vt_sub[ctrl_m]))
        wide_med = float(np.median(vt_sub[wide_m]))
        rows.append(
            {
                "key": key,
                "label": label,
                "n_pairs": int(len(sub)),
                "median_mass_msun": float(sub["mass_tot"].median()),
                "median_gmax": float(np.median(gmax_sub)),
                "n_ctrl": int(ctrl_m.sum()),
                "ctrl_vtilde_med": ctrl_med,
                "n_wide": int(wide_m.sum()),
                "wide_vtilde_med": wide_med,
                "wide_over_ctrl": wide_med / max(ctrl_med, 1e-12),
                "alpha_grav": float(fit["alpha_grav"]),
                "err_plus": float(fit["err_plus"]),
                "err_minus": float(fit["err_minus"]),
                "z_newton": float(fit["z_newton"]),
                "z_mond_simple": float(fit["z_alt_model"]),
                "f_triple": float(fit["nuisance_mle"]["f_triple"]),
                "gamma_e_low": float(fit["nuisance_mle"]["gamma_e_low"]),
                "gamma_e_high": float(fit["nuisance_mle"]["gamma_e_high"]),
            }
        )

    # Append unrestricted radial eccentricity slope row from main DR4 report
    fg = dr4_rep["free_gamma_e_slope_200pc"]
    r_all = dr4_ext["r_sky_kau"].to_numpy(dtype=float)
    vt_all = dr4_ext["v_tilde"].to_numpy(dtype=float)
    ctrl_all = float(np.median(vt_all[(r_all >= 0.5) & (r_all < 2.0)]))
    wide_all = float(np.median(vt_all[(r_all >= 5.0) & (r_all <= 30.0)]))
    rows.append(
        {
            "key": "free_gamma_e_slope",
            "label": r"Unrestricted $\gamma_e(r)$ slope ($\Delta\gamma_e \lessgtr 0$)",
            "n_pairs": int(fg["n_pairs"]),
            "median_mass_msun": float(dr4_ext["mass_tot"].median()),
            "median_gmax": float(np.median(gmax)),
            "n_ctrl": int(((r_all >= 0.5) & (r_all < 2.0)).sum()),
            "ctrl_vtilde_med": ctrl_all,
            "n_wide": int(((r_all >= 5.0) & (r_all <= 30.0)).sum()),
            "wide_vtilde_med": wide_all,
            "wide_over_ctrl": wide_all / max(ctrl_all, 1e-12),
            "alpha_grav": float(fg["alpha_grav"]),
            "err_plus": float(fg["err_plus"]),
            "err_minus": float(fg["err_minus"]),
            "z_newton": float(fg["z_newton"]),
            "z_mond_simple": float(fg["z_mond_simple"]),
            "f_triple": float(fg["f_triple"]),
            "gamma_e_low": float(fg["gamma_e_low"]),
            "gamma_e_high": float(fg["gamma_e_high"]),
            "delta_ll_vs_flat": float(fg["ll_max"] - dr4_rep["co_primary_200pc"]["banik_2d_models"]["mond_simple"]["ll_max"]),
        }
    )

    return {
        "diagnostics_200pc": rows,
        "ap_xp_audit": ap_xp_audit,
        "dual_rv_teff_audit": dual_rv_teff_audit,
        "subsample_details": subsample_details,
    }


def write_tables(
    dr3_cf: Dict[str, Any],
    dr4_cf: Dict[str, Any],
    mocks: Dict[str, Any],
    dr3_rep: Dict[str, Any],
    dr4_rep: Dict[str, Any],
    v1p5_rep: Dict[str, Any],
    diag_rows: List[Dict[str, Any]],
    cfg: Dict[str, Any],
) -> None:
    """Write all booktabs LaTeX tables directly from verified JSON artifacts."""
    GEN_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Cutflow table (reconciled exactly to catalog.py)
    step_labels = [
        ("input_stars", r"Initial Gaia Archive query ($d<250\,$pc, $|b|>15^\circ$, $G<17$)"),
        ("base_astrometry_stars", r"Sample distance horizon ($d<200$ or $250\,$pc)"),
        ("spatial_candidate_pairs", r"Initial sky-position pair matches ($r_{\mathrm{sky}} \le 34.5\,$kAU)"),
        ("parallax_consistent_pairs", r"Parallax consistency ($|\Delta\varpi| \le \sqrt{9\sigma_{\Delta\varpi}^2+\Delta\varpi_{\mathrm{depth}}^2}$, $[0.425,34.5]\,$kAU)"),
        ("in_sep_window_pairs", r"Fiducial projected separation ($0.5 \le r_{\mathrm{sky}} \le 30\,$kAU)"),
        ("isolated_pairs", r"Resolved companion isolation ($<5''$ or $\max(2 r_{\mathrm{sky}}, 30'')$)"),
        ("after_parallax_snr_20", r"Parallax S/N $\varpi/\sigma_\varpi \ge 20$ (both stars)"),
        ("after_ruwe", r"Renormalized unit weight error $\mathrm{RUWE} < 1.2$"),
        ("after_aen_vis_ipd_nss", r"$\mathrm{AEN} < 1\,$mas, $N_{\mathrm{vis}}\ge 8$, $\mathrm{IPD}\le 2$"),
        ("after_dr4_source_flags", r"DR4 caution flags (astrometry / blending / double-lined)"),
        ("after_dr4_nss_internal", r"DR4 NSS internal-companion veto (5 tables)"),
        ("after_dr4_nss_partner_triple", r"DR4 partner-aware resolved/multiplicity triple veto"),
        ("after_main_sequence_cmd", r"Main-sequence $|\Delta M_G| < 0.8\,$mag \& BP/RP flux excess \citep{Evans2018}"),
        ("final_clean_pairs", r"Velocity precision ($\sigma_{\tilde{v}}\le 0.06$, $\sigma_{v}\le 0.10\,\mathrm{km\,s^{-1}}$, $\tilde{v}\le 5$)"),
    ]
    c3 = dr3_cf["cutflow"]
    c4_200 = dr4_cf["200pc"]["cutflow"]
    c4_250 = dr4_cf["250pc"]["cutflow"]
    lines = [
        r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule",
        r"Selection stage & DR3 (200\,pc) & DR4 (200\,pc) & DR4 (250\,pc) \\",
        r"\midrule",
    ]
    for key, desc in step_labels:
        lines.append(f"{desc} & {c3[key]:,} & {c4_200[key]:,} & {c4_250[key]:,} \\\\")
    lines.extend(
        [
            r"\midrule",
            f"Shifted-sky chance pairs (10 RA shifts; per-catalog rate) & {dr3_cf['n_shifted_sky_chance_pairs']:,} ({dr3_cf['chance_rate_estimated_pct']:.3f}\\%) "
            f"& {dr4_cf['200pc']['n_shifted_sky_chance_pairs']:,} ({dr4_cf['200pc']['chance_rate_estimated_pct']:.3f}\\%) "
            f"& {dr4_cf['250pc']['n_shifted_sky_chance_pairs']:,} ({dr4_cf['250pc']['chance_rate_estimated_pct']:.3f}\\%) \\\\",
            f"3D dual-RV subsample ($\\sigma_{{v,\\mathrm{{3D}}}}\\le 0.30\\,\\mathrm{{km\\,s^{{-1}}}}$) & {dr3_cf['n_dual_rv_3d']:,} & {dr4_cf['200pc']['n_dual_rv_3d']:,} & {dr4_cf['250pc']['n_dual_rv_3d']:,} \\\\",
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
    (GEN_DIR / "table_cutflow.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. Mock validation table
    mock_rows = [
        ("newton_clean", r"Newton clean ($N=15{,}000$)", "$0.000$", "$0.000$"),
        ("newton_contaminated", r"Newton + triples + chance", "$0.250$", "$0.000$"),
        ("qumond_fast_contaminated", r"Fast-return QUMOND + triples", "$0.200$", "$0.069$"),
        ("mond_simple_contaminated", r"Simple QUMOND + triples", "$0.200$", "$1.000$"),
    ]
    lines = [
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"Mock suite & True $f_{\mathrm{tr}}$ & True $\alpha$ & Recovered $\alpha_{\mathrm{Simple}}$ & $\hat{f}_{\mathrm{tr}}$ & Naive $\gamma_{\mathrm{med}}$ & Mix $\gamma_g$ ($g_N < 10^{-10}$) \\",
        r"\midrule",
    ]
    sc = mocks["scenarios"]
    for sk, slbl, tf, ta in mock_rows:
        s = sc[sk]
        b = s["banik_2d"]
        bf = s["boufourou"]
        low = s["chae"]["bins_2d"][0]
        lines.append(
            f"{slbl} & {tf} & {ta} & {_fmt_pm(b['alpha_grav'], b['err_plus'], b['err_minus'])} "
            f"& ${b['nuisance_mle']['f_triple']:.3f}$ & ${bf['gamma_naive_median']:.3f}\\pm{bf['gamma_naive_err']:.3f}$ "
            f"& {_fmt_pm(low['gamma_g_mixture'], low['gamma_g_mixture_err_plus'], low['gamma_g_mixture_err_minus'], signed=False)} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (GEN_DIR / "table_mocks.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 3. 6-Model Comparison table (v2.0 200 pc & 250 pc + immutable v1.5 baseline + v2.0 DR3 calibration)
    lines = [
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"Gravity model & $\Delta v_{\mathrm{EFE}}$ & DR4 200\,pc $\alpha_{\mathrm{grav}}$ & $z_{\mathrm{N}}$ / $z_{\mathrm{M}}$ (200\,pc) & DR4 250\,pc $\alpha_{\mathrm{grav}}$ & $z_{\mathrm{N}}$ / $z_{\mathrm{M}}$ (250\,pc) \\",
        r"\midrule",
    ]
    a0 = float(cfg["galactic_efe"]["a0_m_s2"])
    g_e = float(cfg["galactic_efe"]["g_e_over_a0"]) * a0
    v_deltas: Dict[str, str] = {}
    for base_mk, aqual_mk, a_sc in (
        ("mond_simple", "mond_simple_aqual", a0),
        ("mond_mls", "mond_mls_aqual", a0),
        ("mond_standard", None, a0),
        ("qumond_fast", None, float(cfg["models"]["qumond_fast"]["a_m_s2"])),
    ):
        g_ne = solve_newtonian_external_field(NU_REGISTRY[base_mk], a_sc, g_e)
        asy = analytic_asymptotes(NU_REGISTRY[base_mk], a_sc, g_ne)
        v_deltas[base_mk] = f"$+{(asy['v_boost_qumond'] - 1.0) * 100.0:.1f}\\%$"
        if aqual_mk:
            v_deltas[aqual_mk] = f"$+{(asy['v_boost_aqual'] - 1.0) * 100.0:.1f}\\%$"
    m200 = dr4_rep["co_primary_200pc"]["banik_2d_models"]
    m250 = dr4_rep["co_primary_250pc"]["banik_2d_models"]
    for mk, mlbl in MODEL_ORDER:
        a = m200[mk]
        b = m250[mk]
        lines.append(
            f"{mlbl} & {v_deltas[mk]} & {_fmt_pm(a['alpha_grav'], a['err_plus'], a['err_minus'])} "
            f"& {_fmt_z(a['z_newton'])} / {_fmt_z(a['z_alt_model'])} "
            f"& {_fmt_pm(b['alpha_grav'], b['err_plus'], b['err_minus'])} "
            f"& {_fmt_z(b['z_newton'])} / {_fmt_z(b['z_alt_model'])} \\\\"
        )
    lines.append(r"\midrule")
    v15_200 = v1p5_rep["co_primary_200pc"]["banik_2d_models"]
    v15_250 = v1p5_rep["co_primary_250pc"]["banik_2d_models"]
    for mk, lbl in (("mond_simple", r"Pre-reg.\ \texttt{v1.5} lock (Simple QUMOND)"), ("mond_mls", r"Pre-reg.\ \texttt{v1.5} lock (MLS QUMOND)")):
        a = v15_200[mk]
        b = v15_250[mk]
        lines.append(
            f"{lbl} & {v_deltas[mk]} & {_fmt_pm(a['alpha_grav'], a['err_plus'], a['err_minus'])} "
            f"& {_fmt_z(a['z_newton'])} / {_fmt_z(a['z_alt_model'])} "
            f"& {_fmt_pm(b['alpha_grav'], b['err_plus'], b['err_minus'])} "
            f"& {_fmt_z(b['z_newton'])} / {_fmt_z(b['z_alt_model'])} \\\\"
        )
    d3_s = dr3_rep["banik_2d_models"]["mond_simple"]
    lines.append(
        f"DR3 calibration \\texttt{{v2.0}} (Simple QUMOND) & $+19.3\\%$ & {_fmt_pm(d3_s['alpha_grav'], d3_s['err_plus'], d3_s['err_minus'])} "
        f"& {_fmt_z(d3_s['z_newton'])} / {_fmt_z(d3_s['z_alt_model'])} & --- & --- \\\\"
    )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (GEN_DIR / "table_models.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 4. Chae 2D, Boufourou, and 3D dual-RV table
    lines = [
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r"Sample / regime & Method / bin & $N$ & Raw / unclipped & Core trunc. & Forward mixture & $\hat{f}_{\mathrm{tr}}$ \\",
        r"\midrule",
    ]
    for slbl, rep_s in (("DR3 (200\\,pc)", dr3_rep), ("DR4 (200\\,pc)", dr4_rep["co_primary_200pc"]), ("DR4 (250\\,pc)", dr4_rep["co_primary_250pc"])):
        bf = rep_s["boufourou"]
        lines.append(
            f"{slbl} & $r>2\\,$kAU vs ctrl & {bf['n_test']:,} & ${bf['gamma_naive_median']:.3f}\\pm{bf['gamma_naive_err']:.3f}$ "
            f"& ${bf['gamma_tail_truncated']:.3f}\\pm{bf['gamma_trunc_err']:.3f}$ "
            f"& {_fmt_pm(bf['gamma_mixture'], bf['gamma_mixture_err_plus'], bf['gamma_mixture_err_minus'], signed=False)} "
            f"& ${bf['f_triple_fit']:.3f}$ \\\\"
        )
        for b2 in rep_s["chae"]["bins_2d"]:
            bn = {"low_accel": r"$\log g_N < -10.0$", "transition": r"$-10.0 \le \log g_N < -9.0$", "high_accel_ctrl": r"$\log g_N \ge -9.0$"}[b2["bin"]]
            lines.append(
                f" & {bn} & {b2['n']:,} & ${b2['gamma_g_raw']:.3f}\\pm{b2['gamma_g_err']:.3f}$ "
                f"& ${b2['gamma_g_core_truncated']:.3f}\\pm{b2['gamma_g_core_err']:.3f}$ "
                f"& {_fmt_pm(b2['gamma_g_mixture'], b2['gamma_g_mixture_err_plus'], b2['gamma_g_mixture_err_minus'], signed=False)} "
                f"& ${b2['f_triple_bin_fit']:.3f}$ \\\\"
            )
        lines.append(r"\midrule")

    # 3D dual-RV rows for DR4 200 pc and gold (with independent clipped errors)
    ch200 = dr4_rep["co_primary_200pc"]["chae"]
    lines.append(r"\multicolumn{7}{@{}l}{\emph{3D dual-RV anomaly $\Gamma \equiv \log_{10}\sqrt{g_{\mathrm{obs}}/g_N}$ (Gaia DR4 $200\,$pc, noise-matched Newtonian MC baseline)}} \\")
    for b3 in ch200["bins_3d_dual_rv"]:
        bn = {"low_accel": r"Low accel ($<-10.0$)", "transition": r"Transition ($[-10,-9]$)", "high_accel_ctrl": r"High accel ($\ge -9.0$)"}[b3["bin"]]
        lines.append(
            f"3D $\\le 0.30\\,\\mathrm{{km\\,s^{{-1}}}}$ & {bn} & {b3['n_3d']} ({b3['n_3d_clipped_vt2']} clip) "
            f"& ${b3['Gamma_3d_noise_matched']:+.3f}\\pm{b3['Gamma_3d_err']:.3f}$ "
            f"& ${b3['Gamma_3d_clipped_vt2']:+.3f}\\pm{b3['Gamma_3d_clipped_err']:.3f}$ & --- & --- \\\\"
        )
    for b3 in ch200["bins_3d_dual_rv_gold"]:
        bn = {"transition": r"Transition gold ($\le 0.20$)", "high_accel_ctrl": r"High accel gold ($\le 0.20$)"}[b3["bin"]]
        lines.append(
            f"3D gold & {bn} & {b3['n_3d']} ({b3['n_3d_clipped_vt2']} clip) "
            f"& ${b3['Gamma_3d_noise_matched']:+.3f}\\pm{b3['Gamma_3d_err']:.3f}$ "
            f"& ${b3['Gamma_3d_clipped_vt2']:+.3f}\\pm{b3['Gamma_3d_clipped_err']:.3f}$ & --- & --- \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (GEN_DIR / "table_chae_boufourou.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 5. All 12 DR4 Ablations table
    lines = [
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"Sensitivity ablation & $N_{\mathrm{pairs}}$ & $\alpha_{\mathrm{grav}}$ (Simple) & $z_{\mathrm{Newton}}$ & $z_{\mathrm{MOND}}$ & $\hat{f}_{\mathrm{triple}}$ & $\gamma_{\mathrm{mix}}$ \\",
        r"\midrule",
    ]
    for ab in dr4_rep["ablations_200pc"]:
        lbl = ABLATION_LABELS.get(ab["ablation"], ab["ablation"])
        lines.append(
            f"{lbl} & {ab['n_pairs']:,} & {_fmt_pm(ab['alpha_grav'], ab['err_plus'], ab['err_minus'])} "
            f"& {_fmt_z(ab['z_newton'])} & {_fmt_z(ab['z_mond_simple'])} & ${ab['f_triple']:.3f}$ & ${ab['gamma_mixture']:.3f}$ \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (GEN_DIR / "table_ablations.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 6. DR3-to-DR4 Longitudinal Audit table (exact mutually exclusive decomposition)
    long_rep = dr4_rep["dr3_to_dr4_longitudinal"]
    lines = [
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r"DR3 $\tilde{v}$ stratum & $N_{\mathrm{match}}$ & NSS int. & +Partner triple & +Flags / RUWE & Any DR4 veto & Surv. $\Delta\tilde{v}$ med & $\sigma_4/\sigma_3$ \\",
        r"\midrule",
    ]
    stratum_lbl = {
        "all": f"All matched ({long_rep['match_rate_pct']:.1f}\\%)",
        "core_le_1p0": r"Keplerian core ($\tilde{v}_3 \le 1.0$)",
        "mid_1p0_to_1p5": r"Transition wing ($1.0 < \tilde{v}_3 \le 1.5$)",
        "tail_gt_1p5": r"High-velocity tail ($\tilde{v}_3 > 1.5$)",
    }
    for st in long_rep["strata"]:
        lines.append(
            f"{stratum_lbl[st['stratum']]} & {st['n']:,} & {st['pct_excl_nss_internal']:.2f}\\% "
            f"& {st['pct_excl_partner_triple']:.2f}\\% & {st['pct_excl_ruwe_aen_flags']:.2f}\\% "
            f"& {st['pct_flagged_any_dr4']:.2f}\\% & ${st['median_delta_vt_surviving']:+.4f}$ & {st['median_sigma_vt_ratio_dr4_over_dr3']:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (GEN_DIR / "table_longitudinal.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 7. Post-unblinding bright/faint, 2x2, free slope, and zero-point diagnostics table
    lines = [
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"Post-unblinding subsample & $N_{\mathrm{pairs}}$ & Med $M_{\mathrm{tot}}$ & $\tilde{v}_{\mathrm{wide}}/\tilde{v}_{\mathrm{ctrl}}$ & $\alpha_{\mathrm{grav}}$ (Simple) & $z_{\mathrm{N}}$ / $z_{\mathrm{M}}$ & $\hat{f}_{\mathrm{triple}}$ \\",
        r"\midrule",
    ]
    for r in diag_rows:
        lines.append(
            f"{r['label']} & {r['n_pairs']:,} & ${r['median_mass_msun']:.2f}\\,M_\\odot$ "
            f"& ${r['wide_over_ctrl']:.3f}$ & {_fmt_pm(r['alpha_grav'], r['err_plus'], r['err_minus'])} "
            f"& {_fmt_z(r['z_newton'])} / {_fmt_z(r['z_mond_simple'])} & ${r['f_triple']:.3f}$ \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (GEN_DIR / "table_post_unblind_diag.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_pdf_slice(
    tpl: Dict[str, Any],
    tr4: np.ndarray,
    bg: pd.DataFrame,
    pairs: pd.DataFrame,
    model_key: str,
    alpha: float,
    f_tr: float,
    ge: float,
    f_ch: float,
    r_lo: float,
    r_hi: float,
    n_counts_per_bin: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize normalized projected v_tilde PDF using exact convolution, quantile warp, and chance PDF."""
    r_edges = np.asarray(tpl["r_edges_kau"], dtype=float)
    vt_edges = np.asarray(tpl["vt_edges"], dtype=float)
    vt_c = 0.5 * (vt_edges[:-1] + vt_edges[1:])
    ge_grid = np.asarray(tpl["gamma_e_grid"], dtype=float)

    r_vals = pairs["r_sky_kau"].to_numpy(dtype=float)
    svt_vals = pairs["sigma_v_tilde"].to_numpy(dtype=float)
    sigma_per_bin = np.zeros(len(r_edges) - 1, dtype=float)
    for b in range(len(r_edges) - 1):
        m = (r_vals >= r_edges[b]) & (r_vals < r_edges[b + 1])
        sigma_per_bin[b] = float(np.median(svt_vals[m])) if np.any(m) else 0.03

    pn_raw = _interp_template(np.asarray(tpl["newton"]), ge_grid, ge)
    pm_raw = _interp_template(np.asarray(tpl[model_key]), ge_grid, ge)
    pn_conv = _convolve_rows(pn_raw, vt_edges, sigma_per_bin)
    pm_conv = _convolve_rows(pm_raw, vt_edges, sigma_per_bin)
    tr_conv = _convolve_rows(tr4, vt_edges, sigma_per_bin)
    ch_pdf = _chance_pdf_from_bg(bg, r_edges, vt_edges)

    r_centers = np.sqrt(r_edges[:-1] * r_edges[1:])
    pdf_2d = np.zeros((len(r_edges) - 1, len(vt_c)), dtype=float)
    for b in range(len(r_edges) - 1):
        p_wb = _quantile_warp_pdf(pn_conv[b], pm_conv[b], vt_edges, alpha, eps_floor=1e-10)
        w_ch_b = float(np.clip(f_ch * (r_centers[b] / 10.0) ** 1.5, 0.0, 0.45))
        w_tr_b = float(np.clip(f_tr, 0.0, 0.60)) * (1.0 - w_ch_b)
        w_wb_b = max(1.0 - w_ch_b - w_tr_b, 0.0)
        row = w_wb_b * p_wb + w_tr_b * tr_conv[b] + w_ch_b * ch_pdf[b]
        pdf_2d[b] = row / max(float(row.sum()), 1e-12)

    sel = (r_edges[:-1] >= r_lo - 1e-9) & (r_edges[1:] <= r_hi + 1e-9)
    weights = np.maximum(n_counts_per_bin[sel], 1e-6)
    weights /= weights.sum()
    comb = (weights[:, None] * pdf_2d[sel]).sum(axis=0)
    comb /= np.maximum(np.sum(comb * np.diff(vt_edges)), 1e-12)
    return vt_c, comb


def build_figures(
    dr3: pd.DataFrame,
    dr4_200: pd.DataFrame,
    bg_200: pd.DataFrame,
    tpl: Dict[str, Any],
    tr3_pdf: np.ndarray,
    tr4_200: np.ndarray,
    tr4_250: np.ndarray,
    cfg: Dict[str, Any],
    dr3_rep: Dict[str, Any],
    dr4_rep: Dict[str, Any],
    diag_rows: List[Dict[str, Any]],
) -> None:
    """Create 5 vector PDF figures + 300 dpi PNG previews in paper/figures/."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _setup_mpl()

    def _save(fig: plt.Figure, name: str) -> None:
        fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # --- Figure 1: Control vs Deep EFE v_tilde distributions ---
    r_edges = np.asarray(tpl["r_edges_kau"], dtype=float)
    r4 = dr4_200["r_sky_kau"].to_numpy(dtype=float)
    vt4 = dr4_200["v_tilde"].to_numpy(dtype=float)
    r3 = dr3["r_sky_kau"].to_numpy(dtype=float)
    vt3 = dr3["v_tilde"].to_numpy(dtype=float)
    counts_r4 = np.array([int(((r4 >= r_edges[i]) & (r4 < r_edges[i + 1])).sum()) for i in range(len(r_edges) - 1)], dtype=float)
    mle_200 = dr4_rep["co_primary_200pc"]["banik_2d_models"]["mond_simple"]

    bins_hist = np.linspace(0.0, 2.8, 36)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    panels = [
        (axes[0], 0.5, 2.0, r"Control ($0.5 \leq r_{\mathrm{sky}} < 2.0$ kAU)"),
        (axes[1], 10.0, 30.0, r"Deep EFE ($10.0 \leq r_{\mathrm{sky}} \leq 30.0$ kAU)"),
    ]
    for ax, rlo, rhi, title in panels:
        m4 = (r4 >= rlo) & (r4 < rhi) if rhi < 30.0 else (r4 >= rlo) & (r4 <= rhi)
        m3 = (r3 >= rlo) & (r3 < rhi) if rhi < 30.0 else (r3 >= rlo) & (r3 <= rhi)
        ax.hist(vt4[m4], bins=bins_hist, density=True, color="#A8C5DA", edgecolor="#7094AF", linewidth=0.5, alpha=0.82, label=f"DR4 200 pc ($N={m4.sum():,}$)")
        ax.hist(vt3[m3], bins=bins_hist, density=True, histtype="step", color=C_GRAY, linewidth=1.1, linestyle=":", label=f"DR3 200 pc ($N={m3.sum():,}$)")
        vt_c, p_newt = _build_pdf_slice(tpl, tr4_200, bg_200, dr4_200, "mond_simple", 0.0, 0.0, mle_200["nuisance_mle"]["gamma_e_low"], 0.0, rlo, rhi, counts_r4)
        _, p_mond = _build_pdf_slice(tpl, tr4_200, bg_200, dr4_200, "mond_simple", 1.0, 0.0, mle_200["nuisance_mle"]["gamma_e_low"], 0.0, rlo, rhi, counts_r4)
        _, p_mix = _build_pdf_slice(
            tpl,
            tr4_200,
            bg_200,
            dr4_200,
            "mond_simple",
            mle_200["alpha_grav"],
            mle_200["nuisance_mle"]["f_triple"],
            mle_200["nuisance_mle"]["gamma_e_low"],
            mle_200["nuisance_mle"]["f_chance_10kau"],
            rlo,
            rhi,
            counts_r4,
        )
        m_v = vt_c <= 2.85
        ax.plot(vt_c[m_v], p_newt[m_v], color="black", linestyle="--", linewidth=1.4, label="Pure Newton (binaries)")
        ax.plot(vt_c[m_v], p_mond[m_v], color=C_VERMILION, linestyle="-.", linewidth=1.5, label="Pure Simple QUMOND")
        ax.plot(vt_c[m_v], p_mix[m_v], color=C_TEAL, linewidth=2.0, label=rf"Best-fit mixture ($\alpha={mle_200['alpha_grav']:+.3f}$)")
        ax.axvline(1.5, color="#999999", linewidth=0.7, linestyle=":")
        ax.set_xlim(0.0, 2.8)
        ax.set_ylim(0.0, 1.56)
        ax.set_xlabel(r"Normalized 2D sky velocity $\tilde{v} \equiv v_{\mathrm{sky}}/v_{\mathrm{circ}}$")
        ax.set_title(title)
        ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    axes[0].set_ylabel("Probability density")
    fig.tight_layout()
    _save(fig, "fig1_vtilde_distributions")

    # --- Figure 2: Profile likelihood & 6-model alpha_grav comparison (split strong/weak right panels) ---
    prof_dr3 = fit_banik_2d_likelihood(
        dr3,
        tpl,
        tr3_pdf,
        pd.read_parquet(ROOT / "data" / "dr3" / "dr3_shifted_sky.parquet"),
        cfg,
        gravity_model="mond_simple",
    )
    prof_200 = fit_banik_2d_likelihood(dr4_200, tpl, tr4_200, bg_200, cfg, gravity_model="mond_simple")
    dr4_250 = pd.read_parquet(ROOT / "data" / "dr4" / "dr4_wide_binaries_250pc.parquet")
    bg_250 = pd.read_parquet(ROOT / "data" / "dr4" / "dr4_shifted_sky_250pc.parquet")
    prof_250 = fit_banik_2d_likelihood(dr4_250, tpl, tr4_250, bg_250, cfg, gravity_model="mond_simple")

    fig = plt.figure(figsize=(10.8, 4.6))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.02, 1.18], wspace=0.34, figure=fig)
    axL = fig.add_subplot(outer[0])
    for lbl, pf, col, ls in (
        (f"DR3 200 pc ($N={prof_dr3['n_pairs']:,}$)", prof_dr3, C_GRAY, ":"),
        (f"DR4 200 pc ($N={prof_200['n_pairs']:,}$)", prof_200, C_NAVY, "-"),
        (f"DR4 250 pc ($N={prof_250['n_pairs']:,}$)", prof_250, C_TEAL, "-."),
    ):
        g = np.asarray(pf["profile_grid"])
        ll = np.asarray(pf["profile_logl"])
        axL.plot(g, ll - ll.max(), color=col, linestyle=ls, linewidth=2.0, label=lbl)
    axL.axhline(-0.5, color="#888888", linestyle="--", linewidth=0.9)
    axL.axhline(-4.5, color="#888888", linestyle=":", linewidth=0.9)
    axL.text(0.84, -1.5, r"$1\sigma$", fontsize=8, color="#555555")
    axL.text(0.84, -5.8, r"$3\sigma$", fontsize=8, color="#555555")
    axL.axvline(0.0, color="black", linestyle="--", linewidth=1.0, label="Newton (0)")
    axL.axvline(1.0, color=C_VERMILION, linestyle=":", linewidth=1.3, label="Simple QUMOND (1)")
    axL.set_xlim(-0.42, 1.15)
    axL.set_ylim(-26.0, 0.9)
    axL.set_xlabel(r"Gravity interpolation parameter $\alpha_{\mathrm{grav}}$")
    axL.set_ylabel(r"$\Delta \ln \mathcal{L}$")
    axL.set_title("2D Mixture Profile Likelihood (Simple QUMOND)")
    axL.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.6)

    right_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], height_ratios=[1.85, 1.05], hspace=0.36)
    axR_top = fig.add_subplot(right_gs[0])
    axR_bot = fig.add_subplot(right_gs[1])

    m200 = dr4_rep["co_primary_200pc"]["banik_2d_models"]
    m250 = dr4_rep["co_primary_250pc"]["banik_2d_models"]
    m3 = dr3_rep["banik_2d_models"]

    strong_models = MODEL_ORDER[:4]
    weak_models = MODEL_ORDER[4:]
    for ax_sub, sub_models, title_sub in (
        (axR_top, strong_models, r"Classical MOND Models ($\Delta v_{\mathrm{EFE}} = +16\%$ to $+19\%$)"),
        (axR_bot, weak_models, r"Weak-Boost Models ($\Delta v_{\mathrm{EFE}} = +1.3\%$ to $+3.6\%$)"),
    ):
        y_pos = np.arange(len(sub_models))
        lo_x, hi_x = 0.0, 1.0
        for off, lbl, src, col, mk in (
            (-0.22, "DR3 200 pc", m3, C_GRAY, "s"),
            (0.0, "DR4 200 pc", m200, C_NAVY, "o"),
            (+0.22, "DR4 250 pc", m250, C_TEAL, "^"),
        ):
            vals = [src[k]["alpha_grav"] for k, _ in sub_models]
            em = [src[k]["err_minus"] for k, _ in sub_models]
            ep = [src[k]["err_plus"] for k, _ in sub_models]
            lo_x = min(lo_x, *(v - m for v, m in zip(vals, em)))
            hi_x = max(hi_x, *(v + p for v, p in zip(vals, ep)))
            ax_sub.errorbar(vals, y_pos + off, xerr=[em, ep], fmt=mk, color=col, capsize=2.8, markersize=5.0, linewidth=1.3, label=lbl)
        ax_sub.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
        ax_sub.axvline(1.0, color=C_VERMILION, linestyle=":", linewidth=1.3)
        ax_sub.set_yticks(y_pos)
        ax_sub.set_yticklabels([lbl for _, lbl in sub_models], fontsize=8.4)
        ax_sub.invert_yaxis()
        ax_sub.set_xlim(lo_x - 0.08, max(1.12, hi_x + 0.12))
        ax_sub.set_title(title_sub, fontsize=9.6)
    axR_top.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.6)
    axR_bot.set_xlabel(r"Best-fit $\alpha_{\mathrm{grav}}$ ($1\sigma$ profile interval)")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.91, bottom=0.14)
    _save(fig, "fig2_profile_likelihoods")

    # --- Figure 3: Chae 2D gamma_g and 3D Gamma ---
    b200 = dr4_rep["co_primary_200pc"]["chae"]["bins_2d"]
    b250 = dr4_rep["co_primary_250pc"]["chae"]["bins_2d"]
    gn_x = np.array([-10.75, -9.50, -8.25])
    a0 = float(cfg["galactic_efe"]["a0_m_s2"])
    g_e = float(cfg["galactic_efe"]["g_e_over_a0"]) * a0
    g_ne = solve_newtonian_external_field(NU_REGISTRY["mond_simple"], a0, g_e)
    eta_simp_inf = analytic_asymptotes(NU_REGISTRY["mond_simple"], a0, g_ne)["eta_inf_qumond"]

    fig, (ax2d, ax3d) = plt.subplots(1, 2, figsize=(10.5, 4.1))
    ax2d.errorbar(gn_x - 0.06, [x["gamma_g_raw"] for x in b200], yerr=[x["gamma_g_err"] for x in b200], fmt="s--", color=C_VERMILION, capsize=3, label="Raw naive median (200 pc)")
    ax2d.errorbar(gn_x - 0.01, [x["gamma_g_core_truncated"] for x in b200], yerr=[x["gamma_g_core_err"] for x in b200], fmt="^:", color=C_PURPLE, capsize=3, markersize=5.8, label=r"Core truncated ($\tilde{v} \leq 1.5$)")
    ax2d.errorbar(
        gn_x + 0.04,
        [x["gamma_g_mixture"] for x in b200],
        yerr=[[x["gamma_g_mixture_err_minus"] for x in b200], [x["gamma_g_mixture_err_plus"] for x in b200]],
        fmt="o-",
        color=C_TEAL,
        capsize=3,
        linewidth=1.8,
        label="Mixture likelihood (200 pc)",
    )
    ax2d.errorbar(
        gn_x + 0.09,
        [x["gamma_g_mixture"] for x in b250],
        yerr=[[x["gamma_g_mixture_err_minus"] for x in b250], [x["gamma_g_mixture_err_plus"] for x in b250]],
        fmt="d-",
        color=C_NAVY,
        capsize=3,
        linewidth=1.4,
        label="Mixture likelihood (250 pc)",
    )
    ax2d.axhline(1.0, color="black", linestyle="--", linewidth=1.0, label="Newtonian (1.00)")
    ax2d.axhline(eta_simp_inf, color=C_VERMILION, linestyle=":", linewidth=1.2, label=f"Simple QUMOND asymp. ({eta_simp_inf:.3f})")
    ax2d.set_xlabel(r"$\log_{10}(g_N / [\mathrm{m\,s^{-2}}])$")
    ax2d.set_ylabel(r"Effective gravity ratio $\gamma_g \equiv G_{\mathrm{eff}}/G$")
    ax2d.set_ylim(0.92, 1.48)
    ax2d.set_title("2D Projected Acceleration Bins")
    ax2d.legend(loc="upper right", fontsize=7.4, frameon=True, framealpha=0.92)

    b3_200 = dr4_rep["co_primary_200pc"]["chae"]["bins_3d_dual_rv"]
    b3_gold = dr4_rep["co_primary_200pc"]["chae"]["bins_3d_dual_rv_gold"]
    x3_map = {"low_accel": -10.75, "transition": -9.50, "high_accel_ctrl": -8.25}
    x3 = np.array([x3_map[b["bin"]] for b in b3_200])
    ax3d.errorbar(x3 - 0.04, [b["Gamma_3d_noise_matched"] for b in b3_200], yerr=[b["Gamma_3d_err"] for b in b3_200], fmt="s--", color=C_VERMILION, capsize=3, label=r"Dual-RV unclipped ($\sigma_{v,\mathrm{3D}} \leq 0.30$)")
    ax3d.errorbar(x3 + 0.04, [b["Gamma_3d_clipped_vt2"] for b in b3_200], yerr=[b["Gamma_3d_clipped_err"] for b in b3_200], fmt="o-", color=C_TEAL, capsize=3, linewidth=1.8, label=r"Dual-RV clipped ($\tilde{v}_{\mathrm{3D}} \leq 2.0$)")
    xg = np.array([x3_map[b["bin"]] for b in b3_gold])
    ax3d.errorbar(xg + 0.11, [b["Gamma_3d_clipped_vt2"] for b in b3_gold], yerr=[b["Gamma_3d_clipped_err"] for b in b3_gold], fmt="^:", color=C_NAVY, capsize=3, label=r"Gold ($\sigma_{v,\mathrm{3D}} \leq 0.20$, clipped)")
    gamma_simp_inf = 0.5 * np.log10(eta_simp_inf)
    ax3d.axhline(0.0, color="black", linestyle="--", linewidth=1.0, label="Newtonian (0.00)")
    ax3d.axhline(gamma_simp_inf, color=C_VERMILION, linestyle=":", linewidth=1.2, label=f"Simple QUMOND asymp. (+{gamma_simp_inf:.3f})")
    ax3d.set_xlabel(r"$\log_{10}(g_N / [\mathrm{m\,s^{-2}}])$")
    ax3d.set_ylabel(r"3D anomaly parameter $\Gamma \equiv \log_{10}\sqrt{g_{\mathrm{obs}}/g_N}$")
    ax3d.set_xlim(-11.2, -7.8)
    ax3d.set_ylim(-0.08, 0.34)
    ax3d.set_title("3D Dual-RV Anomaly & Tail-Clip Sensitivity")
    ax3d.legend(loc="upper right", fontsize=7.4, frameon=True, framealpha=0.92)
    fig.tight_layout()
    _save(fig, "fig3_gamma_vs_gn")

    # --- Figure 4: DR3-to-DR4 Longitudinal Audit (exact mutually exclusive fractions) ---
    long_rep = dr4_rep["dr3_to_dr4_longitudinal"]
    strata = [s for s in long_rep["strata"] if s["stratum"] != "all"]
    all_stratum = [s for s in long_rep["strata"] if s["stratum"] == "all"][0]
    slbls = [r"Core ($\tilde{v}_3 \leq 1.0$)", r"Wing ($1.0 < \tilde{v}_3 \leq 1.5$)", r"Tail ($\tilde{v}_3 > 1.5$)"]
    p_nss = np.array([s["pct_excl_nss_internal"] for s in strata])
    p_part_add = np.array([s["pct_excl_partner_triple"] for s in strata])
    p_ruwe_rem = np.array([s["pct_excl_ruwe_aen_flags"] for s in strata])
    p_any = np.array([s["pct_flagged_any_dr4"] for s in strata])

    fig, (axB, axS) = plt.subplots(1, 2, figsize=(10.5, 4.1))
    xs = np.arange(len(strata))
    axB.bar(xs, p_nss, width=0.58, color=C_VERMILION, label="DR4 NSS internal companion")
    axB.bar(xs, p_part_add, width=0.58, bottom=p_nss, color=C_ORANGE, label="+ DR4 partner-aware triple")
    axB.bar(xs, p_ruwe_rem, width=0.58, bottom=p_nss + p_part_add, color=C_NAVY, label="+ RUWE / AEN / source flags")
    for i, tot in enumerate(p_any):
        axB.text(i, tot + 1.2, f"{tot:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axB.set_xticks(xs)
    axB.set_xticklabels(slbls)
    axB.set_ylim(0.0, 58.0)
    axB.set_ylabel("Newly flagged by DR4 (%)")
    axB.set_title("DR4 Multiplicity Exposure of DR3 Clean Pairs")
    axB.legend(loc="upper left", frameon=True, framealpha=0.92)

    long_df = pd.read_parquet(ROOT / "data" / "dr4" / "dr3_dr4_longitudinal.parquet")
    surv = ~long_df["flagged_any"].to_numpy(dtype=bool)
    vt3_l = long_df["v_tilde_dr3"].to_numpy(dtype=float)
    vt4_l = long_df["v_tilde_dr4"].to_numpy(dtype=float)
    axS.scatter(vt3_l[surv], vt4_l[surv], s=5, color=C_NAVY, alpha=0.25, rasterized=True, label=f"Surviving clean ($N={surv.sum():,}$)")
    axS.scatter(vt3_l[~surv], vt4_l[~surv], s=11, color=C_VERMILION, alpha=0.72, label=f"Newly flagged in DR4 ($N={(~surv).sum():,}$)")
    axS.plot([0.0, 3.6], [0.0, 3.6], "k--", linewidth=0.9, label="1:1 line")
    axS.axvline(1.5, color="#888888", linestyle=":", linewidth=0.8)
    axS.axhline(1.5, color="#888888", linestyle=":", linewidth=0.8)
    axS.set_xlim(0.0, 3.6)
    axS.set_ylim(0.0, 3.6)
    axS.set_xlabel(r"DR3 $\tilde{v}$ (34-month baseline)")
    axS.set_ylabel(r"DR4 $\tilde{v}$ (66-month baseline)")
    axS.set_title(rf"Matched Pair Migration ($N={len(long_df):,}$, $\sigma_4/\sigma_3={all_stratum['median_sigma_vt_ratio_dr4_over_dr3']:.3f}$)")
    axS.legend(loc="upper left", frameon=True, framealpha=0.92)
    fig.tight_layout()
    _save(fig, "fig4_dr3_dr4_longitudinal")

    # --- Figure 5: Sensitivity ablations vs Post-unblinding stratified diagnostics ---
    ab_list = dr4_rep["ablations_200pc"]
    all_pts = ab_list + diag_rows
    x_min = min(0.0, *(r["alpha_grav"] - r["err_minus"] for r in all_pts))
    x_max = max(1.0, *(r["alpha_grav"] + r["err_plus"] for r in all_pts))

    fig, (axA, axD) = plt.subplots(1, 2, figsize=(11.6, 6.8), sharex=True)
    ya = np.arange(len(ab_list))
    cols_a = [C_VERMILION if a["ablation"] == "no_dr4_nss_veto" else C_NAVY for a in ab_list]
    for i, a in enumerate(ab_list):
        axA.errorbar(a["alpha_grav"], i, xerr=[[a["err_minus"]], [a["err_plus"]]], fmt="o", color=cols_a[i], capsize=3, markersize=5.0, linewidth=1.4)
    axA.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    axA.axvline(1.0, color=C_VERMILION, linestyle=":", linewidth=1.2)
    axA.set_yticks(ya)
    axA.set_yticklabels([_mpl(ABLATION_LABELS.get(a["ablation"], a["ablation"])) for a in ab_list], fontsize=7.8)
    axA.invert_yaxis()
    axA.set_xlabel(r"Simple QUMOND $\alpha_{\mathrm{grav}}$")
    axA.set_title("DR4 Sensitivity Ablations")

    yd = np.arange(len(diag_rows))
    cols_d = [
        C_TEAL
        if r["key"]
        in (
            "in_DR3",
            "faint_Gmax>=13.5",
            "in_DR3_faint",
            "non_twins_q<0.85",
            "faint_non_twins_q<0.85",
            "local_bubble_d<100pc",
            "plx_bias_corr",
            "plx_bias_nontwins",
            "free_gamma_e_slope",
        )
        else (C_ORANGE if r["key"] == "twins_q>=0.95" else C_NAVY)
        for r in diag_rows
    ]
    for i, r in enumerate(diag_rows):
        axD.errorbar(r["alpha_grav"], i, xerr=[[r["err_minus"]], [r["err_plus"]]], fmt="o", color=cols_d[i], capsize=3, markersize=5.0, linewidth=1.4)
    axD.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    axD.axvline(1.0, color=C_VERMILION, linestyle=":", linewidth=1.2)
    axD.set_yticks(yd)
    axD.set_yticklabels([_mpl(r["label"]) for r in diag_rows], fontsize=7.6)
    axD.invert_yaxis()
    axD.set_xlim(x_min - 0.06, max(1.08, x_max + 0.06))
    axD.set_xlabel(r"Simple QUMOND $\alpha_{\mathrm{grav}}$")
    axD.set_title("Post-Unblinding Stratified Diagnostics (200 pc)")
    fig.tight_layout()
    _save(fig, "fig5_ablations_diagnostics")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures-only", action="store_true", help="Reuse cached post_unblind_diagnostics.json")
    args = parser.parse_args()

    lock = assert_dr4_unblinded(ROOT, unblind_flag=True)
    cfg = json.loads((ROOT / "config" / "protocol_v1.json").read_text(encoding="utf-8"))
    dr3_cf = json.loads((ROOT / "data" / "dr3" / "dr3_cutflow.json").read_text(encoding="utf-8"))
    dr4_cf = json.loads((ROOT / "data" / "dr4" / "dr4_cutflow.json").read_text(encoding="utf-8"))
    mocks = json.loads((ROOT / "results" / "stage1_mocks" / "mock_validation_report.json").read_text(encoding="utf-8"))
    dr3_rep = json.loads((ROOT / "results" / "stage1_dr3" / "dr3_calibration_report.json").read_text(encoding="utf-8"))
    dr4_rep = json.loads((ROOT / "results" / "stage2_dr4" / "dr4_analysis_report.json").read_text(encoding="utf-8"))
    v1p5_rep = json.loads((ROOT / "results" / "stage2_dr4_v1p5_frozen" / "dr4_analysis_report.json").read_text(encoding="utf-8"))

    dr3 = pd.read_parquet(ROOT / "data" / "dr3" / "dr3_wide_binaries.parquet")
    dr4_200 = pd.read_parquet(ROOT / "data" / "dr4" / "dr4_wide_binaries_200pc.parquet")
    bg_200 = pd.read_parquet(ROOT / "data" / "dr4" / "dr4_shifted_sky_200pc.parquet")
    ext_df = pd.read_parquet(ROOT / "data" / "dr4" / "dr4_wb_extinction_teff.parquet")

    tpl = build_template_bank(cfg, cache_path=ROOT / "results" / "templates" / "templates_v2_crn_ge.npz")
    r_edges = np.asarray(tpl["r_edges_kau"], dtype=float)
    vt_edges = np.asarray(tpl["vt_edges"], dtype=float)

    tr3_pdf, _ = load_or_build_triple_pdf(
        ROOT / "results" / "templates" / "triple_pdf_dr3_v2.npz",
        cfg,
        r_edges,
        vt_edges,
        dr4_mode=False,
        n_triples=250_000,
        seed_offset=199,
        dist_max_pc=200.0,
    )
    tr4_200, _ = load_or_build_triple_pdf(
        ROOT / "results" / "templates" / "triple_pdf_dr4_200pc_v2.npz",
        cfg,
        r_edges,
        vt_edges,
        dr4_mode=True,
        n_triples=250_000,
        seed_offset=199,
        dist_max_pc=200.0,
    )
    tr4_250, _ = load_or_build_triple_pdf(
        ROOT / "results" / "templates" / "triple_pdf_dr4_250pc_v2.npz",
        cfg,
        r_edges,
        vt_edges,
        dr4_mode=True,
        n_triples=250_000,
        seed_offset=203,
        dist_max_pc=250.0,
    )

    out_stage2_diag = ROOT / "results" / "stage2_dr4" / "post_unblind_diagnostics.json"
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    if args.figures_only and out_stage2_diag.is_file():
        diag_payload = json.loads(out_stage2_diag.read_text(encoding="utf-8"))
        diag_rows = diag_payload["diagnostics_200pc"]
        for row in diag_rows:
            if row.get("key") == "dust_dr4_ap_xp":
                row["label"] = r"Gaia DR4 XP $A_G$ sensitivity (upper bound)"
        out_stage2_diag.write_text(json.dumps(diag_payload, indent=2) + "\n", encoding="utf-8")
        (GEN_DIR / "post_unblind_diagnostics.json").write_text(json.dumps(diag_payload, indent=2) + "\n", encoding="utf-8")
    else:
        diag_bundle = compute_post_unblind_diagnostics(dr3, dr4_200, bg_200, tpl, tr4_200, cfg, ext_df, dr4_rep)
        diag_payload = {"freeze_lock_root_sha256": lock["root_sha256"], **diag_bundle}
        out_stage2_diag.write_text(json.dumps(diag_payload, indent=2) + "\n", encoding="utf-8")
        (GEN_DIR / "post_unblind_diagnostics.json").write_text(json.dumps(diag_payload, indent=2) + "\n", encoding="utf-8")
        diag_rows = diag_bundle["diagnostics_200pc"]

    write_tables(dr3_cf, dr4_cf, mocks, dr3_rep, dr4_rep, v1p5_rep, diag_rows, cfg)
    build_figures(dr3, dr4_200, bg_200, tpl, tr3_pdf, tr4_200, tr4_250, cfg, dr3_rep, dr4_rep, diag_rows)
    print(f"Generated tables in {GEN_DIR}, figures in {FIG_DIR}, and {out_stage2_diag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
