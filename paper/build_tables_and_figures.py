"""Generate auto-populated LaTeX tables and publication-grade figures for the DR4 paper.

This script lives under ``paper/`` outside the frozen codebase (``src/``, ``scripts/``,
``config/``) so ``FREEZE_LOCK.json`` remains unmodified and cryptographically valid.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from wb_gravity.blinding import assert_dr4_unblinded  # noqa: E402
from wb_gravity.catalog import G_AU_MSUN_KMS2, estimate_masses  # noqa: E402
from wb_gravity.estimators import fit_banik_2d_likelihood  # noqa: E402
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
    "ultra_clean_supp_rv": r"Ultra-clean (+4 NSS\_supp, RV GOF$\le$5)",
    "d_lt_150pc": r"Tighter volume ($d<150\,$pc)",
    "loose_250pc_ruwe1p4": r"Loose cuts ($d<250\,$pc, RUWE$<1.4$)",
    "efe_x0.9": r"Galactic EFE $\times 0.9$",
    "efe_x1.1": r"Galactic EFE $\times 1.1$",
    "ic_separation_a": r"Initial separation as $a$",
    "no_perspective_corr": r"No 3D perspective correction",
    "banik_cubic_ml": r"Cubic $M_G$--mass relation",
    "monotonic_gamma_e_slope": r"Free $\gamma_e(r)$ radial slope",
}


def _mpl(text: str) -> str:
    """Convert LaTeX table shorthands into matplotlib-mathtext-safe strings."""
    return (
        text.replace(r"\_", "_")
        .replace(r"\,", " ")
        .replace(r"\le", r"\leq")
        .replace(r"\ge", r"\geq")
        .replace(r"\leqs", r"\leq")
        .replace(r"\geqs", r"\geq")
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


def compute_post_unblind_diagnostics(
    dr3: pd.DataFrame,
    dr4_200: pd.DataFrame,
    bg_200: pd.DataFrame,
    tpl: Dict[str, Any],
    tr4: np.ndarray,
    cfg: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Compute clearly labeled post-unblinding sub-sample diagnostics on DR4 200 pc."""
    dr3_keys = set(zip(dr3["source_id_1"].astype(int), dr3["source_id_2"].astype(int))) | set(
        zip(dr3["source_id_2"].astype(int), dr3["source_id_1"].astype(int))
    )
    in_dr3 = np.array(
        [(int(a), int(b)) in dr3_keys for a, b in zip(dr4_200["source_id_1"], dr4_200["source_id_2"])]
    )
    gmax = np.maximum(
        dr4_200["phot_g_mean_mag_1"].to_numpy(dtype=float),
        dr4_200["phot_g_mean_mag_2"].to_numpy(dtype=float),
    )
    ruwe_max = np.maximum(
        dr4_200["ruwe_1"].to_numpy(dtype=float),
        dr4_200["ruwe_2"].to_numpy(dtype=float),
    )
    m1 = dr4_200["mass_1"].to_numpy(dtype=float)
    m2 = dr4_200["mass_2"].to_numpy(dtype=float)
    q = np.minimum(m1, m2) / np.maximum(m1, m2)

    def _recalibrate(df: pd.DataFrame, apply_plx_bias: bool = False, apply_dust_ag: bool = False):
        out = df.copy()
        mg1 = df["M_G_1"].to_numpy(dtype=float)
        mg2 = df["M_G_2"].to_numpy(dtype=float)
        if apply_plx_bias:
            b1 = np.where(np.isfinite(df["tentative_parallax_bias_1"]), df["tentative_parallax_bias_1"], 0.0)
            b2 = np.where(np.isfinite(df["tentative_parallax_bias_2"]), df["tentative_parallax_bias_2"], 0.0)
            p1 = df["parallax_1"].to_numpy(dtype=float) - b1
            p2 = df["parallax_2"].to_numpy(dtype=float) - b2
            w1 = 1.0 / np.maximum(df["parallax_error_1"].to_numpy(dtype=float), 1.0e-6) ** 2
            w2 = 1.0 / np.maximum(df["parallax_error_2"].to_numpy(dtype=float), 1.0e-6) ** 2
            p_sys = (w1 * p1 + w2 * p2) / (w1 + w2)
            d_scale = df["parallax_sys"].to_numpy(dtype=float) / p_sys
            out["dist_pc"] = df["dist_pc"].to_numpy(dtype=float) * d_scale
            out["r_sky_au"] = df["r_sky_au"].to_numpy(dtype=float) * d_scale
            out["r_sky_kau"] = df["r_sky_kau"].to_numpy(dtype=float) * d_scale
            out["v_sky_kms"] = df["v_sky_kms"].to_numpy(dtype=float) * d_scale
            mg1 = df["phot_g_mean_mag_1"].to_numpy(dtype=float) + 5.0 * np.log10(p_sys / 100.0)
            mg2 = df["phot_g_mean_mag_2"].to_numpy(dtype=float) + 5.0 * np.log10(p_sys / 100.0)
        if apply_dust_ag:
            ag = np.minimum(
                0.04 * (out["dist_pc"].to_numpy(dtype=float) / 100.0) / np.maximum(np.sin(np.deg2rad(np.abs(df["b_1"].to_numpy(dtype=float)))), 0.25),
                0.30,
            )
            mg1 = mg1 - ag
            mg2 = mg2 - ag
        m1_c, _ = estimate_masses(mg1, df["bp_rp_1"].to_numpy(dtype=float))
        m2_c, _ = estimate_masses(mg2, df["bp_rp_2"].to_numpy(dtype=float))
        mt_c = m1_c + m2_c
        out["mass_1"] = m1_c
        out["mass_2"] = m2_c
        out["mass_tot"] = mt_c
        out["v_circ_kms"] = np.sqrt(G_AU_MSUN_KMS2 * mt_c / out["r_sky_au"].to_numpy(dtype=float))
        out["v_tilde"] = out["v_sky_kms"].to_numpy(dtype=float) / out["v_circ_kms"].to_numpy(dtype=float)
        out["sigma_v_tilde"] = df["sigma_v_tilde"].to_numpy(dtype=float) * (out["v_tilde"].to_numpy(dtype=float) / np.maximum(df["v_tilde"].to_numpy(dtype=float), 1.0e-6))
        valid = np.isfinite(mt_c) & np.isfinite(out["v_tilde"]) & (out["r_sky_kau"] >= 0.5) & (out["r_sky_kau"] <= 30.0) & (out["v_tilde"] <= 5.0)
        return out.loc[valid].reset_index(drop=True), valid

    df_plx, m_plx = _recalibrate(dr4_200, apply_plx_bias=True, apply_dust_ag=False)
    df_ag, m_ag = _recalibrate(dr4_200, apply_plx_bias=False, apply_dust_ag=True)
    df_both, m_both = _recalibrate(dr4_200, apply_plx_bias=True, apply_dust_ag=True)
    q_both = np.minimum(df_both["mass_1"].to_numpy(), df_both["mass_2"].to_numpy()) / np.maximum(df_both["mass_1"].to_numpy(), df_both["mass_2"].to_numpy())
    df_both_nt = df_both.loc[q_both < 0.85].reset_index(drop=True)
    gmax_both_nt = np.maximum(df_both_nt["phot_g_mean_mag_1"].to_numpy(), df_both_nt["phot_g_mean_mag_2"].to_numpy())

    unified_specs = [
        (key, label, dr4_200.loc[mask].reset_index(drop=True), gmax[mask])
        for key, label, mask in [
            ("in_DR3", "DR4 pairs also in DR3 strict sample", in_dr3),
            ("new_in_DR4", "DR4-only pairs (newly passing quality/SNR)", ~in_dr3),
            ("bright_Gmax<13.5", r"Bright pairs ($\max G < 13.5$)", gmax < 13.5),
            ("faint_Gmax>=13.5", r"Faint pairs ($\max G \ge 13.5$)", gmax >= 13.5),
            ("Gmax>=15.0", r"Low-SNR tail ($\max G \ge 15.0$)", gmax >= 15.0),
            ("mass>=1.1", r"Higher mass ($M_{\mathrm{tot}} \ge 1.1\,M_\odot$)", dr4_200["mass_tot"].to_numpy() >= 1.1),
            ("mass<1.1", r"Lower mass ($M_{\mathrm{tot}} < 1.1\,M_\odot$)", dr4_200["mass_tot"].to_numpy() < 1.1),
            ("ruwe<1.05", r"Tighter RUWE ($\max\,\mathrm{RUWE} < 1.05$)", ruwe_max < 1.05),
            ("non_twins_q<0.85", r"Non-twins ($q < 0.85$)", q < 0.85),
            ("twins_q>=0.95", r"Equal-mass twins ($q \ge 0.95$)", q >= 0.95),
            ("bright_non_twins_q<0.85", r"Bright non-twins ($\max G < 13.5,\, q < 0.85$)", (gmax < 13.5) & (q < 0.85)),
            ("faint_non_twins_q<0.85", r"Faint non-twins ($\max G \ge 13.5,\, q < 0.85$)", (gmax >= 13.5) & (q < 0.85)),
        ]
    ] + [
        ("plx_bias_corr", r"Parallax bias corrected ($\varpi - \Delta\varpi_{\mathrm{bias}}$)", df_plx, gmax[m_plx]),
        ("dust_AG_3D", r"3D dust extinction corrected ($A_G \approx 0.09\,\mathrm{mag}$)", df_ag, gmax[m_ag]),
        ("plx_bias_dust_nontwins", r"Plx bias + 3D $A_G$ + non-twins ($q < 0.85$)", df_both_nt, gmax_both_nt),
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
                "gamma_e": float(fit["nuisance_mle"]["gamma_e_low"]),
            }
        )
    return rows


def write_tables(
    dr3_cf: Dict[str, Any],
    dr4_cf: Dict[str, Any],
    mocks: Dict[str, Any],
    dr3_rep: Dict[str, Any],
    dr4_rep: Dict[str, Any],
    diag_rows: List[Dict[str, Any]],
    cfg: Dict[str, Any],
) -> None:
    """Write all booktabs LaTeX tables directly from verified JSON artifacts."""
    GEN_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Cutflow table
    step_labels = [
        ("input_stars", r"Initial TAP star query ($d<250\,$pc, $|b|>15^\circ$, $G<17$)"),
        ("base_astrometry_stars", r"Sample distance horizon ($d<200$ or $250\,$pc)"),
        ("spatial_candidate_pairs", r"Spatial candidate pairs ($r_{\mathrm{sky}} \in [0.25, 45]\,$kAU eq.)"),
        ("parallax_consistent_pairs", r"Parallax consistency ($|\Delta\varpi| < 2\sigma_{\Delta\varpi}$)"),
        ("in_sep_window_pairs", r"Fiducial projected separation ($0.5 \le r_{\mathrm{sky}} \le 30\,$kAU)"),
        ("isolated_pairs", r"No resolved third neighbor ($<5\,$arcsec or $1.2\,r_{\mathrm{sky}}$)"),
        ("after_parallax_snr_20", r"Parallax S/N $\varpi/\sigma_\varpi \ge 20$ (both stars)"),
        ("after_ruwe", r"Renormalized unit weight error $\mathrm{RUWE} < 1.2$"),
        ("after_aen_vis_ipd_nss", r"$\mathrm{AEN} < 1\,$mas, $N_{\mathrm{vis}}\ge 8$, $\mathrm{IPD}\le 2$"),
        ("after_dr4_source_flags", r"DR4 caution flags (unreliable / blended / SB2)"),
        ("after_dr4_nss_internal", r"DR4 NSS internal-companion veto (5 tables)"),
        ("after_dr4_nss_partner_triple", r"DR4 partner-aware resolved/multiplicity triple veto"),
        ("after_main_sequence_cmd", r"Main-sequence $|\Delta M_G| < 0.8\,$mag \& $C^*$ excess filter"),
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
            f"Shifted-sky chance pairs ($\\pm 1.5^\\circ$ RA) & {dr3_cf['n_shifted_sky_chance_pairs']:,} ({dr3_cf['chance_rate_estimated_pct']:.2f}\\%) "
            f"& {dr4_cf['200pc']['n_shifted_sky_chance_pairs']:,} ({dr4_cf['200pc']['chance_rate_estimated_pct']:.2f}\\%) "
            f"& {dr4_cf['250pc']['n_shifted_sky_chance_pairs']:,} ({dr4_cf['250pc']['chance_rate_estimated_pct']:.2f}\\%) \\\\",
            f"3D dual-RV subsample ($\\sigma_{{v,\\mathrm{{3D}}}}\\le 0.30\\,\\mathrm{{km\\,s^{{-1}}}}$) & {dr3_cf['n_dual_rv_3d']:,} & {dr4_cf['200pc']['n_dual_rv_3d']:,} & {dr4_cf['250pc']['n_dual_rv_3d']:,} \\\\",
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
    (GEN_DIR / "table_cutflow.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. Mock validation table
    mock_rows = [
        ("newton_clean", r"Newton clean ($N=15{,}000$)", "$0.000$", "$0.000$", "$1.000$"),
        ("newton_contaminated", r"Newton + triples + chance", "$0.250$", "$0.000$", "$1.000$"),
        ("qumond_fast_contaminated", r"Fast-return QUMOND + triples", "$0.200$", "$0.069$", "$1.027$"),
        ("mond_simple_contaminated", r"Simple QUMOND + triples", "$0.200$", "$1.000$", "$1.423$"),
    ]
    lines = [
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"Mock suite & True $f_{\mathrm{tr}}$ & True $\alpha$ & Recovered $\alpha_{\mathrm{Simple}}$ & $\hat{f}_{\mathrm{tr}}$ & Naive $\gamma_{\mathrm{med}}$ & Mix $\gamma_g$ ($g_N < 10^{-10}$) \\",
        r"\midrule",
    ]
    sc = mocks["scenarios"]
    for sk, slbl, tf, ta, _tg in mock_rows:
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

    # 3. 6-Model Comparison table (DR3 200 pc vs DR4 200 pc vs DR4 250 pc)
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
    d3_s = dr3_rep["banik_2d_models"]["mond_simple"]
    lines.append(
        f"DR3 calibration (Simple QUMOND) & $+19.3\\%$ & {_fmt_pm(d3_s['alpha_grav'], d3_s['err_plus'], d3_s['err_minus'])} "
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
                f"& ${b2['gamma_g_core_truncated']:.3f}$ "
                f"& {_fmt_pm(b2['gamma_g_mixture'], b2['gamma_g_mixture_err_plus'], b2['gamma_g_mixture_err_minus'], signed=False)} "
                f"& ${b2['f_triple_bin_fit']:.3f}$ \\\\"
            )
        lines.append(r"\midrule")

    # 3D dual-RV rows for DR4 200 pc and gold
    ch200 = dr4_rep["co_primary_200pc"]["chae"]
    lines.append(r"\multicolumn{7}{@{}l}{\emph{3D dual-RV anomaly $\Gamma \equiv \log_{10}\sqrt{g_{\mathrm{obs}}/g_N}$ (Gaia DR4 $200\,$pc, noise-matched Newtonian MC baseline)}} \\")
    for b3 in ch200["bins_3d_dual_rv"]:
        bn = {"low_accel": r"Low accel ($<-10.0$)", "transition": r"Transition ($[-10,-9]$)", "high_accel_ctrl": r"High accel ($\ge -9.0$)"}[b3["bin"]]
        lines.append(
            f"3D $\\le 0.30\\,\\mathrm{{km\\,s^{{-1}}}}$ & {bn} & {b3['n_3d']} ({b3['n_3d_clipped_vt2']} clip) "
            f"& ${b3['Gamma_3d_noise_matched']:+.3f}\\pm{b3['Gamma_3d_err']:.3f}$ "
            f"& ${b3['Gamma_3d_clipped_vt2']:+.3f}$ ($\\tilde{{v}}_{{3\\mathrm{{D}}}}\\le 2$) & --- & --- \\\\"
        )
    for b3 in ch200["bins_3d_dual_rv_gold"]:
        bn = {"transition": r"Transition gold ($\le 0.20$)", "high_accel_ctrl": r"High accel gold ($\le 0.20$)"}[b3["bin"]]
        lines.append(
            f"3D gold & {bn} & {b3['n_3d']} ({b3['n_3d_clipped_vt2']} clip) "
            f"& ${b3['Gamma_3d_noise_matched']:+.3f}\\pm{b3['Gamma_3d_err']:.3f}$ "
            f"& ${b3['Gamma_3d_clipped_vt2']:+.3f}$ & --- & --- \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (GEN_DIR / "table_chae_boufourou.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 5. All 12 DR4 Ablations table
    lines = [
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"Pre-registered ablation & $N_{\mathrm{pairs}}$ & $\alpha_{\mathrm{grav}}$ (Simple) & $z_{\mathrm{Newton}}$ & $z_{\mathrm{MOND}}$ & $\hat{f}_{\mathrm{triple}}$ & $\gamma_{\mathrm{mix}}$ \\",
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

    # 6. DR3-to-DR4 Longitudinal Audit table
    lines = [
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r"DR3 $\tilde{v}$ stratum & $N_{\mathrm{match}}$ & NSS int. & Partner triple & Flags / RUWE & Any DR4 veto & Surv. $\Delta\tilde{v}$ med & $\sigma_4/\sigma_3$ \\",
        r"\midrule",
    ]
    stratum_lbl = {
        "all": r"All matched ($91.1\%$)",
        "core_le_1p0": r"Keplerian core ($\tilde{v}_3 \le 1.0$)",
        "mid_1p0_to_1p5": r"Transition wing ($1.0 < \tilde{v}_3 \le 1.5$)",
        "tail_gt_1p5": r"High-velocity tail ($\tilde{v}_3 > 1.5$)",
    }
    for st in dr4_rep["dr3_to_dr4_longitudinal"]["strata"]:
        lines.append(
            f"{stratum_lbl[st['stratum']]} & {st['n']:,} & {st['pct_flagged_nss_internal']:.2f}\\% "
            f"& {st['pct_flagged_nss_partner_triple']:.2f}\\% & {st['pct_flagged_source_flags'] + st['pct_flagged_ruwe_aen']:.2f}\\% "
            f"& {st['pct_flagged_any_dr4']:.2f}\\% & ${st['median_delta_vt_surviving']:+.4f}$ & {st['median_sigma_vt_ratio_dr4_over_dr3']:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (GEN_DIR / "table_longitudinal.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 7. Post-unblinding bright/faint & DR3-overlap diagnostic table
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
    model_key: str,
    alpha: float,
    f_tr: float,
    ge: float,
    f_ch: float,
    r_lo: float,
    r_hi: float,
    n_counts_per_bin: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize normalized projected v_tilde PDF over an r_sky range using exact model mix."""
    r_edges = np.asarray(tpl["r_edges_kau"], dtype=float)
    vt_edges = np.asarray(tpl["vt_edges"], dtype=float)
    vt_c = 0.5 * (vt_edges[:-1] + vt_edges[1:])
    ge_grid = np.asarray(tpl["gamma_e_grid"], dtype=float)

    # Interpolate gamma_e across templates identically to estimators.py
    idx = np.searchsorted(ge_grid, ge)
    if idx <= 0:
        w0, i0, i1 = 1.0, 0, 0
    elif idx >= len(ge_grid):
        w0, i0, i1 = 1.0, len(ge_grid) - 1, len(ge_grid) - 1
    else:
        i0, i1 = idx - 1, idx
        w0 = (ge_grid[i1] - ge) / max(ge_grid[i1] - ge_grid[i0], 1e-12)

    pn = w0 * tpl["newton"][i0] + (1.0 - w0) * tpl["newton"][i1]
    pa = w0 * tpl[model_key][i0] + (1.0 - w0) * tpl[model_key][i1]
    wb = (1.0 - alpha) * pn + alpha * pa

    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    r_lo_edges = r_edges[:-1]
    p_chance_r = np.minimum(0.4, f_ch * (r_centers / 10.0) ** 1.4)
    pdf_2d = (1.0 - p_chance_r)[:, None] * ((1.0 - f_tr) * wb + f_tr * tr4) + p_chance_r[:, None] * (1.0 / max(len(vt_c), 1))

    sel = (r_lo_edges >= r_lo - 1e-9) & (r_edges[1:] <= r_hi + 1e-9)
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
    tr4: np.ndarray,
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
        vt_c, p_newt = _build_pdf_slice(tpl, tr4, "mond_simple", 0.0, 0.0, mle_200["nuisance_mle"]["gamma_e_low"], 0.0, rlo, rhi, counts_r4)
        _, p_mond = _build_pdf_slice(tpl, tr4, "mond_simple", 1.0, 0.0, mle_200["nuisance_mle"]["gamma_e_low"], 0.0, rlo, rhi, counts_r4)
        _, p_mix = _build_pdf_slice(
            tpl,
            tr4,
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
        ax.plot(vt_c[m_v], p_mix[m_v], color=C_TEAL, linewidth=2.0, label=r"Best-fit mixture ($\alpha=+0.188$)")
        ax.axvline(1.5, color="#999999", linewidth=0.7, linestyle=":")
        ax.set_xlim(0.0, 2.8)
        ax.set_ylim(0.0, 1.56)
        ax.set_xlabel(r"Normalized 2D sky velocity $\tilde{v} \equiv v_{\mathrm{sky}}/v_{\mathrm{circ}}$")
        ax.set_title(title)
        ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    axes[0].set_ylabel("Probability density")
    fig.tight_layout()
    _save(fig, "fig1_vtilde_distributions")

    # --- Figure 2: Profile likelihood & 6-model alpha_grav comparison ---
    tr3_pdf, _ = load_or_build_triple_pdf(
        ROOT / "results" / "templates" / "triple_pdf_dr3.npz",
        cfg,
        np.asarray(tpl["r_edges_kau"]),
        np.asarray(tpl["vt_edges"]),
        dr4_mode=False,
    )
    prof_dr3 = fit_banik_2d_likelihood(
        dr3,
        tpl,
        tr3_pdf,
        pd.read_parquet(ROOT / "data" / "dr3" / "dr3_shifted_sky.parquet"),
        cfg,
        gravity_model="mond_simple",
    )
    prof_200 = fit_banik_2d_likelihood(dr4_200, tpl, tr4, bg_200, cfg, gravity_model="mond_simple")
    dr4_250 = pd.read_parquet(ROOT / "data" / "dr4" / "dr4_wide_binaries_250pc.parquet")
    bg_250 = pd.read_parquet(ROOT / "data" / "dr4" / "dr4_shifted_sky_250pc.parquet")
    prof_250 = fit_banik_2d_likelihood(dr4_250, tpl, tr4, bg_250, cfg, gravity_model="mond_simple")

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.5, 4.1), gridspec_kw={"width_ratios": [1.05, 1.15]})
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
    axL.text(0.86, -1.6, r"$1\sigma$", fontsize=8, color="#555555")
    axL.text(0.86, -5.8, r"$3\sigma$", fontsize=8, color="#555555")
    axL.axvline(0.0, color="black", linestyle="--", linewidth=1.0, label="Newton (0)")
    axL.axvline(1.0, color=C_VERMILION, linestyle=":", linewidth=1.3, label="Simple QUMOND (1)")
    axL.set_xlim(-0.28, 1.15)
    axL.set_ylim(-25.0, 0.9)
    axL.set_xlabel(r"Gravity interpolation parameter $\alpha_{\mathrm{grav}}$")
    axL.set_ylabel(r"$\Delta \ln \mathcal{L}$")
    axL.set_title("2D Mixture Profile Likelihood (Simple QUMOND)")
    axL.legend(loc="lower left", frameon=True, framealpha=0.92)

    y_pos = np.arange(len(MODEL_ORDER))
    m200 = dr4_rep["co_primary_200pc"]["banik_2d_models"]
    m250 = dr4_rep["co_primary_250pc"]["banik_2d_models"]
    m3 = dr3_rep["banik_2d_models"]
    for off, lbl, src, col, mk in (
        (-0.22, "DR3 200 pc", m3, C_GRAY, "s"),
        (0.0, "DR4 200 pc", m200, C_NAVY, "o"),
        (+0.22, "DR4 250 pc", m250, C_TEAL, "^"),
    ):
        vals = [src[k]["alpha_grav"] for k, _ in MODEL_ORDER]
        em = [src[k]["err_minus"] for k, _ in MODEL_ORDER]
        ep = [src[k]["err_plus"] for k, _ in MODEL_ORDER]
        axR.errorbar(vals, y_pos + off, xerr=[em, ep], fmt=mk, color=col, capsize=3.0, markersize=5.2, linewidth=1.3, label=lbl)
    axR.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    axR.axvline(1.0, color=C_VERMILION, linestyle=":", linewidth=1.3)
    axR.set_yticks(y_pos)
    axR.set_yticklabels([lbl for _, lbl in MODEL_ORDER])
    axR.set_xlim(-0.35, 1.15)
    axR.set_xlabel(r"Best-fit $\alpha_{\mathrm{grav}}$ ($1\sigma$ profile interval)")
    axR.set_title("Six-Model Co-Primary Summary")
    axR.legend(loc="lower right", frameon=True, framealpha=0.92)
    fig.tight_layout()
    _save(fig, "fig2_profile_likelihoods")

    # --- Figure 3: Chae 2D gamma_g and 3D Gamma ---
    b200 = dr4_rep["co_primary_200pc"]["chae"]["bins_2d"]
    b250 = dr4_rep["co_primary_250pc"]["chae"]["bins_2d"]
    gn_x = np.array([-10.75, -9.50, -8.25])
    # Exact Simple QUMOND asymptote eta = g_eff / g_N under Galactic EFE (1.785 * a0)
    a0 = float(cfg["galactic_efe"]["a0_m_s2"])
    g_e = float(cfg["galactic_efe"]["g_e_over_a0"]) * a0
    g_ne = solve_newtonian_external_field(NU_REGISTRY["mond_simple"], a0, g_e)
    eta_simp_inf = analytic_asymptotes(NU_REGISTRY["mond_simple"], a0, g_ne)["eta_inf_qumond"]

    fig, (ax2d, ax3d) = plt.subplots(1, 2, figsize=(10.5, 4.1))
    ax2d.errorbar(gn_x - 0.04, [x["gamma_g_raw"] for x in b200], yerr=[x["gamma_g_err"] for x in b200], fmt="s--", color=C_VERMILION, capsize=3, label="Raw naive median (200 pc)")
    ax2d.plot(gn_x, [x["gamma_g_core_truncated"] for x in b200], "^:", color=C_PURPLE, markersize=6, label=r"Core truncated ($\tilde{v} \leq 1.5$)")
    ax2d.errorbar(
        gn_x + 0.03,
        [x["gamma_g_mixture"] for x in b200],
        yerr=[[x["gamma_g_mixture_err_minus"] for x in b200], [x["gamma_g_mixture_err_plus"] for x in b200]],
        fmt="o-",
        color=C_TEAL,
        capsize=3,
        linewidth=1.8,
        label="Mixture likelihood (200 pc)",
    )
    ax2d.errorbar(
        gn_x + 0.08,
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
    ax2d.set_ylim(0.93, 1.48)
    ax2d.set_title("2D Projected Acceleration Bins")
    ax2d.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.92)

    b3_200 = dr4_rep["co_primary_200pc"]["chae"]["bins_3d_dual_rv"]
    b3_gold = dr4_rep["co_primary_200pc"]["chae"]["bins_3d_dual_rv_gold"]
    x3_map = {"low_accel": -10.75, "transition": -9.50, "high_accel_ctrl": -8.25}
    x3 = np.array([x3_map[b["bin"]] for b in b3_200])
    ax3d.errorbar(x3 - 0.04, [b["Gamma_3d_noise_matched"] for b in b3_200], yerr=[b["Gamma_3d_err"] for b in b3_200], fmt="s--", color=C_VERMILION, capsize=3, label=r"Dual-RV unclipped ($\sigma_{v,\mathrm{3D}} \leq 0.30$)")
    ax3d.errorbar(x3 + 0.04, [b["Gamma_3d_clipped_vt2"] for b in b3_200], yerr=[b["Gamma_3d_err"] for b in b3_200], fmt="o-", color=C_TEAL, capsize=3, linewidth=1.8, label=r"Dual-RV clipped ($\tilde{v}_{\mathrm{3D}} \leq 2.0$)")
    xg = np.array([x3_map[b["bin"]] for b in b3_gold])
    ax3d.errorbar(xg + 0.11, [b["Gamma_3d_clipped_vt2"] for b in b3_gold], yerr=[b["Gamma_3d_err"] for b in b3_gold], fmt="^:", color=C_NAVY, capsize=3, label=r"Gold ($\sigma_{v,\mathrm{3D}} \leq 0.20$, clipped)")
    gamma_simp_inf = 0.5 * np.log10(eta_simp_inf)
    ax3d.axhline(0.0, color="black", linestyle="--", linewidth=1.0, label="Newtonian (0.00)")
    ax3d.axhline(gamma_simp_inf, color=C_VERMILION, linestyle=":", linewidth=1.2, label=f"Simple QUMOND asymp. (+{gamma_simp_inf:.3f})")
    ax3d.set_xlabel(r"$\log_{10}(g_N / [\mathrm{m\,s^{-2}}])$")
    ax3d.set_ylabel(r"3D anomaly parameter $\Gamma \equiv \log_{10}\sqrt{g_{\mathrm{obs}}/g_N}$")
    ax3d.set_xlim(-11.2, -7.8)
    ax3d.set_ylim(-0.10, 0.40)
    ax3d.set_title("3D Dual-RV Anomaly & Tail-Clip Sensitivity")
    ax3d.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.92)
    fig.tight_layout()
    _save(fig, "fig3_gamma_vs_gn")

    # --- Figure 4: DR3-to-DR4 Longitudinal Audit ---
    strata = [s for s in dr4_rep["dr3_to_dr4_longitudinal"]["strata"] if s["stratum"] != "all"]
    slbls = [r"Core ($\tilde{v}_3 \leq 1.0$)", r"Wing ($1.0 < \tilde{v}_3 \leq 1.5$)", r"Tail ($\tilde{v}_3 > 1.5$)"]
    p_nss = np.array([s["pct_flagged_nss_internal"] for s in strata])
    p_any = np.array([s["pct_flagged_any_dr4"] for s in strata])
    p_part_add = np.minimum(np.array([s["pct_flagged_nss_partner_triple"] for s in strata]), p_any - p_nss)
    p_ruwe_rem = np.maximum(0.0, p_any - p_nss - p_part_add)

    fig, (axB, axS) = plt.subplots(1, 2, figsize=(10.5, 4.1))
    xs = np.arange(len(strata))
    axB.bar(xs, p_nss, width=0.58, color=C_VERMILION, label="DR4 NSS internal companion")
    axB.bar(xs, p_part_add, width=0.58, bottom=p_nss, color=C_ORANGE, label="DR4 partner-aware triple (additional)")
    axB.bar(xs, p_ruwe_rem, width=0.58, bottom=p_nss + p_part_add, color=C_NAVY, label="RUWE / AEN / source flags (additional)")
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
    axS.set_title(r"Matched Pair Migration ($N=7{,}834$, $\sigma_4/\sigma_3=0.333$)")
    axS.legend(loc="upper left", frameon=True, framealpha=0.92)
    fig.tight_layout()
    _save(fig, "fig4_dr3_dr4_longitudinal")

    # --- Figure 5: Pre-registered ablations vs Post-unblinding stratified diagnostics ---
    ab_list = dr4_rep["ablations_200pc"]
    fig, (axA, axD) = plt.subplots(1, 2, figsize=(11.2, 6.0), sharex=True)
    ya = np.arange(len(ab_list))
    cols_a = [C_VERMILION if a["ablation"] == "no_dr4_nss_veto" else C_NAVY for a in ab_list]
    for i, a in enumerate(ab_list):
        axA.errorbar(a["alpha_grav"], i, xerr=[[a["err_minus"]], [a["err_plus"]]], fmt="o", color=cols_a[i], capsize=3, markersize=5.2, linewidth=1.4)
    axA.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    axA.axvline(1.0, color=C_VERMILION, linestyle=":", linewidth=1.2)
    axA.set_yticks(ya)
    axA.set_yticklabels([_mpl(ABLATION_LABELS.get(a["ablation"], a["ablation"])) for a in ab_list], fontsize=8.0)
    axA.invert_yaxis()
    axA.set_xlabel(r"Simple QUMOND $\alpha_{\mathrm{grav}}$")
    axA.set_title("Pre-Registered Sensitivity Ablations (DR4)")

    yd = np.arange(len(diag_rows))
    cols_d = [
        C_TEAL
        if ("in_DR3" in r["key"] or "faint" in r["key"] or r["key"] == "plx_bias_dust_nontwins")
        else (C_ORANGE if r["key"] == "twins_q>=0.95" else C_NAVY)
        for r in diag_rows
    ]
    for i, r in enumerate(diag_rows):
        axD.errorbar(r["alpha_grav"], i, xerr=[[r["err_minus"]], [r["err_plus"]]], fmt="o", color=cols_d[i], capsize=3, markersize=5.2, linewidth=1.4)
    axD.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    axD.axvline(1.0, color=C_VERMILION, linestyle=":", linewidth=1.2)
    axD.set_yticks(yd)
    axD.set_yticklabels([_mpl(r["label"]) for r in diag_rows], fontsize=8.0)
    axD.invert_yaxis()
    axD.set_xlim(-0.22, 1.08)
    axD.set_xlabel(r"Simple QUMOND $\alpha_{\mathrm{grav}}$")
    axD.set_title("Post-Unblinding Stratified Diagnostics (200 pc)")
    fig.tight_layout()
    _save(fig, "fig5_ablations_diagnostics")


def main() -> int:
    lock = assert_dr4_unblinded(ROOT, unblind_flag=True)
    cfg = json.loads((ROOT / "config" / "protocol_v1.json").read_text(encoding="utf-8"))
    dr3_cf = json.loads((ROOT / "data" / "dr3" / "dr3_cutflow.json").read_text(encoding="utf-8"))
    dr4_cf = json.loads((ROOT / "data" / "dr4" / "dr4_cutflow.json").read_text(encoding="utf-8"))
    mocks = json.loads((ROOT / "results" / "stage1_mocks" / "mock_validation_report.json").read_text(encoding="utf-8"))
    dr3_rep = json.loads((ROOT / "results" / "stage1_dr3" / "dr3_calibration_report.json").read_text(encoding="utf-8"))
    dr4_rep = json.loads((ROOT / "results" / "stage2_dr4" / "dr4_analysis_report.json").read_text(encoding="utf-8"))

    dr3 = pd.read_parquet(ROOT / "data" / "dr3" / "dr3_wide_binaries.parquet")
    dr4_200 = pd.read_parquet(ROOT / "data" / "dr4" / "dr4_wide_binaries_200pc.parquet")
    bg_200 = pd.read_parquet(ROOT / "data" / "dr4" / "dr4_shifted_sky_200pc.parquet")
    tpl = build_template_bank(cfg, cache_path=ROOT / "results" / "templates" / "templates_v1_ge.npz")
    tr4, _ = load_or_build_triple_pdf(
        ROOT / "results" / "templates" / "triple_pdf_dr4.npz",
        cfg,
        np.asarray(tpl["r_edges_kau"], dtype=float),
        np.asarray(tpl["vt_edges"], dtype=float),
        dr4_mode=True,
    )

    diag_rows = compute_post_unblind_diagnostics(dr3, dr4_200, bg_200, tpl, tr4, cfg)
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    (GEN_DIR / "post_unblind_diagnostics.json").write_text(
        json.dumps(
            {"freeze_lock_root_sha256": lock["root_sha256"], "diagnostics_200pc": diag_rows},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    write_tables(dr3_cf, dr4_cf, mocks, dr3_rep, dr4_rep, diag_rows, cfg)
    build_figures(dr3, dr4_200, bg_200, tpl, tr4, cfg, dr3_rep, dr4_rep, diag_rows)
    print(f"Generated tables in {GEN_DIR} and figures in {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
