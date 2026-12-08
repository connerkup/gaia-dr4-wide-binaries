"""Stage 2 Unblinded Analysis (DO NOT RUN IN STAGE 1): Run frozen DR4 pipeline & DR3-DR4 audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wb_gravity.blinding import assert_dr4_unblinded
from wb_gravity.catalog import (
    find_wide_binaries,
    load_dr4_nss_vetoes,
    summarize_dr3_to_dr4_longitudinal,
)
from wb_gravity.estimators import (
    fit_banik_2d_likelihood,
    fit_boufourou_estimators,
    fit_chae_acceleration_bins,
    scan_mass_binned_onset,
)
from wb_gravity.gravity_models import build_template_bank
from wb_gravity.triples import load_or_build_triple_pdf

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]

MODEL_KEYS = (
    "mond_simple",
    "mond_simple_aqual",
    "mond_mls",
    "mond_mls_aqual",
    "mond_standard",
    "qumond_fast",
)


def _strip_fit(fit: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in fit.items() if not k.startswith("profile_") and k != "best_fit_pdf"}


def _evaluate_sample(
    pairs: pd.DataFrame,
    bg: pd.DataFrame | None,
    templates: Dict[str, Any],
    triple_pdf: np.ndarray,
    config: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run all 6 models, Boufourou, Chae 2D+3D, and K37 onset scan on one DR4 sample."""
    model_fits: Dict[str, Dict[str, Any]] = {}
    for mk in MODEL_KEYS:
        model_fits[mk] = fit_banik_2d_likelihood(pairs, templates, triple_pdf, bg, config, gravity_model=mk)
    bs = model_fits["mond_simple"]
    bouf = fit_boufourou_estimators(pairs, templates, triple_pdf, bg, config)
    chae = fit_chae_acceleration_bins(
        pairs,
        templates,
        triple_pdf,
        config,
        f_triple_assumed=bs["nuisance_mle"]["f_triple"],
        chance_bg=bg,
        gamma_e_assumed=bs["nuisance_mle"]["gamma_e_low"],
        f_chance_assumed=bs["nuisance_mle"]["f_chance_10kau"],
    )
    k37 = scan_mass_binned_onset(pairs, config)
    summary = {
        "n_pairs": int(len(pairs)),
        "n_shifted_sky_bg": int(len(bg)) if bg is not None else 0,
        "banik_2d_models": {mk: _strip_fit(model_fits[mk]) for mk in MODEL_KEYS},
        "boufourou": bouf,
        "chae": chae,
        "k37_onset": k37,
    }
    return summary, bs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--unblind-dr4",
        action="store_true",
        help="Explicitly authorize Gaia DR4 analysis after verifying FREEZE_LOCK.json",
    )
    args = parser.parse_args()
    lock_manifest = assert_dr4_unblinded(ROOT, unblind_flag=args.unblind_dr4)

    config = json.loads((ROOT / "config" / "protocol_v1.json").read_text(encoding="utf-8"))
    dr4_dir = ROOT / "data" / "dr4"
    stars = pd.read_parquet(dr4_dir / "dr4_sources_250pc.parquet")
    pairs_200 = pd.read_parquet(dr4_dir / "dr4_wide_binaries_200pc.parquet")
    pairs_250 = pd.read_parquet(dr4_dir / "dr4_wide_binaries_250pc.parquet")
    bg_200_p = dr4_dir / "dr4_shifted_sky_200pc.parquet"
    bg_250_p = dr4_dir / "dr4_shifted_sky_250pc.parquet"
    bg_200 = pd.read_parquet(bg_200_p) if bg_200_p.is_file() else None
    bg_250 = pd.read_parquet(bg_250_p) if bg_250_p.is_file() else None

    nss_primary = load_dr4_nss_vetoes(dr4_dir, include_supp=False)
    nss_supp = load_dr4_nss_vetoes(dr4_dir, include_supp=True)

    templates = build_template_bank(config, cache_path=ROOT / "results" / "templates" / "templates_v2_crn_ge.npz")
    r_edges = np.asarray(templates["r_edges_kau"], dtype=float)
    vt_edges = np.asarray(templates["vt_edges"], dtype=float)

    triple_pdf_dr4_200, trip_diag_dr4 = load_or_build_triple_pdf(
        ROOT / "results" / "templates" / "triple_pdf_dr4_200pc_v2.npz",
        config,
        r_edges,
        vt_edges,
        dr4_mode=True,
        n_triples=250_000,
        seed_offset=199,
        dist_max_pc=200.0,
    )
    triple_pdf_dr4_250, trip_diag_dr4_250 = load_or_build_triple_pdf(
        ROOT / "results" / "templates" / "triple_pdf_dr4_250pc_v2.npz",
        config,
        r_edges,
        vt_edges,
        dr4_mode=True,
        n_triples=250_000,
        seed_offset=203,
        dist_max_pc=250.0,
    )
    triple_pdf_dr3_like, _ = load_or_build_triple_pdf(
        ROOT / "results" / "templates" / "triple_pdf_dr3_v2.npz",
        config,
        r_edges,
        vt_edges,
        dr4_mode=False,
        n_triples=250_000,
        seed_offset=199,
        dist_max_pc=200.0,
    )

    res_200, bs_200 = _evaluate_sample(pairs_200, bg_200, templates, triple_pdf_dr4_200, config)
    res_250, bs_250 = _evaluate_sample(pairs_250, bg_250, templates, triple_pdf_dr4_250, config)

    # Pre-registered ablations (anchored at 200 pc unless explicitly 250 pc / 150 pc)
    p_no_nss, _ = find_wide_binaries(
        stars, config, apply_perspective=True, ml_method="pecaut_mamajek", dr4_nss_vetoes=None, apply_dr4_source_flags=False
    )
    p_ultra, _ = find_wide_binaries(
        stars,
        config,
        apply_perspective=True,
        ml_method="pecaut_mamajek",
        dr4_nss_vetoes=nss_supp,
        apply_dr4_source_flags=True,
        rv_gof_max=float(config.get("rv_renormalised_gof_max", 5.0)),
    )
    loose_cfg = {
        **config,
        "distance_max_pc": 250.0,
        "ruwe_max": float(config.get("ruwe_loose", 1.4)),
        "delta_mg_ms_max": 1.5,
        "sigma_v_over_vc_max": 0.10,
        "bp_rp_excess_filter": False,
    }
    p_loose, _ = find_wide_binaries(stars, loose_cfg, apply_perspective=True, ml_method="pecaut_mamajek", dr4_nss_vetoes=nss_primary, apply_dr4_source_flags=True)
    p_no_persp, _ = find_wide_binaries(stars, config, apply_perspective=False, ml_method="pecaut_mamajek", dr4_nss_vetoes=nss_primary, apply_dr4_source_flags=True)
    p_cubic, _ = find_wide_binaries(stars, config, apply_perspective=True, ml_method="banik_cubic", dr4_nss_vetoes=nss_primary, apply_dr4_source_flags=True)

    ab_specs = [
        ("baseline_200pc_strict", pairs_200, bg_200, templates, triple_pdf_dr4_200),
        ("extended_250pc_strict", pairs_250, bg_250, templates, triple_pdf_dr4_250),
        ("no_dr4_nss_veto", p_no_nss, bg_200, templates, triple_pdf_dr3_like),
        ("ultra_clean_supp_rv", p_ultra, bg_200, templates, triple_pdf_dr4_200),
        ("d_lt_150pc", pairs_200.loc[pairs_200["dist_pc"] < 150.0].reset_index(drop=True), bg_200, templates, triple_pdf_dr4_200),
        ("loose_250pc_ruwe1p4", p_loose, bg_250, templates, triple_pdf_dr4_250),
    ]
    for fac in config["galactic_efe"]["sensitivity_factors"]:
        t_efe = build_template_bank(
            config,
            cache_path=ROOT / "results" / "templates" / f"templates_v2_crn_efe_{fac:.1f}.npz",
            efe_factor=float(fac),
            models_to_build=("mond_simple",),
        )
        ab_specs.append((f"efe_x{fac:.1f}", pairs_200, bg_200, t_efe, triple_pdf_dr4_200))

    t_ic_a = build_template_bank(
        config,
        cache_path=ROOT / "results" / "templates" / "templates_v2_crn_ic_sep_a.npz",
        ic_mode="IC_SEPARATION_A",
        models_to_build=("mond_simple",),
    )
    ab_specs.extend(
        [
            ("ic_separation_a", pairs_200, bg_200, t_ic_a, triple_pdf_dr4_200),
            ("no_perspective_corr", p_no_persp, bg_200, templates, triple_pdf_dr4_200),
            ("banik_cubic_ml", p_cubic, bg_200, templates, triple_pdf_dr4_200),
        ]
    )

    ablations = []
    for label, p_sub, bg_sub, t_sub, tr_sub in ab_specs:
        fit_ab = fit_banik_2d_likelihood(p_sub, t_sub, tr_sub, bg_sub, config, gravity_model="mond_simple")
        bf_ab = fit_boufourou_estimators(p_sub, t_sub, tr_sub, bg_sub, config, n_bootstrap=80)
        ablations.append(
            {
                "ablation": label,
                "n_pairs": int(len(p_sub)),
                "alpha_grav": fit_ab["alpha_grav"],
                "err_plus": fit_ab["err_plus"],
                "err_minus": fit_ab["err_minus"],
                "z_newton": fit_ab["z_newton"],
                "z_mond_simple": fit_ab["z_alt_model"],
                "f_triple": fit_ab["nuisance_mle"]["f_triple"],
                "gamma_naive": bf_ab["gamma_naive_median"],
                "gamma_mixture": bf_ab["gamma_mixture"],
            }
        )

    fit_mono = fit_banik_2d_likelihood(
        pairs_200, templates, triple_pdf_dr4_200, bg_200, config, gravity_model="mond_simple", allow_monotonic_ge_slope=True
    )
    ablations.append(
        {
            "ablation": "monotonic_gamma_e_slope",
            "n_pairs": int(len(pairs_200)),
            "alpha_grav": fit_mono["alpha_grav"],
            "err_plus": fit_mono["err_plus"],
            "err_minus": fit_mono["err_minus"],
            "z_newton": fit_mono["z_newton"],
            "z_mond_simple": fit_mono["z_alt_model"],
            "f_triple": fit_mono["nuisance_mle"]["f_triple"],
            "gamma_e_low": fit_mono["nuisance_mle"]["gamma_e_low"],
            "gamma_e_high": fit_mono["nuisance_mle"]["gamma_e_high"],
            "gamma_naive": res_200["boufourou"]["gamma_naive_median"],
            "gamma_mixture": res_200["boufourou"]["gamma_mixture"],
        }
    )

    fit_free_ge = fit_banik_2d_likelihood(
        pairs_200, templates, triple_pdf_dr4_200, bg_200, config, gravity_model="mond_simple", allow_free_ge_slope=True
    )
    free_ge_summary = {
        "n_pairs": int(len(pairs_200)),
        "alpha_grav": fit_free_ge["alpha_grav"],
        "err_plus": fit_free_ge["err_plus"],
        "err_minus": fit_free_ge["err_minus"],
        "z_newton": fit_free_ge["z_newton"],
        "z_mond_simple": fit_free_ge["z_alt_model"],
        "f_triple": fit_free_ge["nuisance_mle"]["f_triple"],
        "gamma_e_low": fit_free_ge["nuisance_mle"]["gamma_e_low"],
        "gamma_e_high": fit_free_ge["nuisance_mle"]["gamma_e_high"],
        "ll_max": fit_free_ge["ll_max"],
        "ll_newton": fit_free_ge["ll_newton"],
    }

    # DR3-to-DR4 star-by-star matched longitudinal audit
    dr3_pairs_path = ROOT / "data" / "dr3" / "dr3_wide_binaries.parquet"
    longitudinal_summary: Dict[str, Any] = {}
    matched_df = pd.DataFrame()
    if dr3_pairs_path.is_file():
        dr3_pairs = pd.read_parquet(dr3_pairs_path)
        longitudinal_summary, matched_df = summarize_dr3_to_dr4_longitudinal(
            dr3_pairs, stars, nss_primary, config
        )
        matched_df.to_parquet(dr4_dir / "dr3_dr4_longitudinal.parquet", index=False)

    report = {
        "freeze_lock_root_sha256": lock_manifest["root_sha256"],
        "triple_model_dr4_diagnostics": trip_diag_dr4,
        "triple_model_dr4_250pc_diagnostics": trip_diag_dr4_250,
        "co_primary_200pc": res_200,
        "co_primary_250pc": res_250,
        "ablations_200pc": ablations,
        "free_gamma_e_slope_200pc": free_ge_summary,
        "dr3_to_dr4_longitudinal": longitudinal_summary,
    }

    out_dir = ROOT / "results" / "stage2_dr4"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dr4_analysis_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# Stage 2 Gaia DR4 Unblinded Wide-Binary Gravity Report",
        "",
        f"- Verified `FREEZE_LOCK.json` root SHA-256: `{lock_manifest['root_sha256']}`",
        f"- Co-primary Banik-matched (`d < 200 pc`): **{res_200['n_pairs']:,}** pairs (3D dual-RV: **{res_200['chae']['n_dual_rv_3d']:,}**, gold: **{res_200['chae']['n_dual_rv_3d_gold']:,}**)",
        f"- Co-primary Extended (`d < 250 pc`): **{res_250['n_pairs']:,}** pairs (3D dual-RV: **{res_250['chae']['n_dual_rv_3d']:,}**, gold: **{res_250['chae']['n_dual_rv_3d_gold']:,}**)",
        "",
        "## Co-Primary 2D Likelihood Across Models",
        "",
        "| Sample | Model | `alpha_grav` | `z_Newton` | `z_model` | `f_triple` | `dev/cell` |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for s_lbl, res_s in (("200pc", res_200), ("250pc", res_250)):
        for mk in MODEL_KEYS:
            fm = res_s["banik_2d_models"][mk]
            lines.append(
                f"| {s_lbl} | {mk} | {fm['alpha_grav']:+.4f} (+{fm['err_plus']:.4f}/-{fm['err_minus']:.4f}) | "
                f"{fm['z_newton']:+.2f} | {fm['z_alt_model']:+.2f} | {fm['nuisance_mle']['f_triple']:.3f} | "
                f"{fm['deviance_per_cell']:.3f} |"
            )

    if longitudinal_summary.get("strata"):
        lines += [
            "",
            "## DR3-to-DR4 Star-by-Star Longitudinal Audit",
            "",
            "| DR3 `v_tilde` stratum | `N` | Flagged Any DR4 (%) | Flagged NSS Internal (%) | Surviving median `d(v_tilde)` | Median `sigma_4 / sigma_3` |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for st in longitudinal_summary["strata"]:
            if st.get("n", 0) == 0:
                continue
            lines.append(
                f"| `{st['stratum']}` | {st['n']:,} | {st['pct_flagged_any_dr4']:.2f}% | "
                f"{st['pct_flagged_nss_internal']:.2f}% | {st['median_delta_vt_surviving']:+.4f} | "
                f"{st['median_sigma_vt_ratio_dr4_over_dr3']:.3f} |"
            )

    (out_dir / "dr4_analysis_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 1. Profile likelihood comparing 200pc and 250pc
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.plot(bs_200["profile_grid"], np.array(bs_200["profile_logl"]) - bs_200["ll_max"], lw=2.2, color="#1f4e79", label=f"DR4 200 pc (N={len(pairs_200):,})")
    ax.plot(bs_250["profile_grid"], np.array(bs_250["profile_logl"]) - bs_250["ll_max"], lw=1.8, ls="-.", color="#1b9e77", label=f"DR4 250 pc (N={len(pairs_250):,})")
    ax.axhline(-0.5, color="gray", ls="--", lw=1)
    ax.axhline(-4.5, color="gray", ls=":", lw=1)
    ax.axvline(0.0, color="#222222", ls="--", lw=1, label="Newton (0)")
    ax.axvline(1.0, color="#d95f02", ls="--", lw=1, label="Simple MOND (1)")
    ax.set_xlabel(r"$\alpha_{\mathrm{grav}}$")
    ax.set_ylabel(r"$\Delta \ln \mathcal{L}$")
    ax.set_ylim(-30, 1)
    ax.set_title("Gaia DR4 Co-Primary 2D Profile Likelihood")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "dr4_alpha_profile.png", dpi=160)
    plt.close(fig)

    # 2. v_tilde bins on 200 pc primary
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    vt_c = 0.5 * (vt_edges[:-1] + vt_edges[1:])
    dvt = float(vt_edges[1] - vt_edges[0])
    best_pdf_200 = np.asarray(bs_200["best_fit_pdf"], dtype=float)
    ge_idx = int(np.argmin(np.abs(np.asarray(templates["gamma_e_grid"]) - bs_200["nuisance_mle"]["gamma_e_low"])))
    c_200, _, _ = np.histogram2d(pairs_200["r_sky_kau"], pairs_200["v_tilde"], bins=[r_edges, vt_edges])
    c_r = c_200.sum(axis=1)
    for ax, (lo, hi, title) in zip(axes, [(0.5, 2.0, "Control (0.5–2 kAU)"), (10.0, 30.0, "Deep EFE (10–30 kAU)")]):
        sub = pairs_200.loc[(pairs_200["r_sky_kau"] >= lo) & (pairs_200["r_sky_kau"] < hi), "v_tilde"].to_numpy()
        ax.hist(sub, bins=vt_edges, density=True, alpha=0.40, color="#4e79a7", label=f"DR4 200 pc (N={len(sub):,})")
        b_mask = np.where((r_edges[:-1] >= lo - 1e-6) & (r_edges[1:] <= hi + 1e-6))[0]
        wb = c_r[b_mask] / max(float(c_r[b_mask].sum()), 1.0)
        ax.plot(vt_c, (wb @ templates["newton"][ge_idx, b_mask]) / dvt, lw=1.8, color="#111111", ls="--", label="Pure Newton WB")
        ax.plot(vt_c, (wb @ templates["mond_simple"][ge_idx, b_mask]) / dvt, lw=1.8, color="#d95f02", ls=":", label="Pure Simple MOND WB")
        ax.plot(vt_c, (wb @ best_pdf_200[b_mask]) / dvt, lw=2.2, color="#1b9e77", label="Best-Fit Mixture")
        ax.set_xlim(0, 3.2)
        ax.set_xlabel(r"$\tilde{v}$")
        ax.set_title(title)
        ax.legend(fontsize=7.5)
    axes[0].set_ylabel("Density")
    fig.tight_layout()
    fig.savefig(out_dir / "dr4_v_tilde_bins.png", dpi=160)
    plt.close(fig)

    # 3. Ablation forest plot
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    y_pos = np.arange(len(ablations))
    ax.errorbar(
        [a["alpha_grav"] for a in ablations],
        y_pos,
        xerr=[[a["err_minus"] for a in ablations], [a["err_plus"] for a in ablations]],
        fmt="o",
        color="#1f4e79",
        capsize=3,
    )
    ax.axvline(0.0, color="#222222", ls="--", lw=1)
    ax.axvline(1.0, color="#d95f02", ls=":", lw=1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([a["ablation"] for a in ablations], fontsize=8)
    ax.set_xlabel(r"$\alpha_{\mathrm{grav}}$")
    ax.set_title("Gaia DR4 Sensitivity Ablations")
    fig.tight_layout()
    fig.savefig(out_dir / "dr4_ablation_forest.png", dpi=160)
    plt.close(fig)

    # 4. Chae gamma_g vs log10(g_N)
    fig, ax = plt.subplots(figsize=(7, 4.3))
    valid_bins = [b for b in res_200["chae"]["bins_2d"] if np.isfinite(b.get("gamma_g_raw", np.nan))]
    if valid_bins:
        x_gn = np.array([0.5 * (b["log_gn_range"][0] + b["log_gn_range"][1]) for b in valid_bins])
        ax.errorbar(x_gn - 0.03, [b["gamma_g_raw"] for b in valid_bins], yerr=[b["gamma_g_err"] for b in valid_bins], fmt="s--", color="#d95f02", capsize=4, label="Raw Median (Chae-style)")
        ax.plot(x_gn, [b["gamma_g_core_truncated"] for b in valid_bins], "^:", color="#7570b3", label="Core Truncated (v_tilde <= 1.5)")
        ax.errorbar(
            x_gn + 0.03,
            [b["gamma_g_mixture"] for b in valid_bins],
            yerr=[[b["gamma_g_mixture_err_minus"] for b in valid_bins], [b["gamma_g_mixture_err_plus"] for b in valid_bins]],
            fmt="o-",
            color="#1b9e77",
            capsize=4,
            lw=2,
            label="Forward Mixture Likelihood",
        )
    ax.axhline(1.0, color="#222222", ls="--", lw=1, label="Newton (1.0)")
    ax.axhline(1.423, color="#d95f02", ls=":", lw=1, label="Simple MOND asymptote")
    ax.set_xlabel(r"$\log_{10}(g_N\ /\ [\mathrm{m\,s^{-2}}])$")
    ax.set_ylabel(r"$\gamma_g = G_{\mathrm{eff}} / G$")
    ax.set_title("Gaia DR4 Effective Gravity vs Newtonian Acceleration (200 pc)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "dr4_gamma_vs_gn.png", dpi=160)
    plt.close(fig)

    # 5. DR3-to-DR4 matched longitudinal figure
    if len(matched_df) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
        strata_plot = [s for s in longitudinal_summary["strata"] if s["stratum"] != "all" and s.get("n", 0) > 0]
        if strata_plot:
            xs = np.arange(len(strata_plot))
            axes[0].bar(xs, [s["pct_flagged_any_dr4"] for s in strata_plot], color="#4e79a7", label="Any DR4 Veto")
            axes[0].bar(xs, [s["pct_flagged_nss_internal"] for s in strata_plot], color="#c00000", alpha=0.85, label="DR4 NSS Internal")
            axes[0].set_xticks(xs)
            axes[0].set_xticklabels([s["stratum"] for s in strata_plot], fontsize=8)
            axes[0].set_ylabel("Newly Flagged in DR4 (%)")
            axes[0].set_title("DR4 Triple/Noise Flag Rate by DR3 Velocity Stratum")
            axes[0].legend(fontsize=8)

        clean_m = ~matched_df["flagged_any"]
        axes[1].scatter(matched_df.loc[clean_m, "v_tilde_dr3"], matched_df.loc[clean_m, "v_tilde_dr4"], s=4, alpha=0.35, color="#1f4e79", label="Surviving Clean")
        axes[1].scatter(matched_df.loc[~clean_m, "v_tilde_dr3"], matched_df.loc[~clean_m, "v_tilde_dr4"], s=10, alpha=0.65, color="#c00000", label="Newly Flagged in DR4")
        axes[1].plot([0, 4], [0, 4], "k--", lw=1)
        axes[1].set_xlim(0, 3.5)
        axes[1].set_ylim(0, 3.5)
        axes[1].set_xlabel(r"DR3 $\tilde{v}$ (34 months)")
        axes[1].set_ylabel(r"DR4 $\tilde{v}$ (66 months)")
        axes[1].set_title("Matched Star-by-Star Kinematics: DR3 vs DR4")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "dr4_dr3_longitudinal.png", dpi=160)
        plt.close(fig)

    print(json.dumps({"200pc_n": res_200["n_pairs"], "250pc_n": res_250["n_pairs"], "200pc_mond_simple": _strip_fit(bs_200)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
