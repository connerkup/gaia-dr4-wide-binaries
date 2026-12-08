"""Stage 1 Step 3: Run full DR3 calibration, 6-model suite, ablations, and diagnostics."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wb_gravity.catalog import find_wide_binaries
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


def main() -> int:
    config = json.loads((ROOT / "config" / "protocol_v1.json").read_text(encoding="utf-8"))
    dr3_dir = ROOT / "data" / "dr3"
    pairs = pd.read_parquet(dr3_dir / "dr3_wide_binaries.parquet")
    bg_path = dr3_dir / "dr3_shifted_sky.parquet"
    bg = pd.read_parquet(bg_path) if bg_path.is_file() else None
    stars = pd.read_parquet(dr3_dir / "dr3_sources_250pc.parquet")

    templates = build_template_bank(config, cache_path=ROOT / "results" / "templates" / "templates_v2_crn_ge.npz")
    r_edges = np.asarray(templates["r_edges_kau"], dtype=float)
    vt_edges = np.asarray(templates["vt_edges"], dtype=float)

    triple_pdf, trip_diag = load_or_build_triple_pdf(
        ROOT / "results" / "templates" / "triple_pdf_dr3_v2.npz",
        config,
        r_edges,
        vt_edges,
        dr4_mode=False,
        n_triples=250_000,
        seed_offset=199,
        dist_max_pc=200.0,
    )

    model_fits: Dict[str, Dict[str, Any]] = {}
    for mk in MODEL_KEYS:
        model_fits[mk] = fit_banik_2d_likelihood(pairs, templates, triple_pdf, bg, config, gravity_model=mk)
    banik_simple = model_fits["mond_simple"]

    bouf = fit_boufourou_estimators(pairs, templates, triple_pdf, bg, config)
    chae = fit_chae_acceleration_bins(
        pairs,
        templates,
        triple_pdf,
        config,
        f_triple_assumed=banik_simple["nuisance_mle"]["f_triple"],
        chance_bg=bg,
        gamma_e_assumed=banik_simple["nuisance_mle"]["gamma_e_low"],
        f_chance_assumed=banik_simple["nuisance_mle"]["f_chance_10kau"],
    )
    k37 = scan_mass_binned_onset(pairs, config)

    # Sensitivity ablations
    ablations = []
    loose_cfg = {
        **config,
        "distance_max_pc": 250.0,
        "ruwe_max": float(config.get("ruwe_loose", 1.4)),
        "delta_mg_ms_max": 1.5,
        "sigma_v_over_vc_max": 0.10,
        "bp_rp_excess_filter": False,
    }
    p_loose, _ = find_wide_binaries(stars, loose_cfg, apply_perspective=True, ml_method="pecaut_mamajek", apply_dr4_source_flags=False)
    ab_specs = [
        ("baseline_200pc_strict", pairs, templates),
        ("loose_250pc_ruwe1p4", p_loose, templates),
        ("d_lt_150pc", pairs.loc[pairs["dist_pc"] < 150.0].reset_index(drop=True), templates),
    ]
    for fac in config["galactic_efe"]["sensitivity_factors"]:
        t_efe = build_template_bank(
            config,
            cache_path=ROOT / "results" / "templates" / f"templates_v2_crn_efe_{fac:.1f}.npz",
            efe_factor=float(fac),
            models_to_build=("mond_simple",),
        )
        ab_specs.append((f"efe_x{fac:.1f}", pairs, t_efe))

    t_ic_a = build_template_bank(
        config,
        cache_path=ROOT / "results" / "templates" / "templates_v2_crn_ic_sep_a.npz",
        ic_mode="IC_SEPARATION_A",
        models_to_build=("mond_simple",),
    )
    ab_specs.append(("ic_separation_a", pairs, t_ic_a))

    p_no_persp, _ = find_wide_binaries(stars, config, apply_perspective=False, ml_method="pecaut_mamajek", apply_dr4_source_flags=False)
    ab_specs.append(("no_perspective_corr", p_no_persp, templates))
    p_cubic, _ = find_wide_binaries(stars, config, apply_perspective=True, ml_method="banik_cubic", apply_dr4_source_flags=False)
    ab_specs.append(("banik_cubic_ml", p_cubic, templates))

    for label, p_sub, t_sub in ab_specs:
        fit_ab = fit_banik_2d_likelihood(p_sub, t_sub, triple_pdf, bg, config, gravity_model="mond_simple")
        bf_ab = fit_boufourou_estimators(p_sub, t_sub, triple_pdf, bg, config, n_bootstrap=80)
        ablations.append(
            {
                "ablation": label,
                "n_pairs": int(len(p_sub)),
                "alpha_grav": fit_ab["alpha_grav"],
                "err_plus": fit_ab["err_plus"],
                "err_minus": fit_ab["err_minus"],
                "z_newton": fit_ab["z_newton"],
                "z_mond_simple": fit_ab["z_alt_model"],
                "gamma_naive": bf_ab["gamma_naive_median"],
                "gamma_mixture": bf_ab["gamma_mixture"],
            }
        )

    fit_mono = fit_banik_2d_likelihood(
        pairs, templates, triple_pdf, bg, config, gravity_model="mond_simple", allow_monotonic_ge_slope=True
    )
    ablations.append(
        {
            "ablation": "monotonic_gamma_e_slope",
            "n_pairs": int(len(pairs)),
            "alpha_grav": fit_mono["alpha_grav"],
            "err_plus": fit_mono["err_plus"],
            "err_minus": fit_mono["err_minus"],
            "z_newton": fit_mono["z_newton"],
            "z_mond_simple": fit_mono["z_alt_model"],
            "gamma_naive": bouf["gamma_naive_median"],
            "gamma_mixture": bouf["gamma_mixture"],
        }
    )

    report = {
        "n_pairs": int(len(pairs)),
        "n_shifted_sky_bg": int(len(bg)) if bg is not None else 0,
        "triple_model_diagnostics": trip_diag,
        "banik_2d_models": {mk: _strip_fit(model_fits[mk]) for mk in MODEL_KEYS},
        "banik_2d_mond_simple": _strip_fit(banik_simple),
        "banik_2d_qumond_fast": _strip_fit(model_fits["qumond_fast"]),
        "banik_2d_mond_mls": _strip_fit(model_fits["mond_mls"]),
        "boufourou": bouf,
        "chae": chae,
        "k37_onset": k37,
        "ablations": ablations,
    }

    out_dir = ROOT / "results" / "stage1_dr3"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dr3_calibration_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# Stage 1 Gaia DR3 Calibration Report",
        "",
        f"- Clean isolated pairs (`0.5–30 kAU`, `d < {config['distance_max_pc']} pc`): **{len(pairs):,}**",
        f"- Dual-RV 3D subsample (`sigma_drv <= {config['dual_rv_sigma_max_kms']} km/s`): **{chae['n_dual_rv_3d']:,}** (gold `<= {config['dual_rv_sigma_gold_kms']} km/s`: **{chae['n_dual_rv_3d_gold']:,}**)",
        f"- Shifted-sky chance pairs (`2` shifts combined): **{len(bg) if bg is not None else 0:,}**",
        f"- 2D Poisson deviance (`mond_simple` best fit): **{banik_simple['poisson_deviance']:.1f}** over **{banik_simple['n_nonzero_cells']}** non-zero cells (`dev/cell = {banik_simple['deviance_per_cell']:.3f}`)",
        "",
        "## Primary 2D Likelihood Across Models",
        "",
        "| Model | `alpha_grav` | `z_Newton` | `z_model` | `f_triple` | `gamma_e` |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mk in MODEL_KEYS:
        fm = model_fits[mk]
        nm = fm["nuisance_mle"]
        lines.append(
            f"| {mk} | {fm['alpha_grav']:+.4f} (+{fm['err_plus']:.4f}/-{fm['err_minus']:.4f}) | "
            f"{fm['z_newton']:+.2f} | {fm['z_alt_model']:+.2f} | {nm['f_triple']:.3f} | {nm['gamma_e_low']:.3f} |"
        )
    lines += [
        "",
        "## Boufourou, Chae & K37 Estimators",
        "",
        f"- **Boufourou naive median `gamma`:** `{bouf['gamma_naive_median']:.4f} +/- {bouf['gamma_naive_err']:.4f}`",
        f"- **Boufourou tail-truncated `gamma` (`v_tilde <= 1.5`):** `{bouf['gamma_tail_truncated']:.4f} +/- {bouf['gamma_trunc_err']:.4f}`",
        f"- **Boufourou mixture likelihood `gamma`:** `{bouf['gamma_mixture']:.4f} (+{bouf['gamma_mixture_err_plus']:.4f}/-{bouf['gamma_mixture_err_minus']:.4f})`, `f_triple = {bouf['f_triple_fit']:.3f}`",
        f"- **K37 mass-binned onset scan:** `{k37['status']}`",
        "",
        "## Chae 2D Acceleration Bins",
        "",
        "| `log10(g_N)` bin | `N` | `gamma_raw` | `gamma_core` | `gamma_mixture` | `f_triple_bin` |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cb in chae["bins_2d"]:
        if not np.isfinite(cb.get("gamma_g_raw", np.nan)):
            continue
        lines.append(
            f"| `{cb['bin']}` | {cb['n']:,} | {cb['gamma_g_raw']:.3f} +/- {cb['gamma_g_err']:.3f} | "
            f"{cb['gamma_g_core_truncated']:.3f} | "
            f"{cb['gamma_g_mixture']:.3f} (+{cb['gamma_g_mixture_err_plus']:.3f}/-{cb['gamma_g_mixture_err_minus']:.3f}) | "
            f"{cb['f_triple_bin_fit']:.3f} |"
        )
    if chae["bins_3d_dual_rv"]:
        lines += [
            "",
            "## Chae 3D Dual-RV `Gamma` (Noise-Matched Newtonian MC)",
            "",
            "| `log10(g_N)` bin | `N_3d` | `Gamma_3d` (all) | `N_clip` | `Gamma_3d` (`v<=2.0`) |",
            "|---|---:|---:|---:|---:|",
        ]
        for r3 in chae["bins_3d_dual_rv"]:
            gc_str = f"{r3['Gamma_3d_clipped_vt2']:+.4f}" if np.isfinite(r3["Gamma_3d_clipped_vt2"]) else "n/a"
            lines.append(
                f"| `{r3['bin']}` | {r3['n_3d']} | {r3['Gamma_3d_noise_matched']:+.4f} +/- {r3['Gamma_3d_err']:.4f} | "
                f"{r3['n_3d_clipped_vt2']} | {gc_str} |"
            )

    lines += [
        "",
        "## Sensitivity Ablations",
        "",
        "| Ablation | `N` | `alpha_grav` | `z_Newton` | `z_MOND` | `gamma_naive` | `gamma_mix` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for ab in ablations:
        lines.append(
            f"| {ab['ablation']} | {ab['n_pairs']:,} | "
            f"{ab['alpha_grav']:+.3f} (+{ab['err_plus']:.3f}/-{ab['err_minus']:.3f}) | "
            f"{ab['z_newton']:+.2f} | {ab['z_mond_simple']:+.2f} | "
            f"{ab['gamma_naive']:.3f} | {ab['gamma_mixture']:.3f} |"
        )
    (out_dir / "dr3_calibration_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 1. Profile likelihood for alpha_grav
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(banik_simple["profile_grid"], np.array(banik_simple["profile_logl"]) - banik_simple["ll_max"], lw=2, color="#1f4e79")
    ax.axhline(-0.5, color="gray", ls="--", lw=1, label=r"$1\sigma$ ($\Delta\ln\mathcal{L}=-0.5$)")
    ax.axhline(-4.5, color="gray", ls=":", lw=1, label=r"$3\sigma$ ($\Delta\ln\mathcal{L}=-4.5$)")
    ax.axvline(0.0, color="#222222", ls="--", lw=1, label="Newton (0)")
    ax.axvline(1.0, color="#d95f02", ls="--", lw=1, label="Simple MOND (1)")
    ax.set_xlabel(r"$\alpha_{\mathrm{grav}}$")
    ax.set_ylabel(r"$\Delta \ln \mathcal{L}$")
    ax.set_ylim(-30, 1)
    ax.set_title("Gaia DR3 2D Forward-Model Profile Likelihood")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "dr3_alpha_profile.png", dpi=160)
    plt.close(fig)

    # 2. v_tilde distributions in control vs deep-EFE with full fitted mixture overlay
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    vt_c = 0.5 * (vt_edges[:-1] + vt_edges[1:])
    dvt = float(vt_edges[1] - vt_edges[0])
    best_pdf = np.asarray(banik_simple["best_fit_pdf"], dtype=float)
    ge_idx = int(np.argmin(np.abs(np.asarray(templates["gamma_e_grid"]) - banik_simple["nuisance_mle"]["gamma_e_low"])))
    r_all = pairs["r_sky_kau"].to_numpy(dtype=float)
    counts_all, _, _ = np.histogram2d(r_all, pairs["v_tilde"].to_numpy(dtype=float), bins=[r_edges, vt_edges])
    counts_per_r = counts_all.sum(axis=1)

    for ax, (lo, hi, title) in zip(axes, [(0.5, 2.0, "Control (0.5–2 kAU)"), (10.0, 30.0, "Deep EFE (10–30 kAU)")]):
        sub = pairs.loc[(pairs["r_sky_kau"] >= lo) & (pairs["r_sky_kau"] < hi), "v_tilde"].to_numpy()
        ax.hist(sub, bins=vt_edges, density=True, alpha=0.40, color="#4e79a7", label=f"DR3 Data (N={len(sub):,})")
        b_mask = np.where((r_edges[:-1] >= lo - 1e-6) & (r_edges[1:] <= hi + 1e-6))[0]
        wb = counts_per_r[b_mask]
        wb = wb / max(float(wb.sum()), 1.0)
        p_n = (wb @ templates["newton"][ge_idx, b_mask]) / dvt
        p_m = (wb @ templates["mond_simple"][ge_idx, b_mask]) / dvt
        p_fit = (wb @ best_pdf[b_mask]) / dvt
        ax.plot(vt_c, p_n, lw=1.8, color="#111111", ls="--", label="Pure Newton WB")
        ax.plot(vt_c, p_m, lw=1.8, color="#d95f02", ls=":", label="Pure Simple MOND WB")
        ax.plot(vt_c, p_fit, lw=2.2, color="#1b9e77", label="Best-Fit Mixture (WB+Triples+Bg)")
        ax.set_xlim(0, 3.2)
        ax.set_xlabel(r"$\tilde{v}$")
        ax.set_title(title)
        ax.legend(fontsize=7.5)
    axes[0].set_ylabel("Density")
    fig.tight_layout()
    fig.savefig(out_dir / "dr3_v_tilde_bins.png", dpi=160)
    plt.close(fig)

    # 3. Ablation forest plot
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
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
    ax.set_title("Gaia DR3 Sensitivity Ablations")
    fig.tight_layout()
    fig.savefig(out_dir / "dr3_ablation_forest.png", dpi=160)
    plt.close(fig)

    # 4. Binned gamma_g vs log10(g_N)
    fig, ax = plt.subplots(figsize=(7, 4.3))
    valid_bins = [b for b in chae["bins_2d"] if np.isfinite(b.get("gamma_g_raw", np.nan))]
    if valid_bins:
        x_gn = np.array([0.5 * (b["log_gn_range"][0] + b["log_gn_range"][1]) for b in valid_bins])
        y_raw = [b["gamma_g_raw"] for b in valid_bins]
        y_err = [b.get("gamma_g_err", 0.0) for b in valid_bins]
        y_core = [b["gamma_g_core_truncated"] for b in valid_bins]
        y_mix = [b["gamma_g_mixture"] for b in valid_bins]
        ym_em = [b["gamma_g_mixture_err_minus"] for b in valid_bins]
        ym_ep = [b["gamma_g_mixture_err_plus"] for b in valid_bins]
        ax.errorbar(x_gn - 0.03, y_raw, yerr=y_err, fmt="s--", color="#d95f02", capsize=4, label="Raw Median (Chae-style)")
        ax.plot(x_gn, y_core, "^:", color="#7570b3", label="Core Truncated (v_tilde <= 1.5)")
        ax.errorbar(x_gn + 0.03, y_mix, yerr=[ym_em, ym_ep], fmt="o-", color="#1b9e77", capsize=4, lw=2, label="Forward Mixture Likelihood")
    ax.axhline(1.0, color="#222222", ls="--", lw=1, label="Newton (1.0)")
    ax.axhline(1.423, color="#d95f02", ls=":", lw=1, label="Simple MOND asymptote (~1.42)")
    ax.set_xlabel(r"$\log_{10}(g_N\ /\ [\mathrm{m\,s^{-2}}])$")
    ax.set_ylabel(r"$\gamma_g = G_{\mathrm{eff}} / G$")
    ax.set_title("Gaia DR3 Effective Gravity vs Newtonian Acceleration")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "dr3_gamma_vs_gn.png", dpi=160)
    plt.close(fig)

    print(
        json.dumps(
            {
                "n_pairs": len(pairs),
                "models": {mk: report["banik_2d_models"][mk]["alpha_grav"] for mk in MODEL_KEYS},
                "banik_simple": report["banik_2d_mond_simple"],
                "boufourou": bouf,
                "n_dual_rv_3d": chae["n_dual_rv_3d"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
