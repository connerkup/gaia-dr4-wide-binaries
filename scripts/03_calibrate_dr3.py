"""Stage 1 Step 3: Run full DR3 calibration, ablations, and diagnostics."""
from __future__ import annotations

import json
from pathlib import Path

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
from wb_gravity.triples import simulate_triple_population

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    config = json.loads((ROOT / "config" / "protocol_v1.json").read_text(encoding="utf-8"))
    dr3_dir = ROOT / "data" / "dr3"
    pairs = pd.read_parquet(dr3_dir / "dr3_wide_binaries.parquet")
    bg_path = dr3_dir / "dr3_shifted_sky.parquet"
    bg = pd.read_parquet(bg_path) if bg_path.is_file() else None
    stars = pd.read_parquet(dr3_dir / "dr3_sources_250pc.parquet")

    templates = build_template_bank(config, cache_path=ROOT / "results" / "templates" / "templates_v1_ge.npz")
    r_edges = np.asarray(templates["r_edges_kau"], dtype=float)
    vt_edges = np.asarray(templates["vt_edges"], dtype=float)

    rng = np.random.default_rng(int(config["seed"]) + 199)
    triple_pdf, trip_diag = simulate_triple_population(
        60000,
        r_edges,
        vt_edges,
        rng,
        t_obs_months=float(config["t_obs_months_dr3"]),
        ruwe_max=float(config["ruwe_max"]),
        a_slope=float(config.get("semi_major_axis_slope", -1.6)),
    )

    # Primary DR3 calibration fits
    banik_simple = fit_banik_2d_likelihood(pairs, templates, triple_pdf, bg, config, gravity_model="mond_simple")
    banik_fast = fit_banik_2d_likelihood(pairs, templates, triple_pdf, bg, config, gravity_model="qumond_fast")
    banik_mls = fit_banik_2d_likelihood(pairs, templates, triple_pdf, bg, config, gravity_model="mond_mls")
    bouf = fit_boufourou_estimators(pairs, templates, triple_pdf, bg, config)
    chae = fit_chae_acceleration_bins(
        pairs, templates, triple_pdf, config, f_triple_assumed=banik_simple["nuisance_mle"]["f_triple"]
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
    p_loose, _ = find_wide_binaries(stars, loose_cfg, apply_perspective=True, ml_method="pecaut_mamajek")
    ab_specs = [
        ("baseline_200pc_strict", pairs, templates),
        ("loose_250pc_ruwe1p4", p_loose, templates),
        ("d_lt_150pc", pairs.loc[pairs["dist_pc"] < 150.0].reset_index(drop=True), templates),
    ]
    # EFE +/- 10%
    for fac in config["galactic_efe"]["sensitivity_factors"]:
        t_efe = build_template_bank(
            config,
            cache_path=ROOT / "results" / "templates" / f"templates_v1_efe_{fac:.1f}.npz",
            efe_factor=float(fac),
        )
        ab_specs.append((f"efe_x{fac:.1f}", pairs, t_efe))

    # IC_SEPARATION_A ablation
    t_ic_a = build_template_bank(
        config,
        cache_path=ROOT / "results" / "templates" / "templates_v1_ic_sep_a.npz",
        ic_mode="IC_SEPARATION_A",
    )
    ab_specs.append(("ic_separation_a", pairs, t_ic_a))

    # Perspective off & Banik cubic M-L
    p_no_persp, _ = find_wide_binaries(stars, config, apply_perspective=False, ml_method="pecaut_mamajek")
    ab_specs.append(("no_perspective_corr", p_no_persp, templates))
    p_cubic, _ = find_wide_binaries(stars, config, apply_perspective=True, ml_method="banik_cubic")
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
        "banik_2d_mond_simple": {k: v for k, v in banik_simple.items() if not k.startswith("profile_")},
        "banik_2d_qumond_fast": {k: v for k, v in banik_fast.items() if not k.startswith("profile_")},
        "banik_2d_mond_mls": {k: v for k, v in banik_mls.items() if not k.startswith("profile_")},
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
        f"- Dual-RV 3D subsample: **{chae['n_dual_rv_3d']:,}**",
        f"- Shifted-sky chance pairs (`2` shifts combined): **{len(bg) if bg is not None else 0:,}**",
        "",
        "## Primary Estimators",
        "",
        f"- **Banik 2D forward likelihood (`mond_simple`):** `alpha_grav = {banik_simple['alpha_grav']:+.4f} (+{banik_simple['err_plus']:.4f}/-{banik_simple['err_minus']:.4f})`, `z_Newton = {banik_simple['z_newton']:+.2f}`, `z_MOND = {banik_simple['z_alt_model']:+.2f}`, `f_triple = {banik_simple['nuisance_mle']['f_triple']:.3f}`",
        f"- **Boufourou naive median `gamma`:** `{bouf['gamma_naive_median']:.4f} +/- {bouf['gamma_naive_err']:.4f}`",
        f"- **Boufourou tail-truncated `gamma` (`v_tilde <= 1.5`):** `{bouf['gamma_tail_truncated']:.4f} +/- {bouf['gamma_trunc_err']:.4f}`",
        f"- **Boufourou mixture likelihood `gamma`:** `{bouf['gamma_mixture']:.4f} (+{bouf['gamma_mixture_err_plus']:.4f}/-{bouf['gamma_mixture_err_minus']:.4f})`, `f_triple = {bouf['f_triple_fit']:.3f}`",
        f"- **K37 mass-binned onset scan:** `{k37['status']}`",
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

    # Diagnostic figures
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

    # 2. v_tilde distributions in control (0.5-2 kAU) vs test (10-30 kAU)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    vt_c = 0.5 * (vt_edges[:-1] + vt_edges[1:])
    ge_idx = int(np.argmin(np.abs(np.asarray(templates["gamma_e_grid"]) - 1.0)))
    for ax, (lo, hi, title) in zip(axes, [(0.5, 2.0, "Control (0.5–2 kAU)"), (10.0, 30.0, "Deep EFE (10–30 kAU)")]):
        sub = pairs.loc[(pairs["r_sky_kau"] >= lo) & (pairs["r_sky_kau"] < hi), "v_tilde"].to_numpy()
        ax.hist(sub, bins=vt_edges, density=True, alpha=0.45, color="#4e79a7", label=f"DR3 Data (N={len(sub):,})")
        b_mask = np.where((r_edges[:-1] >= lo - 1e-6) & (r_edges[1:] <= hi + 1e-6))[0]
        p_n = np.mean(templates["newton"][ge_idx, b_mask], axis=0) / (vt_edges[1] - vt_edges[0])
        p_m = np.mean(templates["mond_simple"][ge_idx, b_mask], axis=0) / (vt_edges[1] - vt_edges[0])
        ax.plot(vt_c, p_n, lw=2, color="#111111", label="Newton")
        ax.plot(vt_c, p_m, lw=2, color="#d95f02", label="Simple MOND")
        ax.set_xlim(0, 3.2)
        ax.set_xlabel(r"$\tilde{v}$")
        ax.set_title(title)
        ax.legend(fontsize=8)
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
        x_gn = [0.5 * (b["log_gn_range"][0] + b["log_gn_range"][1]) for b in valid_bins]
        y_raw = [b["gamma_g_raw"] for b in valid_bins]
        y_err = [b.get("gamma_g_err", 0.0) for b in valid_bins]
        y_core = [b["gamma_g_core_truncated"] for b in valid_bins]
        y_adj = [b["gamma_g_triple_adjusted"] for b in valid_bins]
        ax.errorbar(x_gn, y_raw, yerr=y_err, fmt="s-", color="#d95f02", capsize=4, label="Raw Median (Chae-style)")
        ax.plot(x_gn, y_core, "^--", color="#7570b3", label="Core Truncated (v_tilde <= 1.5)")
        ax.plot(x_gn, y_adj, "o-", color="#1b9e77", label="Triple-Adjusted")
    ax.axhline(1.0, color="#222222", ls="--", lw=1, label="Newton (1.0)")
    ax.axhline(1.423, color="#d95f02", ls=":", lw=1, label="Simple MOND asymptote (~1.42)")
    ax.set_xlabel(r"$\log_{10}(g_N\ /\ [\mathrm{m\,s^{-2}}])$")
    ax.set_ylabel(r"$\gamma_g = G_{\mathrm{eff}} / G$")
    ax.set_title("Gaia DR3 Effective Gravity vs Newtonian Acceleration")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "dr3_gamma_vs_gn.png", dpi=160)
    plt.close(fig)

    print(json.dumps({"n_pairs": len(pairs), "banik_simple": report["banik_2d_mond_simple"], "boufourou": bouf}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
