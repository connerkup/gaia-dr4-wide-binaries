"""Stage 1 Step 1: Build templates, triple model, and validate mock injection-recovery."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from wb_gravity.gravity_models import build_template_bank
from wb_gravity.triples import load_or_build_triple_pdf
from wb_gravity.validation import run_mock_suite

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    config = json.loads((ROOT / "config" / "protocol_v1.json").read_text(encoding="utf-8"))
    tmpl_cache = ROOT / "results" / "templates" / "templates_v2_crn_ge.npz"
    templates = build_template_bank(config, cache_path=tmpl_cache)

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

    report = run_mock_suite(templates, triple_pdf, config)
    report["triple_model_dr3_diagnostics"] = trip_diag

    out_dir = ROOT / "results" / "stage1_mocks"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "mock_validation_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# Stage 1 Synthetic Injection-Recovery Validation",
        "",
        f"All gates passed: `{report['all_gates_passed']}`",
        "",
        f"- DR3 undetected triple survival fraction (all): `{trip_diag['survival_fraction_all']:.3f}`",
        f"- DR3 undetected triple median inner photocenter kick: `{trip_diag['median_dv_in_kms_undetected']:.3f} km/s`",
        "",
        "| Scenario | Truth `alpha` | Fit `alpha_grav` | `z_truth` | `gamma_naive` | `gamma_trunc` | `gamma_mix` | `f_trip_fit` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, sc in report["scenarios"].items():
        b = sc["banik_2d"]
        bf = sc["boufourou"]
        lines.append(
            f"| {name} | {sc['truth']['expected_alpha_simple']:.3f} | "
            f"{b['alpha_grav']:+.3f} (+{b['err_plus']:.3f}/-{b['err_minus']:.3f}) | "
            f"{sc['z_alpha_vs_truth']:+.2f} | {bf['gamma_naive_median']:.3f} | "
            f"{bf['gamma_tail_truncated']:.3f} | {bf['gamma_mixture']:.3f} | "
            f"{b['nuisance_mle']['f_triple']:.3f} |"
        )
    lines += ["", "## Gates", ""]
    for gk, gv in report["gates"].items():
        lines.append(f"- `{gk}`: `{gv}`")
    (out_dir / "mock_validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Plot 1: Mock recovery summary
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    names = list(report["scenarios"].keys())
    y_pos = np.arange(len(names))
    a_est = [report["scenarios"][k]["banik_2d"]["alpha_grav"] for k in names]
    a_ep = [report["scenarios"][k]["banik_2d"]["err_plus"] for k in names]
    a_em = [report["scenarios"][k]["banik_2d"]["err_minus"] for k in names]
    a_true = [report["scenarios"][k]["truth"]["expected_alpha_simple"] for k in names]

    axes[0].errorbar(a_est, y_pos, xerr=[a_em, a_ep], fmt="o", color="#1f4e79", capsize=4, label="Recovered 2D MLE")
    axes[0].scatter(a_true, y_pos, marker="x", s=70, color="#c00000", zorder=5, label="Injected Truth")
    axes[0].axvline(0.0, color="gray", ls="--", lw=1)
    axes[0].axvline(1.0, color="gray", ls=":", lw=1)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(names, fontsize=8)
    axes[0].set_xlabel(r"$\alpha_{\mathrm{grav}}$")
    axes[0].set_title("2D Forward Likelihood Recovery")
    axes[0].legend(fontsize=8)

    g_naive = [report["scenarios"][k]["boufourou"]["gamma_naive_median"] for k in names]
    g_trunc = [report["scenarios"][k]["boufourou"]["gamma_tail_truncated"] for k in names]
    g_mix = [report["scenarios"][k]["boufourou"]["gamma_mixture"] for k in names]
    axes[1].plot(g_naive, y_pos + 0.15, "s", color="#d95f02", label="Naive Median")
    axes[1].plot(g_trunc, y_pos, "^", color="#7570b3", label="Tail-Truncated (v<=1.5)")
    axes[1].plot(g_mix, y_pos - 0.15, "o", color="#1b9e77", label="Mixture Likelihood")
    axes[1].axvline(1.0, color="gray", ls="--", lw=1)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([""] * len(names))
    axes[1].set_xlabel(r"$\gamma = G_{\mathrm{eff}} / G$")
    axes[1].set_title("Boufourou Estimator Comparison")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "mock_recovery.png", dpi=160)
    plt.close(fig)

    # Plot 2: Orbit templates in outermost bin (18-30 kAU)
    vt_c = 0.5 * (vt_edges[:-1] + vt_edges[1:])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ge_idx = int(np.argmin(np.abs(np.asarray(templates["gamma_e_grid"]) - 1.0)))
    for m, col, lbl in [
        ("newton", "#222222", "Newtonian GR"),
        ("qumond_fast", "#1b9e77", "Fast-Return QUMOND (a*=8.45e-11)"),
        ("mond_standard", "#e7298a", "Standard n=2 QUMOND (a0=1.2e-10)"),
        ("mond_simple", "#d95f02", "Simple MOND (a0=1.2e-10)"),
        ("mond_mls", "#7570b3", "MLS MOND (a0=1.2e-10)"),
    ]:
        ax.plot(vt_c, templates[m][ge_idx, -1], lw=2, color=col, label=lbl)
    ax.plot(vt_c, triple_pdf[-1], lw=1.5, ls="--", color="#c00000", label="Residual Undetected Triples (DR3)")
    ax.set_xlim(0.0, 3.5)
    ax.set_xlabel(r"$\tilde{v} = v_{\mathrm{sky}} / v_c$")
    ax.set_ylabel("Probability density per bin")
    ax.set_title("Predicted Velocity Distributions at 18–30 kAU (gamma_e = 1.0)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "v_tilde_templates.png", dpi=160)
    plt.close(fig)

    print(json.dumps({"all_gates_passed": report["all_gates_passed"], "gates": report["gates"]}, indent=2))
    return 0 if report["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
