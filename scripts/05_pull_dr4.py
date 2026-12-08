"""Stage 2 Unblinding (DO NOT RUN IN STAGE 1): Pull Gaia DR4 and build co-primary catalogs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from wb_gravity.blinding import assert_dr4_unblinded
from wb_gravity.catalog import (
    build_shifted_sky_background,
    find_wide_binaries,
    load_dr4_nss_vetoes,
)
from wb_gravity.tap import pull_dr4_solar_neighborhood

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--unblind-dr4",
        action="store_true",
        help="Explicitly authorize Gaia DR4 download after verifying FREEZE_LOCK.json",
    )
    args = parser.parse_args()
    assert_dr4_unblinded(ROOT, unblind_flag=args.unblind_dr4)

    config = json.loads((ROOT / "config" / "protocol_v1.json").read_text(encoding="utf-8"))
    dr4_dir = ROOT / "data" / "dr4"
    cached_sources = dr4_dir / "dr4_sources_250pc.parquet"
    sources_path = cached_sources if cached_sources.is_file() else pull_dr4_solar_neighborhood(ROOT, dr4_dir, config, unblind_dr4=args.unblind_dr4)
    stars = pd.read_parquet(sources_path)
    nss_vetoes = load_dr4_nss_vetoes(dr4_dir, include_supp=False)

    cutflows = {}
    for d_max in config.get("co_primary_distances_pc", [200.0, 250.0]):
        d_int = int(round(float(d_max)))
        cfg_d = {**config, "distance_max_pc": float(d_max)}
        pairs, cf = find_wide_binaries(
            stars,
            cfg_d,
            apply_perspective=True,
            ml_method="pecaut_mamajek",
            dr4_nss_vetoes=nss_vetoes,
            apply_dr4_source_flags=True,
        )
        pairs.to_parquet(dr4_dir / f"dr4_wide_binaries_{d_int}pc.parquet", index=False)

        shifts = (1.5, -1.5, 3.0, -3.0, 4.5, -4.5, 6.0, -6.0, 7.5, -7.5)
        bg = build_shifted_sky_background(
            stars,
            cfg_d,
            shifts_deg=shifts,
            dr4_nss_vetoes=nss_vetoes,
            apply_dr4_source_flags=True,
        )
        bg.to_parquet(dr4_dir / f"dr4_shifted_sky_{d_int}pc.parquet", index=False)
        cutflows[f"{d_int}pc"] = {
            "cutflow": cf,
            "n_shifted_sky_shifts": len(shifts),
            "n_shifted_sky_chance_pairs": int(len(bg)),
            "chance_rate_estimated_pct": float(100.0 * (len(bg) / len(shifts)) / max(len(pairs), 1)),
            "n_dual_rv_3d": int(pairs["dual_rv_3d"].sum()) if len(pairs) > 0 else 0,
        }

    (dr4_dir / "dr4_cutflow.json").write_text(json.dumps(cutflows, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(cutflows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
