"""Stage 1 Step 2: Pull Gaia DR3 250 pc catalog and build isolated wide binaries + shifted sky."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from wb_gravity.catalog import build_shifted_sky_background, find_wide_binaries
from wb_gravity.tap import pull_dr3_solar_neighborhood

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    config = json.loads((ROOT / "config" / "protocol_v1.json").read_text(encoding="utf-8"))
    dr3_dir = ROOT / "data" / "dr3"

    sources_path = dr3_dir / "dr3_sources_250pc.parquet"
    if not sources_path.is_file():
        sources_path = pull_dr3_solar_neighborhood(dr3_dir, config)
    stars = pd.read_parquet(sources_path)
    print(f"Loaded {len(stars):,} Gaia DR3 stars within {config.get('download_distance_max_pc', config['distance_max_pc'])} pc")

    pairs, cutflow = find_wide_binaries(stars, config, apply_perspective=True, ml_method="pecaut_mamajek", apply_dr4_source_flags=False)
    pairs_path = dr3_dir / "dr3_wide_binaries.parquet"
    pairs.to_parquet(pairs_path, index=False)

    shifts = (1.5, -1.5, 3.0, -3.0, 4.5, -4.5, 6.0, -6.0, 7.5, -7.5)
    bg = build_shifted_sky_background(stars, config, shifts_deg=shifts, apply_dr4_source_flags=False)
    bg_path = dr3_dir / "dr3_shifted_sky.parquet"
    bg.to_parquet(bg_path, index=False)

    cutflow_out = {
        "cutflow": cutflow,
        "n_shifted_sky_shifts": len(shifts),
        "n_shifted_sky_chance_pairs": int(len(bg)),
        "chance_rate_estimated_pct": float(100.0 * (len(bg) / len(shifts)) / max(len(pairs), 1)),
        "n_dual_rv_3d": int(pairs["dual_rv_3d"].sum()) if len(pairs) > 0 else 0,
    }
    (dr3_dir / "dr3_cutflow.json").write_text(json.dumps(cutflow_out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(cutflow_out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
