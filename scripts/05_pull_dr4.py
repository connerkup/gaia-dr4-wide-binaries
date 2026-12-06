"""Stage 2 Unblinding (DO NOT RUN IN STAGE 1): Pull Gaia DR4 after FREEZE_LOCK verification."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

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
    config = json.loads((ROOT / "config" / "protocol_v1.json").read_text(encoding="utf-8"))
    out = pull_dr4_solar_neighborhood(
        ROOT, ROOT / "data" / "dr4", config, unblind_dr4=args.unblind_dr4
    )
    print(f"DR4 unblinded pull complete: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
