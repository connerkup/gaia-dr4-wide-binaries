"""Stage 2 Gate (DO NOT RUN IN STAGE 1): Freeze pipeline hashes into FREEZE_LOCK.json."""
from __future__ import annotations

import json
from pathlib import Path

from wb_gravity.blinding import write_freeze_lock

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    lock_path = write_freeze_lock(ROOT)
    data = json.loads(lock_path.read_text(encoding="utf-8"))
    print(f"Wrote {lock_path} (root_sha256={data['root_sha256']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
