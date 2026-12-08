"""Blinding and cryptographic protocol-lock enforcement for Gaia DR4 unblinding."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict


class BlindingViolationError(RuntimeError):
    """Raised when Gaia DR4 data access is attempted before protocol freeze lock."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_code_manifest(root: Path) -> Dict[str, Any]:
    """Compute sorted SHA-256 checksums for all pipeline source and config files."""
    files: Dict[str, str] = {}
    targets = sorted((root / "src" / "wb_gravity").rglob("*.py"))
    scripts_dir = root / "scripts"
    if scripts_dir.is_dir():
        targets.extend(sorted(scripts_dir.glob("*.py")))
    cfg = root / "config" / "protocol_v1.json"
    if cfg.is_file():
        targets.append(cfg)
    targets = sorted(targets, key=lambda p: p.relative_to(root).as_posix())

    hasher = hashlib.sha256()
    for p in targets:
        rel = p.relative_to(root).as_posix()
        digest = _sha256_bytes(p.read_bytes())
        files[rel] = digest
        hasher.update(f"{rel}:{digest}\n".encode("utf-8"))

    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "root_sha256": hasher.hexdigest(),
        "files": files,
    }


def write_freeze_lock(root: Path, lock_filename: str = "FREEZE_LOCK.json") -> Path:
    """Freeze pipeline code and config into FREEZE_LOCK.json prior to DR4 unblinding."""
    manifest = compute_code_manifest(root)
    cfg_path = root / "config" / "protocol_v1.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if "protocol_version" in cfg:
                manifest["protocol_version"] = cfg["protocol_version"]
            if "pre_registered_v1p5_root_sha256" in cfg:
                manifest["pre_registered_v1p5_root_sha256"] = cfg["pre_registered_v1p5_root_sha256"]
        except Exception:
            pass
    lock_path = root / lock_filename
    lock_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return lock_path


def assert_dr4_unblinded(
    root: Path,
    unblind_flag: bool,
    lock_filename: str = "FREEZE_LOCK.json",
) -> Dict[str, Any]:
    """Verify explicit unblind flag and exact code/config hash match against FREEZE_LOCK.json."""
    if not unblind_flag:
        raise BlindingViolationError(
            "Gaia DR4 access is locked. Pass --unblind-dr4 only after Stage 1 review and "
            "freezing the protocol via scripts/04_freeze_protocol.py."
        )
    lock_path = root / lock_filename
    if not lock_path.is_file():
        raise BlindingViolationError(
            f"Missing {lock_filename} in {root}. Freeze Stage 1 code before accessing Gaia DR4."
        )
    recorded = json.loads(lock_path.read_text(encoding="utf-8"))
    current = compute_code_manifest(root)
    if current["files"] != recorded.get("files") or current["root_sha256"] != recorded.get(
        "root_sha256"
    ):
        changed = [
            k
            for k in set(current["files"]) | set(recorded.get("files", {}))
            if current["files"].get(k) != recorded.get("files", {}).get(k)
        ]
        raise BlindingViolationError(
            f"Code or config changed after FREEZE_LOCK.json was written: {sorted(changed)}"
        )
    return recorded
