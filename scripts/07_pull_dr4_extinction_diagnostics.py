"""Post-unblinding diagnostic: pull Gaia DR4 ag, ebpminrp, teff, logg, mh for wide-binary stars."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from wb_gravity.tap import TapClient

ROOT = Path(__file__).resolve().parents[1]
ESA_TAP_URL = "https://gea.esac.esa.int/tap-server/tap"


def _fetch_chunk(chunk_ids: List[int]) -> pd.DataFrame:
    client = TapClient(ESA_TAP_URL, name="ESA-DR4-ext", timeout_s=90.0, max_retries=4)
    id_str = ",".join(str(int(x)) for x in chunk_ids)
    adql = (
        "SELECT source_id, ag, ebpminrp, extinction_origin, teff, logg, mh "
        "FROM gaiadr4.gaia_source "
        f"WHERE source_id IN ({id_str})"
    )
    return client.query_csv(adql, async_mode=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Re-query ESA TAP even if cache exists.")
    args = parser.parse_args()

    dr4_dir = ROOT / "data" / "dr4"
    out_path = dr4_dir / "dr4_wb_extinction_teff.parquet"

    p250 = pd.read_parquet(dr4_dir / "dr4_wide_binaries_250pc.parquet")
    p200 = pd.read_parquet(dr4_dir / "dr4_wide_binaries_200pc.parquet")

    if out_path.is_file() and not args.force:
        ext_df = pd.read_parquet(out_path)
    else:
        ids = sorted(
            set(p250["source_id_1"].astype(np.int64).tolist())
            | set(p250["source_id_2"].astype(np.int64).tolist())
        )
        chunk_size = 500
        chunks = [ids[i : i + chunk_size] for i in range(0, len(ids), chunk_size)]
        frames: List[pd.DataFrame] = []
        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = [pool.submit(_fetch_chunk, ch) for ch in chunks]
            for idx, fut in enumerate(as_completed(futs), start=1):
                frames.append(fut.result())
                if idx % 15 == 0 or idx == len(chunks):
                    print(f"[DR4 ext] fetched {idx}/{len(chunks)} chunks", flush=True)
        ext_df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["source_id"]).reset_index(drop=True)
        ext_df["source_id"] = ext_df["source_id"].astype(np.int64)
        for col in ("ag", "ebpminrp", "teff", "logg", "mh"):
            ext_df[col] = pd.to_numeric(ext_df[col], errors="coerce")
        ext_df.to_parquet(out_path, index=False)

    ext_idx = ext_df.set_index("source_id")
    s1 = p200["source_id_1"].to_numpy(dtype=np.int64)
    s2 = p200["source_id_2"].to_numpy(dtype=np.int64)
    ag1 = ext_idx["ag"].reindex(s1).to_numpy(dtype=float)
    ag2 = ext_idx["ag"].reindex(s2).to_numpy(dtype=float)
    eb1 = ext_idx["ebpminrp"].reindex(s1).to_numpy(dtype=float)
    eb2 = ext_idx["ebpminrp"].reindex(s2).to_numpy(dtype=float)
    te1 = ext_idx["teff"].reindex(s1).to_numpy(dtype=float)
    te2 = ext_idx["teff"].reindex(s2).to_numpy(dtype=float)

    both_ag = np.isfinite(ag1) & np.isfinite(ag2)
    any_ag = np.isfinite(ag1) | np.isfinite(ag2)
    both_eb = np.isfinite(eb1) & np.isfinite(eb2)
    both_teff = np.isfinite(te1) & np.isfinite(te2)
    dist = p200["dist_pc"].to_numpy(dtype=float)
    ag_pair = np.where(np.isfinite(ag1) & np.isfinite(ag2), 0.5 * (ag1 + ag2), np.where(np.isfinite(ag1), ag1, ag2))

    summary = {
        "n_unique_sources_cached": int(len(ext_df)),
        "n_200pc_pairs": int(len(p200)),
        "frac_200pc_both_ag": float(np.mean(both_ag)),
        "frac_200pc_any_ag": float(np.mean(any_ag)),
        "frac_200pc_both_ebpminrp": float(np.mean(both_eb)),
        "frac_200pc_both_teff": float(np.mean(both_teff)),
        "median_ag_all": float(np.nanmedian(ag_pair)),
        "median_ag_d_lt_80pc": float(np.nanmedian(ag_pair[dist < 80.0])) if np.any(dist < 80.0) else float("nan"),
        "median_ag_d_80_200pc": float(np.nanmedian(ag_pair[dist >= 80.0])) if np.any(dist >= 80.0) else float("nan"),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
