"""IVOA TAP/ADQL client for Gaia DR3 (calibration) and blinded DR4 queries."""
from __future__ import annotations

import hashlib
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd
import requests
import truststore

from wb_gravity.blinding import assert_dr4_unblinded

# Use Windows/OS native TLS store so ARI Heidelberg and ESA CDN certificates validate cleanly.
truststore.inject_into_ssl()

DR3_CANONICAL_COLUMNS: Tuple[str, ...] = (
    "source_id",
    "ra",
    "dec",
    "ra_error",
    "dec_error",
    "parallax",
    "parallax_error",
    "parallax_over_error",
    "pmra",
    "pmra_error",
    "pmdec",
    "pmdec_error",
    "pmra_pmdec_corr",
    "phot_g_mean_mag",
    "phot_bp_mean_mag",
    "phot_rp_mean_mag",
    "bp_rp",
    "phot_bp_rp_excess_factor",
    "ruwe",
    "astrometric_excess_noise",
    "ipd_gof_harmonic_amplitude",
    "ipd_frac_multi_peak",
    "radial_velocity",
    "radial_velocity_error",
    "visibility_periods_used",
    "non_single_star",
    "l",
    "b",
)

DR3_ENDPOINTS: Tuple[Tuple[str, str, str], ...] = (
    ("IRSA", "https://irsa.ipac.caltech.edu/TAP", "gaia_dr3_source"),
    ("GAVO-DC", "https://dc.g-vo.org/tap", "gaia.dr3lite"),
    ("ESA", "https://gea.esac.esa.int/tap-server/tap", "gaiadr3.gaia_source"),
)

DR4_ENDPOINTS: Tuple[Tuple[str, str], ...] = (
    ("ESA", "https://gea.esac.esa.int/tap-server/tap"),
    ("ARI-GAVO", "https://gaia.ari.uni-heidelberg.de/tap"),
)


class TapQueryError(RuntimeError):
    """Raised when all TAP mirrors fail for an ADQL query."""


class TapClient:
    """Resilient IVOA TAP client with sync/async fallback and provenance logging."""

    def __init__(
        self,
        base_url: str,
        name: str = "TAP",
        timeout_s: float = 120.0,
        max_retries: int = 4,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.name = name
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "wb-gravity/0.1 (Python requests)"})

    def query_csv(self, adql: str, async_mode: bool = False, maxrec: Optional[int] = None) -> pd.DataFrame:
        """Execute ADQL query and return parsed pandas DataFrame."""
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                if async_mode:
                    text = self._run_async(adql, maxrec=maxrec)
                else:
                    text = self._run_sync(adql, maxrec=maxrec)
                if text.lstrip().startswith("<?xml") and "ERROR" in text:
                    raise TapQueryError(f"{self.name} returned VOTable error: {text[:400]}")
                df = pd.read_csv(io.StringIO(text))
                if maxrec is not None and len(df) >= maxrec:
                    raise TapQueryError(
                        f"{self.name} hit MAXREC={maxrec} row limit ({len(df)} rows); split query smaller"
                    )
                return df
            except Exception as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(min(2.0 ** (attempt + 1), 15.0))
        raise TapQueryError(f"{self.name} query failed after {self.max_retries} attempts: {last_err}")

    def _run_sync(self, adql: str, maxrec: Optional[int] = None) -> str:
        payload = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}
        if maxrec is not None:
            payload["MAXREC"] = str(maxrec)
        resp = self.session.post(f"{self.base_url}/sync", data=payload, timeout=self.timeout_s)
        if resp.status_code in (429, 502, 503, 504):
            raise TapQueryError(f"HTTP {resp.status_code} from {self.name}/sync")
        resp.raise_for_status()
        return resp.text

    def _run_async(self, adql: str, maxrec: Optional[int] = None) -> str:
        payload = {
            "REQUEST": "doQuery",
            "LANG": "ADQL",
            "FORMAT": "csv",
            "PHASE": "RUN",
            "QUERY": adql,
        }
        if maxrec is not None:
            payload["MAXREC"] = str(maxrec)
        resp = self.session.post(
            f"{self.base_url}/async",
            data=payload,
            timeout=self.timeout_s,
            allow_redirects=False,
        )
        if resp.status_code in (429, 502, 503, 504):
            raise TapQueryError(f"HTTP {resp.status_code} from {self.name}/async")
        if resp.status_code in (302, 303):
            job_url = resp.headers["Location"]
        else:
            resp.raise_for_status()
            job_url = resp.url
        if not job_url.startswith("http"):
            job_url = f"{self.base_url}/{job_url.lstrip('/')}"

        deadline = time.monotonic() + max(self.timeout_s, 360.0)
        while time.monotonic() < deadline:
            phase_r = self.session.get(f"{job_url}/phase", timeout=30.0)
            if phase_r.status_code in (429, 502, 503, 504):
                time.sleep(3.0)
                continue
            phase_r.raise_for_status()
            phase = phase_r.text.strip().upper()
            if phase == "COMPLETED":
                res = self.session.get(f"{job_url}/results/result", timeout=self.timeout_s)
                if res.status_code in (429, 502, 503, 504):
                    raise TapQueryError(f"HTTP {res.status_code} fetching async result from {self.name}")
                res.raise_for_status()
                return res.text
            if phase in ("ERROR", "ABORTED"):
                err_txt = ""
                try:
                    err_txt = self.session.get(f"{job_url}/error", timeout=15.0).text.strip()[:300]
                except Exception:
                    pass
                raise TapQueryError(f"{self.name} async job {job_url} ended in {phase}: {err_txt}")
            time.sleep(2.0)
        raise TapQueryError(f"{self.name} async job {job_url} timed out")


def _normalize_dr3_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in DR3_CANONICAL_COLUMNS:
        if col not in out.columns:
            out[col] = float("nan")
    if out["parallax_over_error"].isna().all() and "parallax_error" in out.columns:
        out["parallax_over_error"] = out["parallax"] / out["parallax_error"]
    if out["bp_rp"].isna().all():
        out["bp_rp"] = out["phot_bp_mean_mag"] - out["phot_rp_mean_mag"]
    return out[list(DR3_CANONICAL_COLUMNS)]


def build_dr3_slice_adql(
    table_name: str,
    ra_min: float,
    ra_max: float,
    parallax_min: float = 4.0,
    parallax_snr_min: float = 10.0,
    g_mag_max: float = 17.0,
    abs_b_min: float = 15.0,
) -> str:
    """Build ADQL query for one RA slice of Gaia DR3 Solar-neighborhood stars."""
    if table_name == "gaia.dr3lite":
        cols = (
            "source_id, ra, dec, ra_error, dec_error, parallax, parallax_error, "
            "parallax / parallax_error AS parallax_over_error, "
            "pmra, pmra_error, pmdec, pmdec_error, "
            "phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, "
            "(phot_bp_mean_mag - phot_rp_mean_mag) AS bp_rp, "
            "phot_bp_rp_excess_factor, ruwe, astrometric_excess_noise, "
            "radial_velocity, radial_velocity_error, visibility_periods_used"
        )
        where = (
            f"ra >= {ra_min} AND ra < {ra_max} "
            f"AND parallax > {parallax_min} "
            f"AND parallax_error > 0 AND (parallax / parallax_error) > {parallax_snr_min} "
            f"AND phot_g_mean_mag < {g_mag_max} "
            f"AND ruwe IS NOT NULL"
        )
    else:
        cols = ", ".join(DR3_CANONICAL_COLUMNS)
        where = (
            f"ra >= {ra_min} AND ra < {ra_max} "
            f"AND parallax > {parallax_min} "
            f"AND parallax_over_error > {parallax_snr_min} "
            f"AND phot_g_mean_mag < {g_mag_max} "
            f"AND (b > {abs_b_min} OR b < -{abs_b_min}) "
            f"AND ruwe IS NOT NULL"
        )
    return f"SELECT {cols} FROM {table_name} WHERE {where}"


def pull_dr3_solar_neighborhood(
    out_dir: Path,
    config: Dict[str, Any],
    ra_step_deg: float = 30.0,
    endpoints: Optional[Iterable[Tuple[str, str, str]]] = None,
) -> Path:
    """Download Gaia DR3 Solar-neighborhood catalog in resumable RA slices."""
    out_dir.mkdir(parents=True, exist_ok=True)
    slices_dir = out_dir / "slices"
    slices_dir.mkdir(parents=True, exist_ok=True)

    p_min = 1000.0 / float(config.get("download_distance_max_pc", config["distance_max_pc"]))
    snr_min = float(config.get("parallax_snr_extended", 10.0))
    g_max = float(config["g_mag_max"])
    b_min = float(config["abs_b_min_deg"])
    mirror_list = list(endpoints or DR3_ENDPOINTS)

    ra_edges = [i * ra_step_deg for i in range(int(round(360.0 / ra_step_deg)) + 1)]
    slice_paths: List[Path] = []
    provenance_rows: List[Dict[str, Any]] = []

    for idx in range(len(ra_edges) - 1):
        ra0, ra1 = ra_edges[idx], ra_edges[idx + 1]
        slice_path = slices_dir / f"dr3_ra_{int(ra0):03d}_{int(ra1):03d}.parquet"
        if slice_path.is_file():
            df_slice = pd.read_parquet(slice_path)
            slice_paths.append(slice_path)
            provenance_rows.append(
                {"ra_min": ra0, "ra_max": ra1, "rows": int(len(df_slice)), "cached": True}
            )
            continue

        df_slice = None
        used_mirror = None
        used_adql = None
        last_err: Optional[Exception] = None
        for name, url, table in mirror_list:
            adql = build_dr3_slice_adql(table, ra0, ra1, p_min, snr_min, g_max, b_min)
            client = TapClient(url, name=name, timeout_s=120.0, max_retries=3)
            try:
                raw = client.query_csv(adql, async_mode=False)
                df_slice = _normalize_dr3_frame(raw)
                used_mirror = name
                used_adql = adql
                break
            except Exception as exc:
                last_err = exc
                continue
        if df_slice is None:
            raise TapQueryError(f"All DR3 TAP mirrors failed for RA [{ra0}, {ra1}): {last_err}")

        df_slice.to_parquet(slice_path, index=False)
        slice_paths.append(slice_path)
        provenance_rows.append(
            {
                "ra_min": ra0,
                "ra_max": ra1,
                "mirror": used_mirror,
                "rows": int(len(df_slice)),
                "adql": used_adql,
                "cached": False,
            }
        )

    merged = pd.concat([pd.read_parquet(p) for p in slice_paths], ignore_index=True)
    merged = merged.drop_duplicates(subset=["source_id"]).reset_index(drop=True)
    merged_path = out_dir / "dr3_sources_250pc.parquet"
    merged.to_parquet(merged_path, index=False)

    manifest = {
        "release": "Gaia DR3",
        "pulled_utc": datetime.now(timezone.utc).isoformat(),
        "total_rows": int(len(merged)),
        "parquet_sha256": hashlib.sha256(merged_path.read_bytes()).hexdigest(),
        "slices": provenance_rows,
    }
    (out_dir / "dr3_pull_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return merged_path


def build_dr4_queries(
    config: Dict[str, Any],
    ra_min: float = 0.0,
    ra_max: float = 360.0,
    b_hemisphere: Optional[str] = None,
) -> Dict[str, str]:
    """Construct pure-ADQL-2.0 Gaia DR4 queries verified against ESA/ARI TAP_SCHEMA."""
    p_min = 1000.0 / float(config.get("download_distance_max_pc", config["distance_max_pc"]))
    snr_min = float(config.get("parallax_snr_extended", 10.0))
    g_max = float(config["g_mag_max"])
    b_min = float(config["abs_b_min_deg"])

    if b_hemisphere == "north":
        b_clause = f"g.b > {b_min}"
    elif b_hemisphere == "south":
        b_clause = f"g.b < -{b_min}"
    else:
        b_clause = f"(g.b > {b_min} OR g.b < -{b_min})"

    gaia_source_adql = (
        "SELECT g.source_id, g.ra, g.dec, g.ra_error, g.dec_error, "
        "g.parallax, g.parallax_error, g.parallax_over_error, "
        "g.pmra, g.pmra_error, g.pmdec, g.pmdec_error, g.pmra_pmdec_corr, "
        "g.phot_g_mean_mag, g.phot_bp_mean_mag, g.phot_rp_mean_mag, "
        "g.phot_g_mean_flux, g.phot_bp_mean_flux, g.phot_rp_mean_flux, "
        "g.bp_rp, g.ruwe, g.astrometric_excess_noise, "
        "g.ipd_gof_harmonic_amplitude, g.ipd_frac_multi_peak, "
        "g.radial_velocity, g.radial_velocity_error, g.rv_nb_transits, "
        "g.rv_renormalised_gof, g.rv_single_outlier_probability, g.has_systemic_rv, "
        "g.visibility_periods_used, g.astrometric_params, g.astrometry_origin, "
        "g.blended, g.unreliable_astrometry, g.rv_assumed_sb2, g.tentative_parallax_bias, "
        "g.l, g.b "
        "FROM gaiadr4.gaia_source AS g "
        f"WHERE g.ra >= {ra_min} AND g.ra < {ra_max} "
        f"AND g.parallax > {p_min} "
        f"AND g.parallax_over_error > {snr_min} "
        f"AND g.phot_g_mean_mag < {g_max} "
        f"AND {b_clause}"
    )

    ra_clause = f"g.ra >= {ra_min} AND g.ra < {ra_max}"
    nss_flag_queries = {
        "nss_two_body_orbit": (
            "SELECT n.source_id, n.solution_type, n.subtype, n.period, n.eccentricity, "
            "n.significance, n.gof, n.flags, n.parallax, n.parallax_error, "
            "n.pmra, n.pmra_error, n.pmdec, n.pmdec_error "
            "FROM gaiadr4.nss_two_body_orbit AS n "
            "JOIN gaiadr4.gaia_source AS g ON n.source_id = g.source_id "
            f"WHERE {ra_clause} AND (g.parallax > {p_min} OR n.parallax > {p_min}) AND g.phot_g_mean_mag < {g_max}"
        ),
        "nss_multiple_orbits": (
            "SELECT n.source_id, n.solution_type, n.subtype, n.degree_of_trend, "
            "n.acceleration_ra, n.acceleration_dec, n.significance, n.gof, n.flags, "
            "n.parallax, n.parallax_error, n.pmra, n.pmra_error, n.pmdec, n.pmdec_error "
            "FROM gaiadr4.nss_multiple_orbits AS n "
            "JOIN gaiadr4.gaia_source AS g ON n.source_id = g.source_id "
            f"WHERE {ra_clause} AND (g.parallax > {p_min} OR n.parallax > {p_min}) AND g.phot_g_mean_mag < {g_max}"
        ),
        "nss_acceleration_astro": (
            "SELECT n.source_id, n.solution_type, n.accel_ra, n.accel_dec, "
            "n.significance, n.gof, n.flags, n.parallax, n.parallax_error, "
            "n.pmra, n.pmra_error, n.pmdec, n.pmdec_error "
            "FROM gaiadr4.nss_acceleration_astro AS n "
            "JOIN gaiadr4.gaia_source AS g ON n.source_id = g.source_id "
            f"WHERE {ra_clause} AND (g.parallax > {p_min} OR n.parallax > {p_min}) AND g.phot_g_mean_mag < {g_max}"
        ),
        "nss_non_linear_spectro": (
            "SELECT n.source_id, n.solution_type, n.subtype, n.degree_of_trend, n.gof, n.flags "
            "FROM gaiadr4.nss_non_linear_spectro AS n "
            "JOIN gaiadr4.gaia_source AS g ON n.source_id = g.source_id "
            f"WHERE {ra_clause} AND g.parallax > {p_min} AND g.phot_g_mean_mag < {g_max}"
        ),
        "nss_resolved_pair": (
            "SELECT r.source_id, r.source_id_secondary, r.solution_type, "
            "r.separation, r.separation_au, r.flags "
            "FROM gaiadr4.nss_resolved_pair AS r "
            "JOIN gaiadr4.gaia_source AS g ON r.source_id = g.source_id "
            f"WHERE {ra_clause} AND (g.parallax > {p_min} OR r.parallax > {p_min}) AND g.phot_g_mean_mag < {g_max}"
        ),
        "nss_multiplicity": (
            "SELECT m.source_id, m.number_of_pairs, m.related_sources "
            "FROM gaiadr4.nss_multiplicity AS m "
            "JOIN gaiadr4.gaia_source AS g ON m.source_id = g.source_id "
            f"WHERE {ra_clause} AND g.parallax > {p_min} AND g.phot_g_mean_mag < {g_max}"
        ),
        "nss_vim_fl": (
            "SELECT v.source_id, v.solution_type, v.significance, v.gof, v.flags "
            "FROM gaiadr4.nss_vim_fl AS v "
            "JOIN gaiadr4.gaia_source AS g ON v.source_id = g.source_id "
            f"WHERE {ra_clause} AND (g.parallax > {p_min} OR v.parallax > {p_min}) AND g.phot_g_mean_mag < {g_max}"
        ),
        "nss_two_body_orbit_supp": (
            "SELECT n.source_id, n.solution_type, n.subtype, n.period, n.eccentricity, "
            "n.significance, n.gof, n.flags "
            "FROM gaiadr4.nss_two_body_orbit_supp AS n "
            "JOIN gaiadr4.gaia_source AS g ON n.source_id = g.source_id "
            f"WHERE {ra_clause} AND (g.parallax > {p_min} OR n.parallax > {p_min}) AND g.phot_g_mean_mag < {g_max}"
        ),
        "nss_multiple_orbits_supp": (
            "SELECT n.source_id, n.solution_type, n.subtype, n.degree_of_trend, "
            "n.acceleration_ra, n.acceleration_dec, n.significance, n.gof, n.flags "
            "FROM gaiadr4.nss_multiple_orbits_supp AS n "
            "JOIN gaiadr4.gaia_source AS g ON n.source_id = g.source_id "
            f"WHERE {ra_clause} AND (g.parallax > {p_min} OR n.parallax > {p_min}) AND g.phot_g_mean_mag < {g_max}"
        ),
        "nss_acceleration_astro_supp": (
            "SELECT n.source_id, n.solution_type, n.accel_ra, n.accel_dec, "
            "n.significance, n.gof, n.flags "
            "FROM gaiadr4.nss_acceleration_astro_supp AS n "
            "JOIN gaiadr4.gaia_source AS g ON n.source_id = g.source_id "
            f"WHERE {ra_clause} AND (g.parallax > {p_min} OR n.parallax > {p_min}) AND g.phot_g_mean_mag < {g_max}"
        ),
        "nss_resolved_pair_supp": (
            "SELECT r.source_id, r.source_id_secondary, r.solution_type, "
            "r.separation, r.separation_au, r.flags "
            "FROM gaiadr4.nss_resolved_pair_supp AS r "
            "JOIN gaiadr4.gaia_source AS g ON r.source_id = g.source_id "
            f"WHERE {ra_clause} AND (g.parallax > {p_min} OR r.parallax > {p_min}) AND g.phot_g_mean_mag < {g_max}"
        ),
    }
    return {"gaia_source": gaia_source_adql, **nss_flag_queries}


def _pull_tile_recursive(
    table_key: str,
    ra0: float,
    ra1: float,
    b_hemi: Optional[str],
    tile_dir: Path,
    config: Dict[str, Any],
    row_cap: int = 49_000,
    min_width_deg: float = 0.25,
) -> List[Path]:
    """Fetch one DR4 RA/hemisphere tile via ESA async (ARI fallback), bisecting if >= row_cap."""
    tile_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{table_key}_ra_{ra0:06.2f}_{ra1:06.2f}_{b_hemi or 'all'}"
    cache_path = tile_dir / f"{stem}.parquet"
    split_marker = tile_dir / f"{stem}.split"

    if cache_path.is_file():
        return [cache_path]
    if split_marker.is_file():
        mid = 0.5 * (ra0 + ra1)
        return _pull_tile_recursive(
            table_key, ra0, mid, b_hemi, tile_dir, config, row_cap, min_width_deg
        ) + _pull_tile_recursive(
            table_key, mid, ra1, b_hemi, tile_dir, config, row_cap, min_width_deg
        )

    adql = build_dr4_queries(config, ra0, ra1, b_hemisphere=b_hemi)[table_key]
    df_tile: Optional[pd.DataFrame] = None
    used_mirror = ""
    last_err: Optional[Exception] = None
    for name, url in DR4_ENDPOINTS:
        client = TapClient(url, name=name, timeout_s=300.0, max_retries=4)
        try:
            if name == "ESA":
                df_tile = client.query_csv(adql, async_mode=True, maxrec=None)
            else:
                df_tile = client.query_csv(adql, async_mode=False, maxrec=2_000_000)
            used_mirror = name
            break
        except Exception as exc:
            last_err = exc
    if df_tile is None:
        raise TapQueryError(
            f"All DR4 TAP mirrors failed for {table_key} RA [{ra0:.2f}, {ra1:.2f}) ({b_hemi}): {last_err}"
        )

    if used_mirror == "ESA" and len(df_tile) >= row_cap and (ra1 - ra0) > min_width_deg:
        split_marker.write_text("split\n", encoding="utf-8")
        print(
            f"[DR4 {table_key}] RA [{ra0:.2f}, {ra1:.2f}) ({b_hemi or 'all'}) hit {len(df_tile):,} >= {row_cap:,}; bisecting",
            flush=True,
        )
        mid = 0.5 * (ra0 + ra1)
        return _pull_tile_recursive(
            table_key, ra0, mid, b_hemi, tile_dir, config, row_cap, min_width_deg
        ) + _pull_tile_recursive(
            table_key, mid, ra1, b_hemi, tile_dir, config, row_cap, min_width_deg
        )

    df_tile.to_parquet(cache_path, index=False)
    print(
        f"[DR4 {table_key}] RA [{ra0:.2f}, {ra1:.2f}) ({b_hemi or 'all'}): {len(df_tile):,} rows via {used_mirror}",
        flush=True,
    )
    return [cache_path]


def pull_dr4_solar_neighborhood(
    root: Path,
    out_dir: Path,
    config: Dict[str, Any],
    unblind_dr4: bool = False,
    ra_step_deg: float = 10.0,
) -> Path:
    """Pull Gaia DR4 Solar-neighborhood and NSS tables ONLY after FREEZE_LOCK verification."""
    lock_manifest = assert_dr4_unblinded(root, unblind_flag=unblind_dr4)
    out_dir.mkdir(parents=True, exist_ok=True)
    slices_dir = out_dir / "slices"
    slices_dir.mkdir(parents=True, exist_ok=True)

    ra_edges = [i * ra_step_deg for i in range(int(round(360.0 / ra_step_deg)) + 1)]
    src_jobs = [
        (ra_edges[i], ra_edges[i + 1], hemi)
        for i in range(len(ra_edges) - 1)
        for hemi in ("north", "south")
    ]
    slice_paths: List[Path] = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = {
            pool.submit(
                _pull_tile_recursive,
                "gaia_source",
                r0,
                r1,
                hemi,
                slices_dir / "gaia_source",
                config,
            ): (r0, r1, hemi)
            for r0, r1, hemi in src_jobs
        }
        for fut in as_completed(futs):
            slice_paths.extend(fut.result())

    merged = pd.concat([pd.read_parquet(p) for p in sorted(slice_paths)], ignore_index=True)
    merged = merged.drop_duplicates(subset=["source_id"]).reset_index(drop=True)
    if len(merged) < 1_400_000:
        raise TapQueryError(
            f"DR4 gaia_source completeness check failed: got {len(merged):,} rows (< 1,400,000)"
        )
    merged_path = out_dir / "dr4_sources_250pc.parquet"
    merged.to_parquet(merged_path, index=False)

    nss_keys = [k for k in build_dr4_queries(config).keys() if k != "gaia_source"]
    nss_ra_edges = [i * 30.0 for i in range(13)]
    nss_rows: Dict[str, int] = {}
    for tbl in nss_keys:
        tp = out_dir / f"dr4_{tbl}.parquet"
        if tp.is_file():
            nss_rows[tbl] = int(len(pd.read_parquet(tp)))
            continue
        tbl_paths: List[Path] = []
        try:
            with ThreadPoolExecutor(max_workers=3) as pool:
                futs = {
                    pool.submit(
                        _pull_tile_recursive,
                        tbl,
                        nss_ra_edges[i],
                        nss_ra_edges[i + 1],
                        None,
                        slices_dir / tbl,
                        config,
                    ): i
                    for i in range(len(nss_ra_edges) - 1)
                }
                for fut in as_completed(futs):
                    tbl_paths.extend(fut.result())
            df_t = pd.concat([pd.read_parquet(p) for p in sorted(tbl_paths)], ignore_index=True)
            dedup_cols = (
                ["source_id", "source_id_secondary"]
                if "source_id_secondary" in df_t.columns
                else ["source_id"]
            )
            df_t = df_t.drop_duplicates(subset=dedup_cols).reset_index(drop=True)
            df_t.to_parquet(tp, index=False)
            nss_rows[tbl] = int(len(df_t))
            print(f"[DR4 {tbl}] TOTAL merged: {nss_rows[tbl]:,} rows", flush=True)
        except Exception as exc:
            if tbl.endswith("_supp"):
                print(f"[DR4 {tbl}] skipped supplemental errors: {exc}", flush=True)
            else:
                raise TapQueryError(f"Failed pulling primary NSS table {tbl}: {exc}") from exc

    manifest = {
        "release": "Gaia DR4",
        "pulled_utc": datetime.now(timezone.utc).isoformat(),
        "freeze_lock_root_sha256": lock_manifest["root_sha256"],
        "total_rows": int(len(merged)),
        "parquet_sha256": hashlib.sha256(merged_path.read_bytes()).hexdigest(),
        "nss_table_rows": nss_rows,
    }
    (out_dir / "dr4_pull_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return merged_path
