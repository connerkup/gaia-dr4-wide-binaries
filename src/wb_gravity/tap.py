"""IVOA TAP/ADQL client for Gaia DR3 (calibration) and blinded DR4 queries."""
from __future__ import annotations

import hashlib
import io
import json
import time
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
    ("ARI-GAVO", "https://gaia.ari.uni-heidelberg.de/tap"),
    ("ESA", "https://gea.esac.esa.int/tap-server/tap"),
    ("AIP", "https://gaia.aip.de/tap"),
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

    def query_csv(self, adql: str, async_mode: bool = False) -> pd.DataFrame:
        """Execute ADQL query and return parsed pandas DataFrame."""
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                if async_mode:
                    text = self._run_async(adql)
                else:
                    text = self._run_sync(adql)
                if text.lstrip().startswith("<?xml") and "ERROR" in text:
                    raise TapQueryError(f"{self.name} returned VOTable error: {text[:400]}")
                df = pd.read_csv(io.StringIO(text))
                if len(df) >= 2_000_000:
                    raise TapQueryError(
                        f"{self.name} hit MAXREC=2000000 row limit ({len(df)} rows); split query smaller"
                    )
                return df
            except Exception as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(min(2.0 ** (attempt + 1), 15.0))
        raise TapQueryError(f"{self.name} query failed after {self.max_retries} attempts: {last_err}")

    def _run_sync(self, adql: str) -> str:
        resp = self.session.post(
            f"{self.base_url}/sync",
            data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "MAXREC": "2000000", "QUERY": adql},
            timeout=self.timeout_s,
        )
        if resp.status_code in (429, 502, 503, 504):
            raise TapQueryError(f"HTTP {resp.status_code} from {self.name}/sync")
        resp.raise_for_status()
        return resp.text

    def _run_async(self, adql: str) -> str:
        resp = self.session.post(
            f"{self.base_url}/async",
            data={
                "REQUEST": "doQuery",
                "LANG": "ADQL",
                "FORMAT": "csv",
                "MAXREC": "2000000",
                "PHASE": "RUN",
                "QUERY": adql,
            },
            timeout=self.timeout_s,
            allow_redirects=False,
        )
        if resp.status_code in (302, 303):
            job_url = resp.headers["Location"]
        else:
            resp.raise_for_status()
            job_url = resp.url
        if not job_url.startswith("http"):
            job_url = f"{self.base_url}/{job_url.lstrip('/')}"

        deadline = time.monotonic() + max(self.timeout_s, 300.0)
        while time.monotonic() < deadline:
            phase_r = self.session.get(f"{job_url}/phase", timeout=30.0)
            phase_r.raise_for_status()
            phase = phase_r.text.strip().upper()
            if phase == "COMPLETED":
                res = self.session.get(f"{job_url}/results/result", timeout=self.timeout_s)
                res.raise_for_status()
                return res.text
            if phase in ("ERROR", "ABORTED"):
                raise TapQueryError(f"{self.name} async job {job_url} ended in {phase}")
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


def build_dr4_queries(config: Dict[str, Any], ra_min: float = 0.0, ra_max: float = 360.0) -> Dict[str, str]:
    """Construct pure-ADQL-2.0 Gaia DR4 queries verified against ARI/ESA TAP_SCHEMA."""
    p_min = 1000.0 / float(config.get("download_distance_max_pc", config["distance_max_pc"]))
    snr_min = float(config.get("parallax_snr_extended", 10.0))
    g_max = float(config["g_mag_max"])
    b_min = float(config["abs_b_min_deg"])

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
        f"AND (g.b > {b_min} OR g.b < -{b_min})"
    )

    nss_flag_queries = {
        "nss_two_body_orbit": (
            "SELECT n.source_id, n.solution_type, n.subtype, n.period, n.eccentricity, "
            "n.significance, n.gof, n.flags, n.parallax, n.parallax_error, "
            "n.pmra, n.pmra_error, n.pmdec, n.pmdec_error "
            "FROM gaiadr4.nss_two_body_orbit AS n "
            "JOIN gaiadr4.gaia_source AS g ON n.source_id = g.source_id "
            f"WHERE (g.parallax > {p_min} OR n.parallax > {p_min}) AND g.phot_g_mean_mag < {g_max}"
        ),
        "nss_multiple_orbits": (
            "SELECT n.source_id, n.solution_type, n.subtype, n.degree_of_trend, "
            "n.acceleration_ra, n.acceleration_dec, n.significance, n.gof, n.flags, "
            "n.parallax, n.parallax_error, n.pmra, n.pmra_error, n.pmdec, n.pmdec_error "
            "FROM gaiadr4.nss_multiple_orbits AS n "
            "JOIN gaiadr4.gaia_source AS g ON n.source_id = g.source_id "
            f"WHERE (g.parallax > {p_min} OR n.parallax > {p_min}) AND g.phot_g_mean_mag < {g_max}"
        ),
        "nss_non_linear_spectro": (
            "SELECT n.source_id, n.solution_type, n.subtype, n.degree_of_trend, n.gof, n.flags "
            "FROM gaiadr4.nss_non_linear_spectro AS n "
            "JOIN gaiadr4.gaia_source AS g ON n.source_id = g.source_id "
            f"WHERE g.parallax > {p_min} AND g.phot_g_mean_mag < {g_max}"
        ),
        "nss_resolved_pair": (
            "SELECT r.source_id, r.source_id_secondary, r.solution_type, "
            "r.separation, r.separation_au, r.flags "
            "FROM gaiadr4.nss_resolved_pair AS r "
            "JOIN gaiadr4.gaia_source AS g ON r.source_id = g.source_id "
            f"WHERE (g.parallax > {p_min} OR r.parallax > {p_min}) AND g.phot_g_mean_mag < {g_max}"
        ),
        "nss_multiplicity": (
            "SELECT m.source_id, m.number_of_pairs, m.related_sources "
            "FROM gaiadr4.nss_multiplicity AS m "
            "JOIN gaiadr4.gaia_source AS g ON m.source_id = g.source_id "
            f"WHERE g.parallax > {p_min} AND g.phot_g_mean_mag < {g_max}"
        ),
        "nss_vim_fl": (
            "SELECT v.source_id, v.solution_type, v.significance, v.gof, v.flags "
            "FROM gaiadr4.nss_vim_fl AS v "
            "JOIN gaiadr4.gaia_source AS g ON v.source_id = g.source_id "
            f"WHERE (g.parallax > {p_min} OR v.parallax > {p_min}) AND g.phot_g_mean_mag < {g_max}"
        ),
        "nss_two_body_orbit_supp": (
            "SELECT n.source_id, n.solution_type, n.subtype, n.period, n.eccentricity, "
            "n.significance, n.gof, n.flags "
            "FROM gaiadr4.nss_two_body_orbit_supp AS n "
            "JOIN gaiadr4.gaia_source AS g ON n.source_id = g.source_id "
            f"WHERE (g.parallax > {p_min} OR n.parallax > {p_min}) AND g.phot_g_mean_mag < {g_max}"
        ),
        "nss_multiple_orbits_supp": (
            "SELECT n.source_id, n.solution_type, n.subtype, n.degree_of_trend, "
            "n.acceleration_ra, n.acceleration_dec, n.significance, n.gof, n.flags "
            "FROM gaiadr4.nss_multiple_orbits_supp AS n "
            "JOIN gaiadr4.gaia_source AS g ON n.source_id = g.source_id "
            f"WHERE (g.parallax > {p_min} OR n.parallax > {p_min}) AND g.phot_g_mean_mag < {g_max}"
        ),
        "nss_resolved_pair_supp": (
            "SELECT r.source_id, r.source_id_secondary, r.solution_type, "
            "r.separation, r.separation_au, r.flags "
            "FROM gaiadr4.nss_resolved_pair_supp AS r "
            "JOIN gaiadr4.gaia_source AS g ON r.source_id = g.source_id "
            f"WHERE (g.parallax > {p_min} OR r.parallax > {p_min}) AND g.phot_g_mean_mag < {g_max}"
        ),
    }
    return {"gaia_source": gaia_source_adql, **nss_flag_queries}


def pull_dr4_solar_neighborhood(
    root: Path,
    out_dir: Path,
    config: Dict[str, Any],
    unblind_dr4: bool = False,
    ra_step_deg: float = 20.0,
) -> Path:
    """Pull Gaia DR4 Solar-neighborhood and NSS tables ONLY after FREEZE_LOCK verification."""
    lock_manifest = assert_dr4_unblinded(root, unblind_flag=unblind_dr4)
    out_dir.mkdir(parents=True, exist_ok=True)
    slices_dir = out_dir / "slices"
    slices_dir.mkdir(parents=True, exist_ok=True)

    ra_edges = [i * ra_step_deg for i in range(int(round(360.0 / ra_step_deg)) + 1)]
    slice_paths: List[Path] = []
    for idx in range(len(ra_edges) - 1):
        ra0, ra1 = ra_edges[idx], ra_edges[idx + 1]
        sp = slices_dir / f"dr4_ra_{int(ra0):03d}_{int(ra1):03d}.parquet"
        if sp.is_file():
            slice_paths.append(sp)
            continue
        adql = build_dr4_queries(config, ra0, ra1)["gaia_source"]
        df_slice = None
        last_err: Optional[Exception] = None
        for name, url in DR4_ENDPOINTS:
            client = TapClient(url, name=name, timeout_s=180.0, max_retries=3)
            try:
                df_slice = client.query_csv(adql, async_mode=(name == "ESA"))
                print(f"[DR4 gaia_source] RA [{ra0:.0f}, {ra1:.0f}): {len(df_slice):,} rows via {name}", flush=True)
                break
            except Exception as exc:
                last_err = exc
        if df_slice is None:
            raise TapQueryError(f"All DR4 TAP mirrors failed for RA [{ra0}, {ra1}): {last_err}")
        df_slice.to_parquet(sp, index=False)
        slice_paths.append(sp)

    merged = pd.concat([pd.read_parquet(p) for p in slice_paths], ignore_index=True)
    merged = merged.drop_duplicates(subset=["source_id"]).reset_index(drop=True)
    merged_path = out_dir / "dr4_sources_250pc.parquet"
    merged.to_parquet(merged_path, index=False)

    nss_queries = build_dr4_queries(config)
    nss_rows: Dict[str, int] = {}
    for tbl, adql in nss_queries.items():
        if tbl == "gaia_source":
            continue
        tp = out_dir / f"dr4_{tbl}.parquet"
        if tp.is_file():
            nss_rows[tbl] = int(len(pd.read_parquet(tp)))
            continue
        pulled = False
        last_nss_err: Optional[Exception] = None
        for name, url in DR4_ENDPOINTS:
            client = TapClient(url, name=name, timeout_s=180.0, max_retries=3)
            try:
                df_t = client.query_csv(adql, async_mode=(name == "ESA"))
                df_t.to_parquet(tp, index=False)
                nss_rows[tbl] = int(len(df_t))
                print(f"[DR4 {tbl}] {nss_rows[tbl]:,} rows via {name}", flush=True)
                pulled = True
                break
            except Exception as exc:
                last_nss_err = exc
                continue
        if not pulled:
            if tbl.endswith("_supp"):
                print(f"[DR4 {tbl}] skipped supplemental mirror errors: {last_nss_err}", flush=True)
            else:
                raise TapQueryError(f"All DR4 TAP mirrors failed for primary NSS table {tbl}: {last_nss_err}")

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
