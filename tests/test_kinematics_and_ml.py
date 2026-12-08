"""Tests for coordinate transforms, mass-luminosity relations, and perspective correction."""
from __future__ import annotations

import numpy as np
import pandas as pd

from wb_gravity.catalog import (
    K_KMS_PER_MASYR_KPC,
    build_shifted_sky_background,
    compute_relative_kinematics,
    estimate_masses,
    find_wide_binaries,
    great_circle_sep_rad,
    icrs_to_galactic,
    summarize_dr3_to_dr4_longitudinal,
)


def test_icrs_to_galactic_north_pole_and_center() -> None:
    l_deg, b_deg = icrs_to_galactic(np.array([192.85948, 266.4051]), np.array([27.12825, -28.936175]))
    assert abs(b_deg[0] - 90.0) < 1e-4
    assert abs(b_deg[1]) < 1e-3
    assert l_deg[1] < 1e-2 or abs(l_deg[1] - 360.0) < 1e-2


def test_great_circle_sep_across_ra_seam() -> None:
    sep = great_circle_sep_rad(np.array([359.9]), np.array([0.0]), np.array([0.1]), np.array([0.0]))
    assert abs(np.rad2deg(sep[0]) - 0.2) < 1e-12


def test_mass_luminosity_anchors() -> None:
    m_pm, dmg = estimate_masses(np.array([4.67, 8.17]), np.array([0.82, 1.84]), method="pecaut_mamajek")
    assert abs(m_pm[0] - 1.00) < 0.02
    assert abs(m_pm[1] - 0.57) < 0.02
    assert np.all(np.abs(dmg) < 0.05)

    m_cubic, _ = estimate_masses(np.array([4.67, 8.17]), np.array([0.82, 1.84]), method="banik_cubic")
    assert abs(m_cubic[0] - 1.00) < 0.08
    assert abs(m_cubic[1] - 0.57) < 0.08


def test_perspective_correction_machine_null_at_seam_and_high_dec() -> None:
    """Two stars moving with identical 3D velocity at RA=0 seam and Dec=+85 deg yield v_sky == 0."""
    # Common 3D ICRS space velocity [km/s]
    v_3d = np.array([32.5, -48.2, 21.7])
    d_pc = 100.0
    plx_mas = 1000.0 / d_pc
    scale = (1.0 / plx_mas) * K_KMS_PER_MASYR_KPC

    # Pair 1 across RA=359.8 -> 0.2; Pair 2 at Dec=+85 deg, 0.5 deg apart
    coords = [
        (359.8, 12.0, 0.2, 12.2),
        (10.0, 85.0, 14.0, 85.2),
    ]
    rows = []
    for ra1, dec1, ra2, dec2 in coords:
        vals = {}
        for idx, (ra, dec) in enumerate([(ra1, dec1), (ra2, dec2)], start=1):
            a, d = np.deg2rad(ra), np.deg2rad(dec)
            r_hat = np.array([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])
            ea = np.array([-np.sin(a), np.cos(a), 0.0])
            ed = np.array([-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)])
            vals[f"ra_{idx}"] = ra
            vals[f"dec_{idx}"] = dec
            vals[f"parallax_{idx}"] = plx_mas
            vals[f"parallax_error_{idx}"] = 0.02
            vals[f"pmra_{idx}"] = float(v_3d @ ea) / scale
            vals[f"pmdec_{idx}"] = float(v_3d @ ed) / scale
            vals[f"pmra_error_{idx}"] = 0.02
            vals[f"pmdec_error_{idx}"] = 0.02
            vals[f"pmra_pmdec_corr_{idx}"] = 0.1
            vals[f"radial_velocity_{idx}"] = float(v_3d @ r_hat)
            vals[f"radial_velocity_error_{idx}"] = 0.15
            vals[f"phot_g_mean_mag_{idx}"] = 10.0
            vals[f"bp_rp_{idx}"] = 0.82
        rows.append(vals)

    df = pd.DataFrame(rows)
    res_corr = compute_relative_kinematics(df, apply_perspective=True, dual_rv_sigma_max_kms=0.30)
    res_raw = compute_relative_kinematics(df, apply_perspective=False, dual_rv_sigma_max_kms=0.30)

    assert np.all(res_corr["v_sky_kms"] < 1e-12)
    assert np.all(np.abs(res_corr["drv_kms"]) < 1e-12)
    assert np.all(res_raw["v_sky_kms"] > 0.1)


def _synth_pair_stars() -> tuple[pd.DataFrame, dict]:
    """Create 4 clean identical solar-type pairs at ~50 pc plus DR4 flags/NSS test IDs."""
    plx = 20.0  # 50 pc
    cfg = {
        "distance_max_pc": 200.0,
        "abs_b_min_deg": 15.0,
        "g_mag_max": 17.0,
        "r_sky_kau_range": [0.5, 30.0],
        "parallax_snr_min": 20.0,
        "ruwe_max": 1.2,
        "aen_max_mas": 1.0,
        "vis_periods_min": 8,
        "ipd_multi_peak_max": 2,
        "delta_mg_ms_max": 0.8,
        "bp_rp_excess_filter": True,
        "sigma_v_max_kms": 0.10,
        "sigma_v_over_vc_max": 0.06,
        "v_tilde_max_fit": 5.0,
        "dual_rv_sigma_max_kms": 0.30,
    }
    rows = []
    # Pair centers separated by > 10 deg on high Galactic latitude sky
    centers = [(190.0, 45.0), (205.0, 50.0), (220.0, 55.0), (235.0, 60.0)]
    for k, (ra0, dec0) in enumerate(centers):
        # 2000 AU at 50 pc = 40 arcsec = 0.01111 deg
        sep_deg = (2000.0 / 50.0) / 3600.0
        for s_off, sid_off, dpm in ((0.0, 1, 0.0), (sep_deg / np.cos(np.deg2rad(dec0)), 2, 0.15)):
            rows.append(
                {
                    "source_id": 1000 * (k + 1) + sid_off,
                    "ra": ra0 + s_off,
                    "dec": dec0,
                    "ra_error": 0.02,
                    "dec_error": 0.02,
                    "parallax": plx,
                    "parallax_error": 0.02,
                    "parallax_over_error": 1000.0,
                    "pmra": 10.0 + dpm,
                    "pmra_error": 0.02,
                    "pmdec": -5.0,
                    "pmdec_error": 0.02,
                    "pmra_pmdec_corr": 0.0,
                    "phot_g_mean_mag": 8.17,
                    "phot_bp_mean_mag": 8.6,
                    "phot_rp_mean_mag": 7.78,
                    "bp_rp": 0.82,
                    "phot_bp_rp_excess_factor": 1.18,
                    "ruwe": 1.0,
                    "astrometric_excess_noise": 0.0,
                    "ipd_frac_multi_peak": 0,
                    "radial_velocity": -12.0,
                    "radial_velocity_error": 0.15,
                    "visibility_periods_used": 16,
                    "unreliable_astrometry": (k == 3 and sid_off == 2),
                    "blended": False,
                    "rv_assumed_sb2": False,
                    "tentative_parallax_bias": -0.0604,
                }
            )
    return pd.DataFrame(rows), cfg


def test_dr4_partner_aware_nss_veto_and_longitudinal_audit() -> None:
    stars, cfg = _synth_pair_stars()
    # Pair 1 (1001,1002): mutual link in resolved_pair -> KEEP (binary, not triple)
    # Pair 2 (2001,2002): internal companion on 2001 -> VETO
    # Pair 3 (3001,3002): 3001 linked to third star 9999 -> VETO
    # Pair 4 (4001,4002): unreliable_astrometry=True on 4002 -> VETO
    vetoes = {
        "internal_ids": {2001},
        "resolved_links": {1001: {1002}, 1002: {1001}, 3001: {3002, 9999}},
        "multiplicity_links": {},
    }
    clean, cf = find_wide_binaries(stars, cfg, dr4_nss_vetoes=vetoes, apply_dr4_source_flags=True)
    assert len(clean) == 1
    assert int(clean["source_id_1"].iloc[0]) == 1001
    assert cf["after_dr4_source_flags"] == 3
    assert cf["after_dr4_nss_internal"] == 2
    assert cf["after_dr4_nss_partner_triple"] == 1

    # Longitudinal DR3 -> DR4 cross-match across all 4 pairs treated as DR3 "clean" input
    dr3_all, _ = find_wide_binaries(stars, cfg, dr4_nss_vetoes=None, apply_dr4_source_flags=False)
    summary, matched = summarize_dr3_to_dr4_longitudinal(dr3_all, stars, vetoes, cfg)
    assert summary["n_matched_in_dr4"] == 4
    assert matched["flagged_any"].sum() == 3
    assert summary["strata"][0]["n_surviving_clean"] == 1


def test_shifted_sky_background_at_low_dec_and_isolation() -> None:
    """Verify RA-shifted chance pairs are recovered at Dec=0 and vetoed by close third companions."""
    _, cfg = _synth_pair_stars()
    cfg["abs_b_min_deg"] = 0.0  # Dec=0, RA=180 is b=+60 anyway, ensure no latitude interference
    base = {
        "ra_error": 0.02,
        "dec_error": 0.02,
        "parallax": 10.0,
        "parallax_error": 0.02,
        "parallax_over_error": 500.0,
        "pmra": 20.0,
        "pmra_error": 0.02,
        "pmdec": -10.0,
        "pmdec_error": 0.02,
        "pmra_pmdec_corr": 0.0,
        "phot_g_mean_mag": 9.67,  # d=100 pc -> M_G = 4.67 (solar twin)
        "phot_bp_mean_mag": 10.08,
        "phot_rp_mean_mag": 9.26,
        "bp_rp": 0.82,
        "phot_bp_rp_excess_factor": 1.18,
        "ruwe": 1.0,
        "astrometric_excess_noise": 0.0,
        "ipd_frac_multi_peak": 0,
        "radial_velocity": np.nan,
        "radial_velocity_error": np.nan,
        "visibility_periods_used": 16,
    }
    star1 = {**base, "source_id": 9001, "ra": 180.0, "dec": 0.0}
    star2 = {**base, "source_id": 9002, "ra": 180.0 + 1.5 + 15.0 / 3600.0, "dec": 0.0}
    df_two = pd.DataFrame([star1, star2])

    bg = build_shifted_sky_background(df_two, cfg, shifts_deg=(1.5,), dr4_nss_vetoes=None, apply_dr4_source_flags=False)
    assert len(bg) == 1
    assert abs(float(bg["theta_arcsec"].iloc[0]) - 15.0) < 0.1
    assert abs(float(bg["r_sky_kau"].iloc[0]) - 1.5) < 0.02

    # Add a third star 3.0 arcsec from star2 -> should veto the shifted-sky pair via isolation
    star3 = {**base, "source_id": 9003, "ra": star2["ra"], "dec": 3.0 / 3600.0}
    df_three = pd.DataFrame([star1, star2, star3])
    bg_iso = build_shifted_sky_background(df_three, cfg, shifts_deg=(1.5,), dr4_nss_vetoes=None, apply_dr4_source_flags=False)
    assert len(bg_iso) == 0
