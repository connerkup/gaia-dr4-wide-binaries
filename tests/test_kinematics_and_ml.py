"""Tests for coordinate transforms, mass-luminosity relations, and perspective correction."""
from __future__ import annotations

import numpy as np
import pandas as pd

from wb_gravity.catalog import (
    K_KMS_PER_MASYR_KPC,
    compute_relative_kinematics,
    estimate_masses,
    great_circle_sep_rad,
    icrs_to_galactic,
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
    res_corr = compute_relative_kinematics(df, apply_perspective=True)
    res_raw = compute_relative_kinematics(df, apply_perspective=False)

    assert np.all(res_corr["v_sky_kms"] < 1e-12)
    assert np.all(res_raw["v_sky_kms"] > 0.1)
