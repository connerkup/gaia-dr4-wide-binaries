"""QUMOND/AQUAL gravity models, axisymmetric multipole solver, and orbit templates."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import brentq
from scipy.special import eval_legendre

from wb_gravity.catalog import AU_M, G_SI, MSUN_KG

NuFunc = Callable[[np.ndarray], np.ndarray]
E_MAX: float = 0.98
DEFAULT_A_SLOPE: float = -1.6


def sample_semi_major_axis(
    rng: np.random.Generator, n: int, a_min: float, a_max: float, slope: float = DEFAULT_A_SLOPE
) -> np.ndarray:
    """Draw semi-major axes from dN/da ~ a^slope (slope=-1.6 matches Gaia wide-binary separations)."""
    u = rng.uniform(0.0, 1.0, size=n)
    if abs(slope + 1.0) < 1e-6:
        return np.exp(math.log(a_min) + u * (math.log(a_max) - math.log(a_min)))
    p = slope + 1.0
    return (a_min**p + u * (a_max**p - a_min**p)) ** (1.0 / p)


def nu_newton(x: np.ndarray | float) -> np.ndarray | float:
    return np.ones_like(x, dtype=float) if isinstance(x, np.ndarray) else 1.0


def nu_simple(x: np.ndarray | float) -> np.ndarray | float:
    xx = np.maximum(x, 1e-30)
    return 0.5 + np.sqrt(0.25 + 1.0 / xx)


def nu_mls(x: np.ndarray | float) -> np.ndarray | float:
    sx = np.sqrt(np.maximum(x, 1e-30))
    return np.where(sx < 1e-6, 1.0 / sx, 1.0 / (1.0 - np.exp(-sx))) if isinstance(sx, np.ndarray) else (
        1.0 / sx if sx < 1e-6 else 1.0 / (1.0 - math.exp(-sx))
    )


def nu_qumond_fast(x: np.ndarray | float) -> np.ndarray | float:
    xx = np.maximum(x, 1e-30)
    return np.sqrt(xx * xx + xx / (xx + 1.0)) / xx


def nu_standard(x: np.ndarray | float) -> np.ndarray | float:
    """Standard n=2 MOND interpolating function matching mu(y) = y / sqrt(1 + y^2)."""
    xx = np.maximum(x, 1e-30)
    return np.sqrt(0.5 + np.sqrt(0.25 + 1.0 / (xx * xx)))


NU_REGISTRY: Dict[str, NuFunc] = {
    "newton": nu_newton,
    "mond_simple": nu_simple,
    "mond_mls": nu_mls,
    "mond_standard": nu_standard,
    "qumond_fast": nu_qumond_fast,
}


def solve_newtonian_external_field(nu: NuFunc, a_scale: float, g_e: float) -> float:
    """Solve g_{N,e} * nu(g_{N,e} / a) = g_e (Banik et al. 2024 eq. 14)."""
    return float(
        brentq(
            lambda gn: float(gn * nu(gn / a_scale) - g_e),
            g_e * 1e-6,
            g_e * 10.0,
            xtol=1e-30,
            rtol=1e-14,
        )
    )


def _dlnnu_dlnx(nu: NuFunc, x: float, h: float = 1e-6) -> float:
    return float(
        (math.log(float(nu(x * (1.0 + h)))) - math.log(float(nu(x * (1.0 - h)))))
        / (math.log(1.0 + h) - math.log(1.0 - h))
    )


def analytic_asymptotes(nu: NuFunc, a_scale: float, g_ne: float) -> Dict[str, float]:
    """Compute QUMOND and AQUAL deep-EFE asymptotic boosts (Banik et al. 2024 eqs. 37-38)."""
    x = g_ne / a_scale
    nu_e = float(nu(x))
    k_e = _dlnnu_dlnx(nu, x)
    l_e = 1.0 / (1.0 + k_e) - 1.0 if abs(1.0 + k_e) > 1e-12 else 0.0
    mu_e = 1.0 / nu_e
    eta_q = nu_e * (1.0 + k_e / 3.0)
    eta_a = math.atan(math.sqrt(l_e)) / (mu_e * math.sqrt(l_e)) if l_e > 1e-12 else nu_e
    return {
        "x_ne": x,
        "nu_e": nu_e,
        "k_e": k_e,
        "l_e": l_e,
        "eta_inf_qumond": eta_q,
        "eta_inf_aqual": eta_a,
        "v_boost_qumond": math.sqrt(eta_q),
        "v_boost_aqual": math.sqrt(eta_a),
    }


def algebraic_eta_of_g(nu: NuFunc, a_scale: float, g_ne: float, g_int: float, n_angles: int = 2001) -> float:
    """Orientation-averaged radial boost eta(g_int) under algebraic QUMOND."""
    c = np.linspace(-1.0, 1.0, n_angles)
    n = np.stack([np.sqrt(np.clip(1.0 - c * c, 0.0, None)), c])
    e = np.array([0.0, 1.0])[:, None]
    tot = -g_int * n + g_ne * e
    g = nu(np.linalg.norm(tot, axis=0) / a_scale) * tot - float(nu(g_ne / a_scale)) * g_ne * e
    return float((-(g * n).sum(axis=0)).mean() / g_int)


def _w_field(nu: NuFunc, xe: float, x: np.ndarray, y: np.ndarray, z: np.ndarray):
    s = np.sqrt(x * x + y * y + z * z)
    gx, gy, gz = -x / s**3, -y / s**3, -z / s**3 + xe
    n = nu(np.sqrt(gx * gx + gy * gy + gz * gz)) - 1.0
    nue = float(nu(xe)) - 1.0
    return n * gx, n * gy, n * gz - nue * xe


def _phantom_density(nu: NuFunc, xe: float, s: np.ndarray, mu: np.ndarray, h_rel: float = 1e-4) -> np.ndarray:
    x, z = s * np.sqrt(np.clip(1.0 - mu * mu, 0.0, None)), s * mu
    y = np.zeros_like(x)
    h = h_rel * s
    return (
        (_w_field(nu, xe, x + h, y, z)[0] - _w_field(nu, xe, x - h, y, z)[0])
        + (_w_field(nu, xe, x, y + h, z)[1] - _w_field(nu, xe, x, y - h, z)[1])
        + (_w_field(nu, xe, x, y, z + h)[2] - _w_field(nu, xe, x, y, z - h)[2])
    ) / (2.0 * h)


class QumondAxisymmetricField:
    """Full curl-free multipole QUMOND potential and force field around a point mass."""

    def __init__(
        self,
        nu: NuFunc,
        a_scale: float,
        g_ne: float,
        s_min: float = 1e-3,
        s_max: float = 1e3,
        n_s: int = 240,
        n_mu_gauss: int = 64,
        l_max: int = 12,
        phantom_scale: float = 1.0,
    ) -> None:
        self.nu = nu
        self.a_scale = float(a_scale)
        self.g_ne = float(g_ne)
        self.xe = float(g_ne / a_scale)
        self.s_min = s_min
        self.s_max = s_max
        self.phantom_scale = float(phantom_scale)
        self._is_newton = (nu is nu_newton) or (abs(self.phantom_scale) < 1e-12)

        s = np.logspace(math.log10(s_min), math.log10(s_max), n_s)
        mu_reg = np.linspace(-1.0, 1.0, 121)

        if self._is_newton:
            gr_ph = np.zeros((n_s, len(mu_reg)), dtype=float)
            gt_ph = np.zeros((n_s, len(mu_reg)), dtype=float)
            psi_grid = np.zeros((n_s, len(mu_reg)), dtype=float)
            self.eta_inf_qumond = 1.0
        else:
            mu_g, w_mu = leggauss(n_mu_gauss)
            ss, mm = np.meshgrid(s, mu_g, indexing="ij")
            rho = _phantom_density(nu, self.xe, ss, mm)

            ls = np.arange(l_max + 1)
            p_g = np.array([eval_legendre(int(ell), mu_g) for ell in ls])
            rho_l = (2.0 * ls[:, None] + 1.0) / 2.0 * (p_g @ (rho * w_mu).T)

            d = math.log(s[1] / s[0])
            q = s[0] / s[1]
            qin = q ** (ls + 1.0)
            qout = q ** ls.astype(float)
            r2 = rho_l * (s**2)
            a_in = np.zeros_like(r2)
            a_out = np.zeros_like(r2)
            for i in range(1, n_s):
                a_in[:, i] = qin * a_in[:, i - 1] + 0.5 * d * (r2[:, i - 1] * qin + r2[:, i])
            for i in range(n_s - 2, -1, -1):
                a_out[:, i] = qout * a_out[:, i + 1] + 0.5 * d * (r2[:, i] + r2[:, i + 1] * qout)

            c = (-1.0 / (2.0 * ls + 1.0))[:, None]
            psi_l = c * (a_in + a_out)
            dpsi_l = (c / s) * (-(ls[:, None] + 1.0) * a_in + ls[:, None] * a_out)

            p_reg = np.array([eval_legendre(int(ell), mu_reg) for ell in ls])
            dp_dtheta = np.zeros_like(p_reg)
            sin_reg = np.sqrt(np.clip(1.0 - mu_reg**2, 0.0, None))
            for ell in range(1, l_max + 1):
                mask = sin_reg > 1e-8
                dp_dtheta[ell, mask] = (
                    -ell / sin_reg[mask] * (p_reg[ell - 1, mask] - mu_reg[mask] * p_reg[ell, mask])
                )

            gr_ph = self.phantom_scale * (dpsi_l.T @ p_reg)
            gt_ph = self.phantom_scale * ((psi_l / s[None, :]).T @ dp_dtheta)
            psi_grid = self.phantom_scale * (psi_l.T @ p_reg)
            asy = analytic_asymptotes(nu, a_scale, g_ne)
            self.eta_inf_qumond = 1.0 + self.phantom_scale * (asy["eta_inf_qumond"] - 1.0)

        gr_tot = -1.0 / (s[:, None] ** 2) + gr_ph
        phi_tot = -1.0 / s[:, None] - psi_grid

        lns = np.log(s)
        self.s = s
        self.lns = lns
        self.lns_min = float(lns[0])
        self.dlns = float(lns[1] - lns[0])
        self.mu_reg = mu_reg
        self.dmu = float(mu_reg[1] - mu_reg[0])
        self._s2gr_grid = np.ascontiguousarray((s[:, None] ** 2) * gr_tot)
        self._s2gt_grid = np.ascontiguousarray((s[:, None] ** 2) * gt_ph)
        self._sphi_grid = np.ascontiguousarray(s[:, None] * phi_tot)
        self._spline_gr = RectBivariateSpline(lns, mu_reg, gr_tot, kx=3, ky=3)
        self._spline_gt = RectBivariateSpline(lns, mu_reg, gt_ph, kx=3, ky=3)
        self._spline_phi = RectBivariateSpline(lns, mu_reg, phi_tot, kx=3, ky=3)

    def _interp_uniform(self, grid: np.ndarray, lns_val: np.ndarray, mu_val: np.ndarray) -> np.ndarray:
        """Fast vectorized bilinear interpolation on the uniform (lns, mu_reg) grid."""
        u = np.clip((lns_val - self.lns_min) / self.dlns, 0.0, len(self.lns) - 1.000001)
        v = np.clip((mu_val + 1.0) / self.dmu, 0.0, len(self.mu_reg) - 1.000001)
        i = u.astype(np.intp)
        j = v.astype(np.intp)
        du = u - i
        dv = v - j
        return (
            (1.0 - du) * (1.0 - dv) * grid[i, j]
            + du * (1.0 - dv) * grid[i + 1, j]
            + (1.0 - du) * dv * grid[i, j + 1]
            + du * dv * grid[i + 1, j + 1]
        )

    def potential(self, r: np.ndarray, mu: np.ndarray) -> np.ndarray:
        """Total internal potential Phi_int(r, mu) in units G*M=1, r_M=1."""
        r_safe = np.maximum(r, 1e-7)
        if self._is_newton:
            return -1.0 / r_safe
        r_clip = np.clip(r_safe, self.s_min, self.s_max)
        mu_clip = np.clip(mu, -1.0, 1.0)
        phi = np.array(self._spline_phi.ev(np.log(r_clip), mu_clip), dtype=float, copy=True)
        if np.any(r_safe < self.s_min):
            m_in = r_safe < self.s_min
            phi[m_in] -= 1.0 / r_safe[m_in] - 1.0 / self.s_min
        if np.any(r_safe > self.s_max):
            m_out = r_safe > self.s_max
            phi[m_out] -= self.eta_inf_qumond * (1.0 / r_safe[m_out] - 1.0 / self.s_max)
        return phi

    def accel_cartesian(self, pos: np.ndarray) -> np.ndarray:
        """Compute 3D acceleration vector (N, 3) for positions (N, 3) in r_M=1 units."""
        r = np.linalg.norm(pos, axis=-1)
        r_safe = np.maximum(r, 1e-7)
        if self._is_newton:
            return -pos / (r_safe[:, None] ** 3)
        mu = np.clip(pos[..., 2] / r_safe, -1.0, 1.0)
        lns = np.log(np.clip(r_safe, self.s_min, self.s_max))

        r2_inv = 1.0 / (r_safe**2)
        gr = self._interp_uniform(self._s2gr_grid, lns, mu) * r2_inv
        gt = self._interp_uniform(self._s2gt_grid, lns, mu) * r2_inv

        # Outside grid inner boundary (Newtonian core) or outer boundary (asymptotic EFE)
        if np.any(r < self.s_min):
            m_in = r < self.s_min
            gr[m_in] = -1.0 / (r_safe[m_in] ** 2)
            gt[m_in] = 0.0
        if np.any(r > self.s_max):
            m_out = r > self.s_max
            gr[m_out] = -self.eta_inf_qumond / (r_safe[m_out] ** 2)
            gt[m_out] = 0.0

        # Convert (g_r, g_theta) to Cartesian:
        # r_hat = pos / r, theta_hat = (mu * r_hat - z_hat) / sin(theta)
        r_hat = pos / r_safe[:, None]
        rho_xy = np.hypot(pos[..., 0], pos[..., 1])
        sin_t = rho_xy / r_safe
        theta_hat = np.zeros_like(pos)
        nz = sin_t > 1e-8
        theta_hat[nz, 0] = (mu[nz] * r_hat[nz, 0]) / sin_t[nz]
        theta_hat[nz, 1] = (mu[nz] * r_hat[nz, 1]) / sin_t[nz]
        theta_hat[nz, 2] = (mu[nz] * r_hat[nz, 2] - 1.0) / sin_t[nz]

        return gr[:, None] * r_hat + gt[:, None] * theta_hat


def solve_kepler_mean_anomaly(mean_anom: np.ndarray, ecc: np.ndarray, n_iter: int = 10) -> np.ndarray:
    """Solve E - e sin(E) = M via vectorized Newton-Raphson."""
    E = mean_anom + ecc * np.sin(mean_anom)
    for _ in range(n_iter):
        f = E - ecc * np.sin(E) - mean_anom
        fp = 1.0 - ecc * np.cos(E)
        E = E - f / np.maximum(fp, 1e-8)
    return E


def _random_rotation_matrices(rng: np.random.Generator, n: int) -> np.ndarray:
    """Generate (n, 3, 3) isotropic 3D rotation matrices."""
    omega = rng.uniform(0.0, 2.0 * np.pi, size=n)
    cos_i = rng.uniform(-1.0, 1.0, size=n)
    sin_i = np.sqrt(np.clip(1.0 - cos_i**2, 0.0, None))
    big_om = rng.uniform(0.0, 2.0 * np.pi, size=n)

    co, so = np.cos(omega), np.sin(omega)
    cO, sO = np.cos(big_om), np.sin(big_om)

    R = np.empty((n, 3, 3), dtype=float)
    R[:, 0, 0] = cO * co - sO * so * cos_i
    R[:, 0, 1] = -cO * so - sO * co * cos_i
    R[:, 0, 2] = sO * sin_i
    R[:, 1, 0] = sO * co + cO * so * cos_i
    R[:, 1, 1] = -sO * so + cO * co * cos_i
    R[:, 1, 2] = -cO * sin_i
    R[:, 2, 0] = so * sin_i
    R[:, 2, 1] = co * sin_i
    R[:, 2, 2] = cos_i
    return R


def sample_newtonian_orbits(
    n_orbits: int,
    gamma_e: float | np.ndarray,
    r_sky_edges_kau: np.ndarray,
    v_tilde_edges: np.ndarray,
    rng: np.random.Generator,
    m_tot_msun: float = 1.5,
    a_au_bounds: Tuple[float, float] = (150.0, 120000.0),
    a_slope: float = DEFAULT_A_SLOPE,
) -> np.ndarray:
    """Generate 2D (r_sky, v_tilde) probability density grid for Newtonian Keplerian orbits.

    If ``gamma_e`` is a 1D array of eccentricity indices, evaluates a single common-random-number
    (CRN) orbit ensemble in bounded-memory chunks and importance-reweights to every ``gamma_e``.
    """
    _ = m_tot_msun
    multi_gamma = isinstance(gamma_e, np.ndarray)
    n_r = len(r_sky_edges_kau) - 1
    n_v = len(v_tilde_edges) - 1
    if multi_gamma:
        hists = np.zeros((len(gamma_e), n_r, n_v), dtype=float)
    else:
        hist = np.zeros((n_r, n_v), dtype=float)

    chunk_size = 500_000
    remaining = int(n_orbits)
    while remaining > 0:
        k = min(chunk_size, remaining)
        remaining -= k
        if multi_gamma:
            ecc = rng.uniform(0.0, E_MAX, size=k)
        else:
            u_e = rng.uniform(0.0, 1.0, size=k)
            ecc = E_MAX * (u_e ** (1.0 / (1.0 + float(gamma_e))))
        # Draw log-uniformly in a_au for dense outer-bin coverage, then reweight to dN/da ~ a^a_slope
        a_au = np.exp(rng.uniform(math.log(a_au_bounds[0]), math.log(a_au_bounds[1]), size=k))
        w_a = (a_au / a_au_bounds[0]) ** (a_slope + 1.0)
        mean_anom = rng.uniform(0.0, 2.0 * np.pi, size=k)
        E = solve_kepler_mean_anomaly(mean_anom, ecc)

        cos_e, sin_e = np.cos(E), np.sin(E)
        r_rel = 1.0 - ecc * cos_e
        sq1e = np.sqrt(1.0 - ecc**2)

        # Dimensionless units G*M = 1, a = 1 -> scale velocity by 1/sqrt(a)
        pos_orb = np.stack([cos_e - ecc, sq1e * sin_e, np.zeros_like(E)], axis=-1) * a_au[:, None]
        vel_orb = (
            np.stack([-sin_e, sq1e * cos_e, np.zeros_like(E)], axis=-1)
            / (r_rel[:, None] * np.sqrt(a_au)[:, None])
        )

        R = _random_rotation_matrices(rng, k)
        pos_3d = np.einsum("nij,nj->ni", R, pos_orb)
        vel_3d = np.einsum("nij,nj->ni", R, vel_orb)

        r_sky_kau = np.hypot(pos_3d[:, 0], pos_3d[:, 1]) / 1000.0
        v_sky = np.hypot(vel_3d[:, 0], vel_3d[:, 1])
        v_tilde = v_sky * np.sqrt(r_sky_kau * 1000.0)

        if multi_gamma:
            for gi, ge in enumerate(gamma_e):
                w = w_a * (1.0 + float(ge)) * ((np.maximum(ecc, 1e-4) / E_MAX) ** float(ge))
                h, _, _ = np.histogram2d(r_sky_kau, v_tilde, bins=[r_sky_edges_kau, v_tilde_edges], weights=w)
                hists[gi] += h
        else:
            h, _, _ = np.histogram2d(r_sky_kau, v_tilde, bins=[r_sky_edges_kau, v_tilde_edges], weights=w_a)
            hist += h

    if multi_gamma:
        for gi in range(len(gamma_e)):
            row_sums = hists[gi].sum(axis=1, keepdims=True)
            hists[gi] = np.divide(hists[gi], np.maximum(row_sums, 1e-12))
        return hists
    row_sums = hist.sum(axis=1, keepdims=True)
    return np.divide(hist, np.maximum(row_sums, 1e-12))


def integrate_qumond_orbits(
    field: QumondAxisymmetricField,
    a_scale_m_s2: float,
    n_orbits: int,
    gamma_e: float | np.ndarray,
    r_sky_edges_kau: np.ndarray,
    v_tilde_edges: np.ndarray,
    rng: np.random.Generator,
    m_tot_msun: float | str = "empirical",
    a_au_bounds: Tuple[float, float] = (150.0, 120000.0),
    ic_mode: str = "IC_GEOMETRY",
    n_steps: int = 300,
    n_snapshots: int = 24,
    a_slope: float = DEFAULT_A_SLOPE,
    chunk_size: int = 50_000,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Integrate 3D orbits in full QUMOND multipole field via symplectic Velocity Verlet.

    If ``gamma_e`` is a 1D array of eccentricity indices, integrates a single uniform-eccentricity
    ensemble and importance-reweights to produce templates for every ``gamma_e`` in one pass.
    Supports chunked execution to keep memory bounded for large ``n_orbits`` ensembles.
    """
    multi_gamma = isinstance(gamma_e, np.ndarray)
    e_max = E_MAX
    n_r = len(r_sky_edges_kau) - 1
    n_v = len(v_tilde_edges) - 1
    if multi_gamma:
        hists_total = np.zeros((len(gamma_e), n_r, n_v), dtype=float)
    else:
        hist_total = np.zeros((n_r, n_v), dtype=float)

    def _energy(p: np.ndarray, v: np.ndarray) -> np.ndarray:
        rr = np.linalg.norm(p, axis=-1)
        mu = np.clip(p[:, 2] / np.maximum(rr, 1e-7), -1.0, 1.0)
        return 0.5 * np.sum(v * v, axis=-1) + field.potential(rr, mu)

    snap_steps = set(np.linspace(n_steps // 5, n_steps, n_snapshots, dtype=int).tolist())
    nonfinite_total = 0
    rel_err_chunks: List[np.ndarray] = []
    r_m_au_med = float("nan")

    remaining = int(n_orbits)
    while remaining > 0:
        k = min(int(chunk_size), remaining)
        remaining -= k

        if multi_gamma:
            ecc = rng.uniform(0.0, e_max, size=k)
        else:
            u_e = rng.uniform(0.0, 1.0, size=k)
            ecc = e_max * (u_e ** (1.0 / (1.0 + float(gamma_e))))

        a_au = np.exp(rng.uniform(math.log(a_au_bounds[0]), math.log(a_au_bounds[1]), size=k))
        w_a_base = (a_au / a_au_bounds[0]) ** (a_slope + 1.0)

        if isinstance(m_tot_msun, str):
            if m_tot_msun != "empirical":
                raise ValueError(f"Unknown m_tot_msun mode: {m_tot_msun}")
            m_arr = np.clip(rng.lognormal(mean=math.log(1.13), sigma=0.35, size=k), 0.35, 3.2)
            r_m_au = np.sqrt(G_SI * (m_arr * MSUN_KG) / a_scale_m_s2) / AU_M
            r_m_au_med = float(np.median(r_m_au))
        else:
            r_m_au = math.sqrt(G_SI * (float(m_tot_msun) * MSUN_KG) / a_scale_m_s2) / AU_M
            r_m_au_med = float(r_m_au)

        a_dim = a_au / r_m_au

        if ic_mode == "IC_GEOMETRY":
            mean_anom = rng.uniform(0.0, 2.0 * np.pi, size=k)
            E = solve_kepler_mean_anomaly(mean_anom, ecc)
            cos_e, sin_e = np.cos(E), np.sin(E)
            r_rel = 1.0 - ecc * cos_e
            sq1e = np.sqrt(1.0 - ecc**2)
            pos_orb = np.stack([cos_e - ecc, sq1e * sin_e, np.zeros_like(E)], axis=-1) * a_dim[:, None]
            vel_orb = np.stack([-sin_e, sq1e * cos_e, np.zeros_like(E)], axis=-1) / (
                r_rel[:, None] * np.sqrt(a_dim)[:, None]
            )
        elif ic_mode == "IC_SEPARATION_A":
            pos_orb = np.stack([a_dim, np.zeros(k), np.zeros(k)], axis=-1)
            v_circ = 1.0 / np.sqrt(a_dim)
            sgn = rng.choice([-1.0, 1.0], size=k)
            vel_orb = np.stack([sgn * ecc * v_circ, np.sqrt(1.0 - ecc**2) * v_circ, np.zeros(k)], axis=-1)
        else:
            raise ValueError(f"Unknown ic_mode: {ic_mode}")

        R = _random_rotation_matrices(rng, k)
        pos = np.einsum("nij,nj->ni", R, pos_orb)
        vel = np.einsum("nij,nj->ni", R, vel_orb)

        r0 = np.linalg.norm(pos, axis=-1)
        a0_vec = field.accel_cartesian(pos)
        eta_loc = np.clip(-np.einsum("ni,ni->n", a0_vec, pos) * r0, 1.0, 3.0)
        vel *= np.sqrt(eta_loc)[:, None]

        t_total = 2.0 * (2.0 * np.pi * (a_dim**1.5) / np.sqrt(eta_loc))
        dt_macro = t_total / n_steps

        e_init = _energy(pos, vel)
        all_r_sky: List[np.ndarray] = []
        all_vt: List[np.ndarray] = []
        all_ecc: List[np.ndarray] = []
        all_wa: List[np.ndarray] = []
        acc = field.accel_cartesian(pos)

        for step in range(1, n_steps + 1):
            r_cur = np.linalg.norm(pos, axis=-1)
            dt_safe = 0.04 * (np.maximum(r_cur, 1e-4) ** 1.5)
            m1 = dt_macro <= dt_safe
            if np.any(m1):
                dt1 = dt_macro[m1, None]
                vel[m1] += 0.5 * dt1 * acc[m1]
                pos[m1] += dt1 * vel[m1]
                acc[m1] = field.accel_cartesian(pos[m1])
                vel[m1] += 0.5 * dt1 * acc[m1]

            idx_hard = np.where(~m1)[0]
            if len(idx_hard) > 0:
                t_rem = dt_macro[idx_hard].copy()
                dt_orig = dt_macro[idx_hard]
                p_h = pos[idx_hard].copy()
                v_h = vel[idx_hard].copy()
                a_h = acc[idx_hard].copy()
                iters = 0
                while len(idx_hard) > 0 and iters < 400:
                    iters += 1
                    rh = np.linalg.norm(p_h, axis=-1)
                    dth = np.minimum(t_rem, 0.03 * (np.maximum(rh, 1e-4) ** 1.5))
                    v_h += 0.5 * dth[:, None] * a_h
                    p_h += dth[:, None] * v_h
                    a_h = field.accel_cartesian(p_h)
                    v_h += 0.5 * dth[:, None] * a_h
                    t_rem -= dth
                    done = t_rem <= 1e-12 * dt_orig
                    if np.any(done):
                        pos[idx_hard[done]] = p_h[done]
                        vel[idx_hard[done]] = v_h[done]
                        acc[idx_hard[done]] = a_h[done]
                        keep = ~done
                        idx_hard = idx_hard[keep]
                        t_rem = t_rem[keep]
                        dt_orig = dt_orig[keep]
                        p_h = p_h[keep]
                        v_h = v_h[keep]
                        a_h = a_h[keep]
                if len(idx_hard) > 0:
                    pos[idx_hard] = p_h
                    vel[idx_hard] = v_h
                    acc[idx_hard] = a_h

            if step in snap_steps:
                r_sky_dim = np.hypot(pos[:, 0], pos[:, 1])
                v_sky_dim = np.hypot(vel[:, 0], vel[:, 1])
                all_r_sky.append(r_sky_dim * r_m_au / 1000.0)
                all_vt.append(v_sky_dim * np.sqrt(np.maximum(r_sky_dim, 1e-12)))
                all_ecc.append(ecc)
                all_wa.append(w_a_base)

        e_final = _energy(pos, vel)
        nonfinite_total += int((~np.isfinite(pos).all(axis=-1) | ~np.isfinite(vel).all(axis=-1)).sum())
        rel_err_chunks.append(np.abs(e_final - e_init) / np.maximum(np.abs(e_init), 1e-9))

        r_sky_cat = np.concatenate(all_r_sky)
        vt_cat = np.concatenate(all_vt)
        ecc_cat = np.concatenate(all_ecc)
        wa_cat = np.concatenate(all_wa)
        finite_mask = np.isfinite(r_sky_cat) & np.isfinite(vt_cat)
        r_f, vt_f, e_f, wa_f = r_sky_cat[finite_mask], vt_cat[finite_mask], ecc_cat[finite_mask], wa_cat[finite_mask]

        if multi_gamma:
            for gi, ge in enumerate(gamma_e):
                w = wa_f * (1.0 + float(ge)) * ((np.maximum(e_f, 1e-4) / e_max) ** float(ge))
                hist, _, _ = np.histogram2d(r_f, vt_f, bins=[r_sky_edges_kau, v_tilde_edges], weights=w)
                hists_total[gi] += hist
        else:
            hist, _, _ = np.histogram2d(r_f, vt_f, bins=[r_sky_edges_kau, v_tilde_edges], weights=wa_f)
            hist_total += hist

    if multi_gamma:
        pdfs = np.zeros_like(hists_total)
        for gi in range(len(gamma_e)):
            pdfs[gi] = np.divide(hists_total[gi], np.maximum(hists_total[gi].sum(axis=1, keepdims=True), 1e-12))
        pdf_out = pdfs
    else:
        pdf_out = np.divide(hist_total, np.maximum(hist_total.sum(axis=1, keepdims=True), 1e-12))

    rel_err_all = np.concatenate(rel_err_chunks)
    diag = {
        "n_orbits": int(n_orbits),
        "n_nonfinite": int(nonfinite_total),
        "median_rel_energy_drift": float(np.nanmedian(rel_err_all)),
        "p95_rel_energy_drift": float(np.nanpercentile(rel_err_all, 95)),
        "r_m_au": r_m_au_med,
    }
    return pdf_out, diag


def build_template_bank(
    config: Dict[str, Any],
    cache_path: Optional[Path] = None,
    n_newton: int = 1_500_000,
    n_qumond: int = 200_000,
    ic_mode: str = "IC_GEOMETRY",
    efe_factor: float = 1.0,
    models_to_build: Optional[Tuple[str, ...]] = None,
) -> Dict[str, Any]:
    """Build or load precomputed 2D (r_sky, v_tilde) CRN orbit templates across gamma_e and models."""
    if cache_path is not None and cache_path.is_file():
        data = np.load(cache_path, allow_pickle=False)
        return {k: data[k] for k in data.files}

    r_edges = np.asarray(config["r_sky_fit_edges_kau"], dtype=float)
    vt_edges = np.linspace(0.0, float(config["v_tilde_max_fit"]), int(config["v_tilde_n_bins"]) + 1)
    gamma_max = float(config.get("gamma_e_max", 2.4))
    gamma_grid = np.round(np.arange(0.0, gamma_max + 1e-6, 0.2), 2)

    a_slope = float(config.get("semi_major_axis_slope", DEFAULT_A_SLOPE))
    ic_seed = int(config["seed"]) + 101

    efe_cfg = config["galactic_efe"]
    a0_ref = float(efe_cfg["a0_m_s2"])
    g_e = float(efe_cfg["g_e_over_a0"]) * a0_ref * efe_factor

    # Matched Verlet Newtonian baseline sharing exact Common Random Numbers (CRN)
    field_newton = QumondAxisymmetricField(nu_newton, a0_ref, g_e)
    newton_verlet, _ = integrate_qumond_orbits(
        field_newton,
        a0_ref,
        n_qumond,
        gamma_grid,
        r_edges,
        vt_edges,
        np.random.default_rng(ic_seed),
        m_tot_msun="empirical",
        ic_mode=ic_mode,
        a_slope=a_slope,
    )
    newton_analytic = sample_newtonian_orbits(
        n_newton,
        gamma_grid,
        r_edges,
        vt_edges,
        np.random.default_rng(ic_seed),
        a_slope=a_slope,
    )

    out: Dict[str, Any] = {
        "r_edges_kau": r_edges,
        "vt_edges": vt_edges,
        "gamma_e_grid": gamma_grid,
        "newton": newton_verlet,
        "newton_analytic": newton_analytic,
    }

    target_models = (
        ("mond_simple", "mond_simple_aqual", "mond_mls", "mond_mls_aqual", "mond_standard", "qumond_fast")
        if models_to_build is None
        else models_to_build
    )
    for model_name in target_models:
        base_name = model_name[:-6] if model_name.endswith("_aqual") else model_name
        a_scale = float(config["models"][model_name]["a_m_s2"])
        nu = NU_REGISTRY[base_name]
        g_ne = solve_newtonian_external_field(nu, a_scale, g_e)
        phantom_scale = 1.0
        if model_name.endswith("_aqual"):
            asy = analytic_asymptotes(nu, a_scale, g_ne)
            phantom_scale = float(
                np.clip((asy["eta_inf_aqual"] - 1.0) / max(asy["eta_inf_qumond"] - 1.0, 1e-9), 0.0, 1.0)
            )
        field = QumondAxisymmetricField(nu, a_scale, g_ne, phantom_scale=phantom_scale)
        out[model_name], _ = integrate_qumond_orbits(
            field,
            a_scale,
            n_qumond,
            gamma_grid,
            r_edges,
            vt_edges,
            np.random.default_rng(ic_seed),
            m_tot_msun="empirical",
            ic_mode=ic_mode,
            a_slope=a_slope,
        )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **out)
    return out
