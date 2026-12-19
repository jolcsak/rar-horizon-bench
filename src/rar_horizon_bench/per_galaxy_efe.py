"""Hierarchical per-galaxy external field effect (e_{N,g}) marginalization via dense 1D quadrature."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.special import logsumexp

from .constants import PLANCK18, Cosmology
from .interpolating import InterpolatingLaw
from .laplace import fit_subset_a0, gal_map_and_laplace


def _gal_log_z_marginal_en(
    gal: Dict[str, Any],
    a0: float,
    law: InterpolatingLaw,
    *,
    mu_log10_en: float = -2.30,
    sig_log10_en: float = 0.50,
    n_quad: int = 33,
    n_sigma: float = 4.0,
) -> Tuple[float, float]:
    """
    Marginalize ``log10(e_{N,g}) ~ N(mu_log10_en, sig_log10_en^2)`` per galaxy via dense
    composite trapezoidal quadrature over ``[mu - n_sigma * sig, mu + n_sigma * sig]``.

    Avoids oscillatory low-order Gauss-Hermite error on galaxies with sharp ``e_N`` ridges.
    Returns ``(logZ_marginal, posterior_mean_log10_en)``.
    """
    if sig_log10_en <= 0.0:
        _, lz, _ = gal_map_and_laplace(gal, a0, law, e_n=10.0**mu_log10_en, compute_hessian=True)
        return float(lz), float(mu_log10_en)

    u_lo = mu_log10_en - n_sigma * sig_log10_en
    u_hi = mu_log10_en + n_sigma * sig_log10_en
    u_vals = np.linspace(u_lo, u_hi, n_quad)
    du = float(u_vals[1] - u_vals[0])

    # Composite trapezoidal weights times normalized Gaussian prior over u
    trap_w = np.full(n_quad, du, dtype=np.float64)
    trap_w[0] *= 0.5
    trap_w[-1] *= 0.5
    log_pri = -0.5 * (((u_vals - mu_log10_en) / sig_log10_en) ** 2 + math.log(2.0 * math.pi * (sig_log10_en**2)))
    log_w = np.log(trap_w) + log_pri
    # Normalize truncated quadrature weights identically to unity
    log_w -= float(logsumexp(log_w))

    terms = np.empty(n_quad, dtype=np.float64)
    for i, u_v in enumerate(u_vals):
        _, lz, _ = gal_map_and_laplace(gal, a0, law, e_n=float(10.0**u_v), compute_hessian=True)
        terms[i] = log_w[i] + lz
    lz_tot = float(logsumexp(terms))
    probs = np.exp(terms - lz_tot)
    mean_u = float(np.sum(probs * u_vals))
    return lz_tot, mean_u


def fit_subset_per_galaxy_efe(
    sub_gals: Sequence[Dict[str, Any]],
    law: InterpolatingLaw = "simple_aest",
    *,
    mu_log10_en: float = -2.30,
    sig_log10_en: float = 0.50,
    n_quad: int = 33,
    a0_min: float = 0.70e-10,
    a0_max: float = 1.45e-10,
    n_grid: int = 9,
) -> Dict[str, Any]:
    """Fit ``a0`` under a hierarchical per-galaxy ``log10(e_{N,g})`` prior."""
    grid = np.linspace(a0_min, a0_max, n_grid)
    lz_grid = np.empty(n_grid, dtype=np.float64)
    for i, a0_v in enumerate(grid):
        lz_grid[i] = sum(
            _gal_log_z_marginal_en(
                g, float(a0_v), law, mu_log10_en=mu_log10_en, sig_log10_en=sig_log10_en, n_quad=n_quad
            )[0]
            for g in sub_gals
        )
    ib = int(np.argmax(lz_grid))
    i0 = max(0, min(n_grid - 3, ib - 1))
    x3 = grid[i0 : i0 + 3] * 1.0e10
    coef = np.polyfit(x3, lz_grid[i0 : i0 + 3], 2)
    a0_hat_1e10 = float(-coef[1] / (2.0 * coef[0]))
    sig_stat_1e10 = float(math.sqrt(-1.0 / (2.0 * coef[0]))) if coef[0] < 0.0 else float("nan")

    mean_u_list: List[float] = []
    lz_hat = 0.0
    for g in sub_gals:
        lz_g, mu_g = _gal_log_z_marginal_en(
            g,
            a0_hat_1e10 * 1.0e-10,
            law,
            mu_log10_en=mu_log10_en,
            sig_log10_en=sig_log10_en,
            n_quad=n_quad,
        )
        lz_hat += lz_g
        mean_u_list.append(mu_g)
    lz_max = float(max(lz_hat, float(np.max(lz_grid))))
    return {
        "a0_hat_1e10": a0_hat_1e10,
        "sigma_stat_1e10": sig_stat_1e10,
        "logZ_max": lz_max,
        "posterior_mean_log10_en_median": float(np.median(mean_u_list)),
        "posterior_mean_en_median": float(10.0 ** float(np.median(mean_u_list))),
        "posterior_mean_en_p16_p84": [
            float(10.0 ** float(np.percentile(mean_u_list, 16))),
            float(10.0 ** float(np.percentile(mean_u_list, 84))),
        ],
    }


def run_per_galaxy_efe_benchmark(
    sparc_146: Sequence[Dict[str, Any]],
    *,
    law: InterpolatingLaw = "simple_aest",
    cosmology: Cosmology = PLANCK18,
    mu_log10_en: float = -2.30,
    sig_log10_en: float = 0.50,
    n_quad_gold: int = 33,
    n_quad_all: int = 25,
) -> Dict[str, Any]:
    """
    Compare isolated (``e_N = 0``), uniform fixed ``e_N``, and hierarchical per-galaxy
    ``log10(e_{N,g}) ~ N(mu, sigma^2)`` (Chae et al. 2020, 2021-motivated cosmic-web prior).
    """
    subsets = [
        (
            "GOLD_GAS_eD_le_10pct_fg_ge_50",
            [g for g in sparc_146 if g["eD"] / g["D"] <= 0.10 and g["fg_med"] >= 0.50],
            n_quad_gold,
            (0.70e-10, 1.55e-10, 9),
        ),
        (
            "GOLD_eD_le_7pct",
            [g for g in sparc_146 if g["eD"] / g["D"] <= 0.07],
            n_quad_gold,
            (0.70e-10, 1.60e-10, 9),
        ),
        (
            "ALL_146_unclamped",
            list(sparc_146),
            n_quad_all,
            (0.85e-10, 1.80e-10, 11),
        ),
    ]

    # Verify dense trapezoidal convergence on GOLD_GAS_15 (n_quad=25 vs n_quad=49)
    gas_gals = subsets[0][1]
    lz25 = sum(
        _gal_log_z_marginal_en(g, 1.0e-10, law, mu_log10_en=mu_log10_en, sig_log10_en=sig_log10_en, n_quad=25)[0]
        for g in gas_gals
    )
    lz49 = sum(
        _gal_log_z_marginal_en(g, 1.0e-10, law, mu_log10_en=mu_log10_en, sig_log10_en=sig_log10_en, n_quad=49)[0]
        for g in gas_gals
    )

    out: Dict[str, Any] = {}
    for s_name, s_gals, nq, (hmin, hmax, hng) in subsets:
        iso = fit_subset_a0(s_gals, law, e_n=0.0, a0_min=0.70e-10, a0_max=1.45e-10, n_grid=9)
        u005 = fit_subset_a0(s_gals, law, e_n=0.005, a0_min=0.70e-10, a0_max=1.50e-10, n_grid=9)
        u015 = fit_subset_a0(s_gals, law, e_n=0.015, a0_min=0.70e-10, a0_max=1.60e-10, n_grid=9)
        hier = fit_subset_per_galaxy_efe(
            s_gals,
            law,
            mu_log10_en=mu_log10_en,
            sig_log10_en=sig_log10_en,
            n_quad=nq,
            a0_min=hmin,
            a0_max=hmax,
            n_grid=hng,
        )
        out[s_name] = {
            "n_galaxies": len(s_gals),
            "n_quad": nq,
            "isolated_eN_0": {
                **iso,
                "dlogZ_vs_isolated": 0.0,
                "kappa_dS_Planck18": cosmology.kappa_ds(iso["a0_hat_1e10"] * 1.0e-10),
            },
            "uniform_eN_0p005": {
                **u005,
                "dlogZ_vs_isolated": float(u005["logZ_max_laplace"] - iso["logZ_max_laplace"]),
                "kappa_dS_Planck18": cosmology.kappa_ds(u005["a0_hat_1e10"] * 1.0e-10),
            },
            "uniform_eN_0p015": {
                **u015,
                "dlogZ_vs_isolated": float(u015["logZ_max_laplace"] - iso["logZ_max_laplace"]),
                "kappa_dS_Planck18": cosmology.kappa_ds(u015["a0_hat_1e10"] * 1.0e-10),
            },
            "hierarchical_per_galaxy_eN": {
                **hier,
                "dlogZ_vs_isolated": float(hier["logZ_max"] - iso["logZ_max_laplace"]),
                "kappa_dS_Planck18": cosmology.kappa_ds(hier["a0_hat_1e10"] * 1.0e-10),
            },
        }

    return {
        "prior": {
            "mu_log10_en": mu_log10_en,
            "sig_log10_en_dex": sig_log10_en,
            "median_en_prior": float(10.0**mu_log10_en),
            "quadrature": "composite trapezoidal over mu +/- 4*sigma",
            "note": (
                "Cosmic-web-motivated log-normal prior per galaxy (Chae et al. 2020, 2021). "
                "Evaluated within the spherical shifted-argument approximation."
            ),
        },
        "trap25_vs_trap49_diff_nats_gold_gas": float(abs(lz25 - lz49)),
        "subsets": out,
    }


def _e_n_to_e_mond(e_n: float) -> float:
    """Convert Newtonian external field ``e_N = g_Ne / a0`` to MOND ``e`` under simple mu."""
    if e_n <= 0.0:
        return 0.0
    return 0.5 * e_n * (1.0 + math.sqrt(1.0 + 4.0 / e_n))


def run_aqual_efe_comparison(
    sparc_146: Sequence[Dict[str, Any]],
    *,
    cosmology: Cosmology = PLANCK18,
    mu_log10_en: float = -3.00,
    sig_log10_en: float = 0.50,
    n_quad_gold: int = 33,
    n_quad_all: int = 25,
) -> Dict[str, Any]:
    """
    Evaluate the exact 1D AQUAL external-field formula (Famaey & McGaugh 2012, Eq. 59
    footnote; Chae et al. 2020, Eq. 5) with a cosmic-web-calibrated prior
    ``log10(e_{N,g}) ~ N(-3.00, 0.50^2)`` (median ``e_N = 0.001``, median MOND
    ``e = 0.032``) using dense composite trapezoidal quadrature.
    """
    law: InterpolatingLaw = "simple_aqual_efe"
    subsets = [
        (
            "GOLD_GAS_eD_le_10pct_fg_ge_50",
            [g for g in sparc_146 if g["eD"] / g["D"] <= 0.10 and g["fg_med"] >= 0.50],
            n_quad_gold,
            (0.75e-10, 2.10e-10, 11),
        ),
        (
            "GOLD_eD_le_7pct",
            [g for g in sparc_146 if g["eD"] / g["D"] <= 0.07],
            n_quad_gold,
            (0.75e-10, 2.10e-10, 11),
        ),
        (
            "ALL_146_unclamped",
            list(sparc_146),
            n_quad_all,
            (1.10e-10, 2.10e-10, 11),
        ),
    ]

    gas_gals = subsets[0][1]
    lz25 = sum(
        _gal_log_z_marginal_en(g, 1.2e-10, law, mu_log10_en=mu_log10_en, sig_log10_en=sig_log10_en, n_quad=25)[0]
        for g in gas_gals
    )
    lz49 = sum(
        _gal_log_z_marginal_en(g, 1.2e-10, law, mu_log10_en=mu_log10_en, sig_log10_en=sig_log10_en, n_quad=49)[0]
        for g in gas_gals
    )

    out: Dict[str, Any] = {}
    for s_name, s_gals, nq, (hmin, hmax, hng) in subsets:
        iso = fit_subset_a0(s_gals, law, e_n=0.0, a0_min=0.70e-10, a0_max=1.45e-10, n_grid=9)
        hier = fit_subset_per_galaxy_efe(
            s_gals,
            law,
            mu_log10_en=mu_log10_en,
            sig_log10_en=sig_log10_en,
            n_quad=nq,
            a0_min=hmin,
            a0_max=hmax,
            n_grid=hng,
        )
        a0_hat_si = hier["a0_hat_1e10"] * 1.0e-10
        if not (hmin < a0_hat_si < hmax):
            raise RuntimeError(
                f"1D AQUAL peak for {s_name} hit grid boundary: {hier['a0_hat_1e10']:.4f} "
                f"outside ({hmin * 1e10:.2f}, {hmax * 1e10:.2f})"
            )
        en_med = hier["posterior_mean_en_median"]
        out[s_name] = {
            "n_galaxies": len(s_gals),
            "n_quad": nq,
            "isolated_eN_0": {
                **iso,
                "kappa_dS_Planck18": cosmology.kappa_ds(iso["a0_hat_1e10"] * 1.0e-10),
            },
            "aqual_1d_per_galaxy_eN": {
                **hier,
                "posterior_mean_e_mond_median": float(_e_n_to_e_mond(en_med)),
                "dlogZ_vs_isolated": float(hier["logZ_max"] - iso["logZ_max_laplace"]),
                "kappa_dS_Planck18": cosmology.kappa_ds(a0_hat_si),
            },
        }

    en_prior_med = float(10.0**mu_log10_en)
    return {
        "formula": "Famaey & McGaugh (2012) Eq. 59 footnote / Chae et al. (2020) Eq. 5 (1D AQUAL simple law)",
        "prior": {
            "mu_log10_en": mu_log10_en,
            "sig_log10_en_dex": sig_log10_en,
            "median_en_prior": en_prior_med,
            "median_e_mond_prior": float(_e_n_to_e_mond(en_prior_med)),
            "quadrature": "composite trapezoidal over mu +/- 4*sigma",
        },
        "trap25_vs_trap49_diff_nats_gold_gas": float(abs(lz25 - lz49)),
        "subsets": out,
    }
