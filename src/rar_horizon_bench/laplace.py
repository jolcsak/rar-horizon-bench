"""Per-galaxy hierarchical Laplace marginalization and Gauss-Hermite validation."""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from .constants import (
    KMS2_PER_KPC_TO_SI,
    PLANCK18,
    SHOES,
    SIG_INT_V_FRAC_DEFAULT,
    Cosmology,
    resolve_candidates,
)
from .data import default_sparc_subsets, load_sparc_galaxies
from .interpolating import BUILTIN_LAWS, InterpolatingLaw, g_pred, law_label


def gal_nll_norm(
    theta: np.ndarray,
    gal: Dict[str, Any],
    a0: float,
    law: InterpolatingLaw,
    *,
    e_n: float = 0.0,
    log10_yd_mu: float = math.log10(0.5),
    log10_yd_sig: float = 0.10,
    d_global_scale: float = 1.0,
    sig_int_v_frac: float = SIG_INT_V_FRAC_DEFAULT,
) -> float:
    """
    Normalized negative log-posterior for a single galaxy in physical coordinates:
    ``theta = (delta_D, delta_inc_rad, log10_Upsilon_disk [, log10_Upsilon_bul])``.

    Intrinsic velocity scatter uses a fixed observed floor ``(sig_int_v_frac * V_obs)^2``
    to avoid parameter-dependent ``ln(sigma^2)`` selection bias during optimization.
    """
    d_val = float(theta[0]) * d_global_scale
    d_raw = float(theta[0])
    dinc = float(theta[1])
    log_yd = float(theta[2])
    has_b = gal["has_bul"]
    log_yb = float(theta[3]) if has_b else math.log10(0.7)

    s_d = max(gal["eD"] / gal["D"], 1.0e-4)
    inc0 = math.radians(gal["inc"])
    sinc0 = math.sin(inc0)
    einc = max(math.radians(gal["einc"]), 1.0e-4)
    inc = max(min(inc0 + dinc, math.radians(89.5)), math.radians(10.0))

    y_d = 10.0**log_yd
    y_b = 10.0**log_yb
    vb2 = gal["Vg2"] + y_d * gal["Vd2"] + y_b * gal["Vb2"]
    if np.any(vb2 <= 0.0) or d_val <= 0.0:
        return 1.0e12

    rad = gal["R"]
    vel = gal["V"]
    gb = vb2 * KMS2_PER_KPC_TO_SI / rad
    gt = g_pred(gb, a0, law, e_n=e_n)
    v_mod = np.sqrt(d_val * rad * gt / KMS2_PER_KPC_TO_SI) * (math.sin(inc) / sinc0)
    sig2 = (gal["eV"] ** 2) + ((sig_int_v_frac * vel) ** 2)
    nll_data = 0.5 * float(np.sum(((vel - v_mod) ** 2) / sig2 + np.log(2.0 * math.pi * sig2)))

    nll_pri = (
        0.5 * (((d_raw - 1.0) / s_d) ** 2 + math.log(2.0 * math.pi * (s_d**2)))
        + 0.5 * ((dinc / einc) ** 2 + math.log(2.0 * math.pi * (einc**2)))
        + 0.5
        * (((log_yd - log10_yd_mu) / log10_yd_sig) ** 2 + math.log(2.0 * math.pi * (log10_yd_sig**2)))
    )
    if has_b:
        nll_pri += 0.5 * (((log_yb - math.log10(0.7)) / 0.10) ** 2 + math.log(2.0 * math.pi * (0.10**2)))
    return nll_data + nll_pri


def gal_map_and_laplace(
    gal: Dict[str, Any],
    a0: float,
    law: InterpolatingLaw,
    *,
    e_n: float = 0.0,
    log10_yd_mu: float = math.log10(0.5),
    d_global_scale: float = 1.0,
    sig_int_v_frac: float = SIG_INT_V_FRAC_DEFAULT,
    compute_hessian: bool = True,
) -> Tuple[float, float, bool]:
    """Return ``(log_profile, log_Z_laplace, hessian_is_spd)`` for one galaxy."""
    has_b = gal["has_bul"]
    s_d = max(gal["eD"] / gal["D"], 1.0e-4)
    einc = max(math.radians(gal["einc"]), 1.0e-4)
    inc0 = math.radians(gal["inc"])
    dinc_lo = math.radians(10.0) - inc0
    dinc_hi = math.radians(89.5) - inc0

    x0 = np.array([1.0, 0.0, log10_yd_mu] + ([math.log10(0.7)] if has_b else []), dtype=np.float64)
    bounds = [
        (max(0.15, 1.0 - 5.0 * s_d), min(4.0, 1.0 + 5.0 * s_d)),
        (max(dinc_lo, -5.0 * einc), min(dinc_hi, 5.0 * einc)),
        (-1.0, 0.7),
    ] + ([(-1.0, 0.7)] if has_b else [])

    def obj(th: np.ndarray) -> float:
        return gal_nll_norm(
            th,
            gal,
            a0,
            law,
            e_n=e_n,
            log10_yd_mu=log10_yd_mu,
            d_global_scale=d_global_scale,
            sig_int_v_frac=sig_int_v_frac,
        )

    res = minimize(obj, x0, method="L-BFGS-B", bounds=bounds, options={"ftol": 1.0e-12, "gtol": 1.0e-7})
    th_hat = res.x
    f0 = float(res.fun)
    if not compute_hessian:
        return -f0, -f0, True

    k_dim = len(th_hat)
    steps = np.array([min(1.0e-4, 0.01 * s_d), min(1.0e-4, 0.01 * einc), 1.0e-4] + ([1.0e-4] if has_b else []))
    hess = np.empty((k_dim, k_dim), dtype=np.float64)
    for i in range(k_dim):
        hi = steps[i]
        ep = th_hat.copy()
        ep[i] += hi
        em = th_hat.copy()
        em[i] -= hi
        hess[i, i] = (obj(ep) - 2.0 * f0 + obj(em)) / (hi * hi)
        for j in range(i + 1, k_dim):
            hj = steps[j]
            epp = th_hat.copy()
            epp[i] += hi
            epp[j] += hj
            epm = th_hat.copy()
            epm[i] += hi
            epm[j] -= hj
            emp = th_hat.copy()
            emp[i] -= hi
            emp[j] += hj
            emm = th_hat.copy()
            emm[i] -= hi
            emm[j] -= hj
            val = (obj(epp) - obj(epm) - obj(emp) + obj(emm)) / (4.0 * hi * hj)
            hess[i, j] = val
            hess[j, i] = val

    eigs = np.linalg.eigvalsh(hess)
    min_eig = float(np.min(eigs))
    spd = bool(min_eig > 0.0)
    if not spd:
        raise ValueError(f"Non-SPD Hessian encountered for {gal['name']} at a0={a0:.3e}: min_eig={min_eig}")
    logdet = float(np.sum(np.log(eigs)))
    log_z = -f0 - 0.5 * logdet + 0.5 * k_dim * math.log(2.0 * math.pi)
    return -f0, float(log_z), spd


def gauss_hermite_evidence_3d(
    gal: Dict[str, Any],
    a0: float,
    law: InterpolatingLaw,
    *,
    order: int = 7,
    log10_yd_mu: float = math.log10(0.5),
    log10_yd_sig: float = 0.10,
    sig_int_v_frac: float = SIG_INT_V_FRAC_DEFAULT,
) -> float:
    """
    Exact 3D Gauss-Hermite quadrature marginal log-evidence for a bulgeless galaxy.

    Used to cross-check the Laplace determinant normalization against direct integration
    over the Gaussian priors in ``(delta_D, delta_inc, log10_Upsilon_disk)``.
    """
    if gal["has_bul"]:
        raise ValueError("gauss_hermite_evidence_3d supports bulgeless galaxies (3 nuisance parameters).")
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    w_norm = weights / math.sqrt(math.pi)
    s_d = gal["eD"] / gal["D"]
    inc0 = math.radians(gal["inc"])
    einc = math.radians(gal["einc"])
    sinc0 = math.sin(inc0)
    rad, vel = gal["R"], gal["V"]
    sig2 = (gal["eV"] ** 2) + ((sig_int_v_frac * vel) ** 2)

    terms = []
    for n0, w0 in zip(nodes, w_norm):
        d_v = 1.0 + math.sqrt(2.0) * s_d * float(n0)
        for n1, w1 in zip(nodes, w_norm):
            inc_v = inc0 + math.sqrt(2.0) * einc * float(n1)
            for n2, w2 in zip(nodes, w_norm):
                ly_v = log10_yd_mu + math.sqrt(2.0) * log10_yd_sig * float(n2)
                vb2_v = gal["Vg2"] + (10.0**ly_v) * gal["Vd2"]
                gb_v = vb2_v * KMS2_PER_KPC_TO_SI / rad
                v_m = np.sqrt(d_v * rad * g_pred(gb_v, a0, law) / KMS2_PER_KPC_TO_SI) * (math.sin(inc_v) / sinc0)
                ll_data = -0.5 * float(np.sum(((vel - v_m) ** 2) / sig2 + np.log(2.0 * math.pi * sig2)))
                terms.append(math.log(float(w0 * w1 * w2)) + ll_data)
    arr = np.array(terms, dtype=np.float64)
    mx = float(np.max(arr))
    return float(mx + math.log(float(np.sum(np.exp(arr - mx)))))


def fit_subset_a0(
    sub_gals: Sequence[Dict[str, Any]],
    law: InterpolatingLaw,
    *,
    e_n: float = 0.0,
    log10_yd_mu: float = math.log10(0.5),
    d_global_scale: float = 1.0,
    a0_min: float = 0.65e-10,
    a0_max: float = 1.45e-10,
    n_grid: int = 11,
) -> Dict[str, Any]:
    """Scan ``a0`` via Laplace marginal evidence and extract peak and curvature uncertainty."""
    grid = np.linspace(a0_min, a0_max, n_grid)
    prof_vals = np.empty(n_grid, dtype=np.float64)
    for idx, a0_v in enumerate(grid):
        prof_vals[idx] = sum(
            gal_map_and_laplace(
                g,
                float(a0_v),
                law,
                e_n=e_n,
                log10_yd_mu=log10_yd_mu,
                d_global_scale=d_global_scale,
                compute_hessian=False,
            )[0]
            for g in sub_gals
        )
    ib = int(np.argmax(prof_vals))
    i0 = max(0, min(n_grid - 3, ib - 1))

    lap_3 = []
    spd_fails = 0
    for idx in (i0, i0 + 1, i0 + 2):
        lz_tot = 0.0
        for g in sub_gals:
            _, lz, ok = gal_map_and_laplace(
                g,
                float(grid[idx]),
                law,
                e_n=e_n,
                log10_yd_mu=log10_yd_mu,
                d_global_scale=d_global_scale,
                compute_hessian=True,
            )
            lz_tot += lz
            if not ok:
                spd_fails += 1
        lap_3.append(lz_tot)

    x3 = grid[i0 : i0 + 3] * 1.0e10
    coef = np.polyfit(x3, np.array(lap_3, dtype=np.float64), 2)
    a0_hat_1e10 = float(-coef[1] / (2.0 * coef[0]))
    sig_stat_1e10 = float(math.sqrt(-1.0 / (2.0 * coef[0]))) if coef[0] < 0.0 else float("nan")
    lz_at_hat = sum(
        gal_map_and_laplace(
            g,
            a0_hat_1e10 * 1.0e-10,
            law,
            e_n=e_n,
            log10_yd_mu=log10_yd_mu,
            d_global_scale=d_global_scale,
            compute_hessian=True,
        )[1]
        for g in sub_gals
    )
    lz_max = float(max(lz_at_hat, max(lap_3)))
    return {
        "a0_hat_1e10": a0_hat_1e10,
        "sigma_stat_1e10": sig_stat_1e10,
        "logZ_max_laplace": lz_max,
        "hessian_non_spd_count_at_peak3": spd_fails,
    }


def run_hierarchical_sparc_benchmark(
    galaxies: Sequence[Dict[str, Any]] | None = None,
    *,
    subsets: Mapping[str, Sequence[Dict[str, Any]]] | None = None,
    laws: Sequence[InterpolatingLaw] = BUILTIN_LAWS,
    candidates: Mapping[str, float] | None = None,
    cosmology_primary: Cosmology = PLANCK18,
    cosmology_secondary: Cosmology = SHOES,
    n_grid: int = 11,
) -> Dict[str, Any]:
    """Run the full hierarchical Laplace benchmark across SPARC subsets, IFs, and candidates."""
    if galaxies is None:
        gals_list, _ = load_sparc_galaxies()
    else:
        gals_list = list(galaxies)
    subset_map = default_sparc_subsets(gals_list) if subsets is None else dict(subsets)
    cand_map = resolve_candidates(candidates, cosmology_primary)

    report: Dict[str, Any] = {}
    for s_name, s_gals in subset_map.items():
        n_pts = int(sum(len(g["R"]) for g in s_gals))
        law_block: Dict[str, Any] = {}
        law_names = []
        for law in laws:
            lname = law_label(law)
            law_names.append(lname)
            fit = fit_subset_a0(s_gals, law, n_grid=n_grid)
            c_eval: Dict[str, Any] = {}
            for cname, a0_c in cand_map.items():
                lz_sum = 0.0
                spd_bad = 0
                for g in s_gals:
                    _, lz, ok = gal_map_and_laplace(g, a0_c, law, compute_hessian=True)
                    lz_sum += lz
                    if not ok:
                        spd_bad += 1
                lz_max_ref = max(fit["logZ_max_laplace"], lz_sum)
                z_sig = (a0_c * 1.0e10 - fit["a0_hat_1e10"]) / fit["sigma_stat_1e10"]
                c_eval[cname] = {
                    "kappa_dS_primary": cosmology_primary.kappa_ds(a0_c),
                    "a0_1e10": float(a0_c * 1.0e10),
                    "logZ_laplace": float(lz_sum),
                    "dlogZ_vs_max": float(lz_sum - lz_max_ref),
                    "z_stat_sigma": float(z_sig),
                    "hessian_non_spd_count": spd_bad,
                }
            a0_hat_si = fit["a0_hat_1e10"] * 1.0e-10
            sig_hat_si = fit["sigma_stat_1e10"] * 1.0e-10
            law_block[lname] = {
                "a0_hat_1e10": fit["a0_hat_1e10"],
                "sigma_stat_1e10": fit["sigma_stat_1e10"],
                "kappa_dS_Planck18_hat": cosmology_primary.kappa_ds(a0_hat_si),
                "kappa_dS_Planck18_sigma": cosmology_primary.kappa_ds(sig_hat_si),
                "kappa_dS_SH0ES_hat": cosmology_secondary.kappa_ds(a0_hat_si),
                "kappa_dS_SH0ES_sigma": cosmology_secondary.kappa_ds(sig_hat_si),
                "logZ_max_laplace": fit["logZ_max_laplace"],
                "hessian_non_spd_count_at_peak3": fit["hessian_non_spd_count_at_peak3"],
                "candidates": c_eval,
            }
        ranking = sorted(law_names, key=lambda lv: law_block[lv]["logZ_max_laplace"], reverse=True)
        dlogz_12 = (
            float(law_block[ranking[0]]["logZ_max_laplace"] - law_block[ranking[1]]["logZ_max_laplace"])
            if len(ranking) >= 2
            else 0.0
        )
        report[s_name] = {
            "n_galaxies": len(s_gals),
            "n_points": n_pts,
            "if_ranking_by_laplace_logZ": ranking,
            "dlogZ_best_minus_second": dlogz_12,
            "laws": law_block,
        }
    return report
