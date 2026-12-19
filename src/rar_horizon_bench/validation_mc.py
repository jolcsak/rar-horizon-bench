"""Importance-sampling validation of Laplace evidences, edge-on selection bias, and prior sensitivity."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp, ndtr

from .constants import KMS2_PER_KPC_TO_SI, SIG_INT_V_FRAC_DEFAULT
from .interpolating import InterpolatingLaw, g_pred
from .laplace import gal_map_and_laplace, gal_nll_norm


def _log_mv_t_pdf(x: np.ndarray, mu: np.ndarray, cov: np.ndarray, df: float) -> np.ndarray:
    """Evaluate log density of a multivariate Student-t distribution."""
    d = len(mu)
    diff = x - mu
    chol = np.linalg.cholesky(cov)
    solve = np.linalg.solve(chol, diff.T)
    maha2 = np.sum(solve * solve, axis=0)
    logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
    return (
        float(gammaln(0.5 * (df + d)) - gammaln(0.5 * df) - 0.5 * d * math.log(df * math.pi) - 0.5 * logdet)
        - 0.5 * (df + d) * np.log1p(maha2 / df)
    )


def _sample_mv_t(
    rng: np.random.Generator,
    mu: np.ndarray,
    cov: np.ndarray,
    df: float,
    n_samples: int,
) -> np.ndarray:
    """Draw ``n_samples`` samples from a multivariate Student-t(mu, cov, df)."""
    d = len(mu)
    chol = np.linalg.cholesky(cov)
    z = rng.standard_normal((n_samples, d))
    u = rng.chisquare(df, size=n_samples)
    # Use einsum to avoid spurious Accelerate BLAS RuntimeWarning flags under -W error.
    return mu[None, :] + np.einsum("ij,kj->ik", z, chol) * np.sqrt(df / u)[:, None]


def _gal_nll_physical_inc90(
    theta: np.ndarray,
    gal: Dict[str, Any],
    a0: float,
    law: InterpolatingLaw,
    *,
    e_n: float = 0.0,
    log10_yd_mu: float = math.log10(0.5),
    log10_yd_sig: float = 0.10,
    sig_int_v_frac: float = SIG_INT_V_FRAC_DEFAULT,
) -> float:
    """Normalized negative log-posterior allowing inclination strictly up to 90.0 deg."""
    d_raw = float(theta[0])
    dinc = float(theta[1])
    l_yd = float(theta[2])
    has_b = gal["has_bul"]
    l_yb = float(theta[3]) if has_b else math.log10(0.7)

    s_d = max(gal["eD"] / gal["D"], 1.0e-4)
    inc0 = math.radians(gal["inc"])
    sinc0 = math.sin(inc0)
    einc = max(math.radians(gal["einc"]), 1.0e-4)
    inc = inc0 + dinc
    if d_raw <= 0.05 or inc < math.radians(10.0) or inc > math.radians(90.0):
        return 1.0e12

    yd = 10.0**l_yd
    yb = 10.0**l_yb
    vb2 = gal["Vg2"] + yd * gal["Vd2"] + yb * gal["Vb2"]
    if np.any(vb2 <= 0.0):
        return 1.0e12

    rad = gal["R"]
    vel = gal["V"]
    gb = vb2 * KMS2_PER_KPC_TO_SI / rad
    gt = g_pred(gb, a0, law, e_n=e_n)
    v_mod = np.sqrt(d_raw * rad * gt / KMS2_PER_KPC_TO_SI) * (math.sin(inc) / sinc0)
    sig2 = (gal["eV"] ** 2) + ((sig_int_v_frac * vel) ** 2)
    nll_data = 0.5 * float(np.sum(((vel - v_mod) ** 2) / sig2 + np.log(2.0 * math.pi * sig2)))

    nll_pri = (
        0.5 * (((d_raw - 1.0) / s_d) ** 2 + math.log(2.0 * math.pi * (s_d**2)))
        + 0.5 * ((dinc / einc) ** 2 + math.log(2.0 * math.pi * (einc**2)))
        + 0.5
        * (((l_yd - log10_yd_mu) / log10_yd_sig) ** 2 + math.log(2.0 * math.pi * (log10_yd_sig**2)))
    )
    if has_b:
        nll_pri += 0.5 * (((l_yb - math.log10(0.7)) / 0.10) ** 2 + math.log(2.0 * math.pi * (0.10**2)))
    return nll_data + nll_pri


def _vec_log_lik_truncated(
    theta_mat: np.ndarray,
    gal: Dict[str, Any],
    a0: float,
    law: InterpolatingLaw,
    *,
    e_n: float = 0.0,
    sig_int_v_frac: float = SIG_INT_V_FRAC_DEFAULT,
    max_inc_deg: float = 90.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized data log-likelihood enforcing ``delta_D > 0.05``, ``10 <= inc <= max_inc_deg``, ``v_bar^2 > 0``."""
    has_b = gal["has_bul"]
    inc0 = math.radians(gal["inc"])
    sinc0 = math.sin(inc0)

    d_raw = theta_mat[:, 0]
    dinc = theta_mat[:, 1]
    l_yd = theta_mat[:, 2]
    l_yb = theta_mat[:, 3] if has_b else np.full_like(d_raw, math.log10(0.7))

    inc = inc0 + dinc
    valid = (d_raw > 0.05) & (inc >= math.radians(10.0)) & (inc <= math.radians(max_inc_deg))

    rad = gal["R"][None, :]
    vel = gal["V"][None, :]
    sig2 = (gal["eV"][None, :] ** 2) + ((sig_int_v_frac * vel) ** 2)
    log_norm = float(np.sum(np.log(2.0 * math.pi * sig2)))

    ll = np.full(len(d_raw), -np.inf, dtype=np.float64)
    if np.any(valid):
        idx = np.nonzero(valid)[0]
        yd = np.power(10.0, l_yd[idx])[:, None]
        yb = np.power(10.0, l_yb[idx])[:, None]
        vb2 = gal["Vg2"][None, :] + yd * gal["Vd2"][None, :] + yb * gal["Vb2"][None, :]
        ok_vb = np.all(vb2 > 0.0, axis=1)
        if np.any(ok_vb):
            i2 = idx[ok_vb]
            vb2_ok = vb2[ok_vb]
            gb = vb2_ok * KMS2_PER_KPC_TO_SI / rad
            gt = g_pred(gb, a0, law, e_n=e_n)
            v_mod = np.sqrt(d_raw[i2, None] * rad * gt / KMS2_PER_KPC_TO_SI) * (
                np.sin(inc[i2, None]) / sinc0
            )
            ll[i2] = -0.5 * (np.sum(((vel - v_mod) ** 2) / sig2, axis=1) + log_norm)
    return ll, valid


def importance_sampling_evidence(
    gal: Dict[str, Any],
    a0: float,
    law: InterpolatingLaw,
    *,
    e_n: float = 0.0,
    log10_yd_mu: float = math.log10(0.5),
    log10_yd_sig: float = 0.10,
    sig_int_v_frac: float = SIG_INT_V_FRAC_DEFAULT,
    n_samples: int = 16000,
    df: float = 4.0,
    seed: int = 20261218,
    use_truncated_mode_proposal: bool = False,
) -> Tuple[float, float, float]:
    """
    Compute marginal log-evidence via deterministic Student-t importance sampling.

    When ``use_truncated_mode_proposal=True``, uses a regularized constrained-MAP
    Student-t proposal with physical-domain rejection over ``inc in [10 deg, 90 deg]``.
    In both modes, the Gaussian inclination and distance priors are analytically
    normalized onto the exact retained physical domain ``inc in [10 deg, 90 deg]`` and
    ``delta_D > 0.05``.

    Returns ``(logZ_is, mcse_logZ, ess_fraction)``.
    """
    rng = np.random.default_rng(seed)
    has_b = gal["has_bul"]
    s_d = max(gal["eD"] / gal["D"], 1.0e-4)
    inc0 = math.radians(gal["inc"])
    einc = max(math.radians(gal["einc"]), 1.0e-4)

    max_inc_deg = 90.0
    dinc_lo = math.radians(10.0) - inc0
    dinc_hi = math.radians(max_inc_deg) - inc0

    x0 = np.array([1.0, min(0.0, dinc_hi), log10_yd_mu] + ([math.log10(0.7)] if has_b else []), dtype=np.float64)
    bounds = [
        (max(0.15, 1.0 - 5.0 * s_d), min(4.0, 1.0 + 5.0 * s_d)),
        (max(dinc_lo, -5.0 * einc), min(dinc_hi, 5.0 * einc)),
        (-1.0, 0.7),
    ] + ([(-1.0, 0.7)] if has_b else [])

    def obj(th: np.ndarray) -> float:
        if use_truncated_mode_proposal:
            return _gal_nll_physical_inc90(
                th,
                gal,
                a0,
                law,
                e_n=e_n,
                log10_yd_mu=log10_yd_mu,
                log10_yd_sig=log10_yd_sig,
                sig_int_v_frac=sig_int_v_frac,
            )
        return gal_nll_norm(
            th,
            gal,
            a0,
            law,
            e_n=e_n,
            log10_yd_mu=log10_yd_mu,
            log10_yd_sig=log10_yd_sig,
            sig_int_v_frac=sig_int_v_frac,
        )

    res = minimize(obj, x0, method="L-BFGS-B", bounds=bounds, options={"ftol": 1.0e-12, "gtol": 1.0e-7})
    th_hat = res.x.copy()
    k_dim = len(th_hat)
    steps = np.array([min(1.0e-4, 0.01 * s_d), min(1.0e-4, 0.01 * einc), 1.0e-4] + ([1.0e-4] if has_b else []))

    # Shift evaluation point slightly inward ONLY for finite-difference stability when right on 90 deg
    th_fd = th_hat.copy()
    if use_truncated_mode_proposal:
        for i in range(k_dim):
            lo, hi = bounds[i]
            if th_fd[i] + steps[i] > hi:
                th_fd[i] = hi - steps[i] - 1.0e-8
            if th_fd[i] - steps[i] < lo:
                th_fd[i] = lo + steps[i] + 1.0e-8
    f0_fd = obj(th_fd)

    hess = np.empty((k_dim, k_dim), dtype=np.float64)
    for i in range(k_dim):
        hi = steps[i]
        ep = th_fd.copy()
        ep[i] += hi
        em = th_fd.copy()
        em[i] -= hi
        hess[i, i] = (obj(ep) - 2.0 * f0_fd + obj(em)) / (hi * hi)
        for j in range(i + 1, k_dim):
            hj = steps[j]
            epp = th_fd.copy()
            epp[i] += hi
            epp[j] += hj
            epm = th_fd.copy()
            epm[i] += hi
            epm[j] -= hj
            emp = th_fd.copy()
            emp[i] -= hi
            emp[j] += hj
            emm = th_fd.copy()
            emm[i] -= hi
            emm[j] -= hj
            val = (obj(epp) - obj(epm) - obj(emp) + obj(emm)) / (4.0 * hi * hj)
            hess[i, j] = val
            hess[j, i] = val

    hess = 0.5 * (hess + hess.T)
    if use_truncated_mode_proposal:
        # Regularize any non-positive curvature at the 90 deg boundary using prior precision floor
        prior_prec_min = min(1.0 / (s_d * s_d), 1.0 / (einc * einc), 1.0 / (log10_yd_sig * log10_yd_sig))
        eig_vals, eig_vecs = np.linalg.eigh(hess)
        eig_reg = np.maximum(eig_vals, max(0.5 * prior_prec_min, 1.0))
        cov = 1.25 * (eig_vecs @ np.diag(1.0 / eig_reg) @ eig_vecs.T)
        cov = 0.5 * (cov + cov.T)
    else:
        cov = np.linalg.inv(hess)
        cov = 0.5 * (cov + cov.T)

    draws = _sample_mv_t(rng, th_hat, cov, df=df, n_samples=n_samples)
    log_q = _log_mv_t_pdf(draws, th_hat, cov, df=df)

    ll, valid = _vec_log_lik_truncated(
        draws,
        gal,
        a0,
        law,
        e_n=e_n,
        sig_int_v_frac=sig_int_v_frac,
        max_inc_deg=max_inc_deg,
    )
    l_yd = draws[:, 2]
    lp = (
        -0.5 * (((draws[:, 0] - 1.0) / s_d) ** 2 + math.log(2.0 * math.pi * (s_d**2)))
        - 0.5 * ((draws[:, 1] / einc) ** 2 + math.log(2.0 * math.pi * (einc**2)))
        - 0.5 * (((l_yd - log10_yd_mu) / log10_yd_sig) ** 2 + math.log(2.0 * math.pi * (log10_yd_sig**2)))
    )
    if has_b:
        lp += -0.5 * (((draws[:, 3] - math.log10(0.7)) / 0.10) ** 2 + math.log(2.0 * math.pi * (0.10**2)))

    # Always normalize Gaussian inclination and distance priors onto the exact retained domain
    p_inc_trunc = float(ndtr(dinc_hi / einc) - ndtr(dinc_lo / einc))
    p_d_trunc = float(ndtr((1.0 - 0.05) / s_d))
    lp -= math.log(max(p_inc_trunc, 1.0e-12)) + math.log(max(p_d_trunc, 1.0e-12))

    log_target = np.where(valid, ll + lp, -np.inf)
    log_iw = log_target - log_q
    finite = np.isfinite(log_iw)
    if not np.any(finite):
        raise RuntimeError(f"Zero valid importance-sampling draws for {gal['name']} at a0={a0:.3e}")
    log_iw_f = log_iw[finite]
    lse = float(logsumexp(log_iw_f))
    log_z = float(lse - math.log(float(n_samples)))
    w = np.exp(log_iw_f - lse)
    sum_w2 = float(np.sum(w * w))
    ess = 1.0 / sum_w2
    ess_frac = ess / float(n_samples)
    mcse = float(math.sqrt(max(sum_w2 - 1.0 / float(n_samples), 0.0)))
    return log_z, mcse, ess_frac


def _fit_peak_from_grid(grid_1e10: np.ndarray, log_z: np.ndarray) -> Tuple[float, float]:
    ib = int(np.argmax(log_z))
    i0 = max(0, min(len(grid_1e10) - 3, ib - 1))
    coef = np.polyfit(grid_1e10[i0 : i0 + 3], log_z[i0 : i0 + 3], 2)
    a0_hat = float(-coef[1] / (2.0 * coef[0]))
    sig = float(math.sqrt(-1.0 / (2.0 * coef[0]))) if coef[0] < 0.0 else float("nan")
    return a0_hat, sig


def run_real_galaxy_mc_validation(
    sparc_146: Sequence[Dict[str, Any]],
    sparc_157: Sequence[Dict[str, Any]],
    *,
    law: InterpolatingLaw = "simple_aest",
    n_samples_real: int = 16000,
    n_samples_edge: int = 32000,
    seed: int = 20261218,
) -> Dict[str, Any]:
    """
    Execute three targeted robustness audits:
      A. Real 4D bulged (6) + 3D bulgeless (6) Laplace vs. Student-t importance sampling.
      B. Selection-bias audit comparing SPARC-146 (unclamped Laplace) vs. SPARC-157
         (adding the 11 clamped edge-on galaxies via regularized mode-centered Student-t IS with physical-domain rejection).
      C. Desmond (2023) vs. Li+2018 prior/scatter-floor reconciliation on ALL_146.
    """
    bulged = sorted([g for g in sparc_146 if g["has_bul"]], key=lambda g: (g["eD"] / g["D"], g["name"]))[:6]
    bulgeless = sorted([g for g in sparc_146 if not g["has_bul"]], key=lambda g: (g["eD"] / g["D"], g["name"]))[:6]
    a0_ref = 1.0e-10
    mc_rows: List[Dict[str, Any]] = []
    for idx, gal in enumerate(bulged + bulgeless):
        _, lz_lap, spd = gal_map_and_laplace(gal, a0_ref, law, compute_hessian=True)
        lz_is, mcse, ess_frac = importance_sampling_evidence(
            gal, a0_ref, law, n_samples=n_samples_real, df=4.0, seed=seed + idx * 17
        )
        mc_rows.append(
            {
                "name": gal["name"],
                "dim": 4 if gal["has_bul"] else 3,
                "has_bulge": bool(gal["has_bul"]),
                "eD_over_D_pct": float(100.0 * gal["eD"] / gal["D"]),
                "inc_deg": float(gal["inc"]),
                "logZ_laplace": float(lz_lap),
                "logZ_is": float(lz_is),
                "delta_logZ_lap_minus_is": float(lz_lap - lz_is),
                "mcse": float(mcse),
                "ess_fraction": float(ess_frac),
                "hessian_spd": bool(spd),
            }
        )
    abs_diffs = [abs(r["delta_logZ_lap_minus_is"]) for r in mc_rows]

    names_146 = {g["name"] for g in sparc_146}
    edge_11 = [g for g in sparc_157 if g["name"] not in names_146]
    assert len(edge_11) == 11, f"Expected 11 excluded edge-on galaxies, got {len(edge_11)}"

    a0_grid = np.linspace(0.85e-10, 1.25e-10, 9)
    grid_1e10 = a0_grid * 1.0e10
    lz_146_grid = np.empty(len(a0_grid), dtype=np.float64)
    lz_edge_grid = np.empty(len(a0_grid), dtype=np.float64)
    mcse_edge_grid = np.empty(len(a0_grid), dtype=np.float64)
    min_ess_edge = 1.0

    for gi, a0_v in enumerate(a0_grid):
        lz_146_grid[gi] = sum(
            gal_map_and_laplace(g, float(a0_v), law, compute_hessian=True)[1] for g in sparc_146
        )
        lz_e_sum = 0.0
        var_e_sum = 0.0
        for ej, g_e in enumerate(edge_11):
            lz_e, mcse_e, ess_f = importance_sampling_evidence(
                g_e,
                float(a0_v),
                law,
                n_samples=n_samples_edge,
                df=4.0,
                seed=seed + 5000 + gi * 31 + ej,
                use_truncated_mode_proposal=True,
            )
            lz_e_sum += lz_e
            var_e_sum += mcse_e * mcse_e
            min_ess_edge = min(min_ess_edge, ess_f)
        lz_edge_grid[gi] = lz_e_sum
        mcse_edge_grid[gi] = math.sqrt(var_e_sum)

    lz_157_grid = lz_146_grid + lz_edge_grid
    a0_146, sig_146 = _fit_peak_from_grid(grid_1e10, lz_146_grid)
    a0_157, sig_157 = _fit_peak_from_grid(grid_1e10, lz_157_grid)

    recon_rows = []
    for law_c in ("mls", "simple_aest"):
        for yd_mu_lin in (0.50, 0.45, 0.40):
            for sig_int in (0.05, 0.02):
                grid_c = np.linspace(0.75e-10, 1.45e-10, 11)
                prof_c = np.array(
                    [
                        sum(
                            gal_map_and_laplace(
                                g,
                                float(a0_v),
                                law_c,
                                log10_yd_mu=math.log10(yd_mu_lin),
                                sig_int_v_frac=sig_int,
                                compute_hessian=False,
                            )[0]
                            for g in sparc_146
                        )
                        for a0_v in grid_c
                    ]
                )
                ib = int(np.argmax(prof_c))
                i0 = max(0, min(len(grid_c) - 3, ib - 1))
                lz3 = np.array(
                    [
                        sum(
                            gal_map_and_laplace(
                                g,
                                float(grid_c[idx]),
                                law_c,
                                log10_yd_mu=math.log10(yd_mu_lin),
                                sig_int_v_frac=sig_int,
                                compute_hessian=True,
                            )[1]
                            for g in sparc_146
                        )
                        for idx in (i0, i0 + 1, i0 + 2)
                    ]
                )
                a0_c, sig_c = _fit_peak_from_grid(grid_c[i0 : i0 + 3] * 1.0e10, lz3)
                recon_rows.append(
                    {
                        "law": law_c,
                        "Upsilon_disk_prior_center": yd_mu_lin,
                        "sig_int_v_frac": sig_int,
                        "a0_hat_1e10": a0_c,
                        "sigma_stat_1e10": sig_c,
                    }
                )

    return {
        "real_galaxy_laplace_vs_is": {
            "a0_test_1e10": float(a0_ref * 1.0e10),
            "n_samples_per_galaxy": n_samples_real,
            "median_abs_delta_logZ": float(np.median(abs_diffs)),
            "max_abs_delta_logZ": float(np.max(abs_diffs)),
            "rows": mc_rows,
        },
        "edge_on_selection_bias_audit": {
            "excluded_galaxies": [g["name"] for g in edge_11],
            "n_samples_per_edge_on_galaxy": n_samples_edge,
            "a0_grid_1e10": [float(x) for x in grid_1e10],
            "logZ_146_laplace": [float(x) for x in lz_146_grid],
            "logZ_edge11_is": [float(x) for x in lz_edge_grid],
            "mcse_edge11": [float(x) for x in mcse_edge_grid],
            "max_mcse_edge11": float(np.max(mcse_edge_grid)),
            "min_ess_fraction_edge11": float(min_ess_edge),
            "logZ_157_combined": [float(x) for x in lz_157_grid],
            "a0_146_1e10": a0_146,
            "sigma_146_1e10": sig_146,
            "a0_157_1e10": a0_157,
            "sigma_157_1e10": sig_157,
            "delta_a0_157_minus_146_1e10": float(a0_157 - a0_146),
            "delta_a0_pct": float(100.0 * (a0_157 - a0_146) / a0_146),
        },
        "desmond2023_prior_reconciliation": {
            "reference_desmond2023": "a0 = 1.19 +/- 0.04 (stat) +/- 0.09 (sys) x 10^-10 m/s^2 (MNRAS 526, 3342)",
            "rows": recon_rows,
        },
    }


def run_free_scatter_profile(
    sparc_146: Sequence[Dict[str, Any]],
    *,
    law: InterpolatingLaw = "simple_aest",
    sig_grid: Sequence[float] = (0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10),
    a0_min: float = 0.75e-10,
    a0_max: float = 1.25e-10,
    n_grid: int = 11,
) -> Dict[str, Any]:
    """
    Profile the global intrinsic velocity scatter hyperparameter ``sig_int_v_frac``
    jointly with ``a0`` across ``ALL_146_unclamped``, ``GOLD_eD_le_7pct``, and
    ``GOLD_GAS_eD_le_10pct_fg_ge_50``.

    Equivalent acceleration scatter is approximated via ``d(log10 g) = (2 / ln 10) * (dV / V)``.
    """
    subsets = [
        ("ALL_146_unclamped", list(sparc_146)),
        ("GOLD_eD_le_7pct", [g for g in sparc_146 if g["eD"] / g["D"] <= 0.07]),
        (
            "GOLD_GAS_eD_le_10pct_fg_ge_50",
            [g for g in sparc_146 if g["eD"] / g["D"] <= 0.10 and g["fg_med"] >= 0.50],
        ),
    ]
    a0_grid = np.linspace(a0_min, a0_max, n_grid)
    a0_grid_1e10 = a0_grid * 1.0e10
    sig_arr = np.asarray(sig_grid, dtype=np.float64)

    out_subsets: Dict[str, Any] = {}
    for s_name, s_gals in subsets:
        rows: List[Dict[str, float]] = []
        lz_curve = np.empty(len(sig_arr), dtype=np.float64)
        for s_idx, s_val in enumerate(sig_arr):
            lzs = np.array(
                [
                    sum(
                        gal_map_and_laplace(
                            g,
                            float(a0_v),
                            law,
                            sig_int_v_frac=float(s_val),
                            compute_hessian=True,
                        )[1]
                        for g in s_gals
                    )
                    for a0_v in a0_grid
                ],
                dtype=np.float64,
            )
            ib = int(np.argmax(lzs))
            i0 = max(0, min(len(a0_grid) - 3, ib - 1))
            a0_hat, sig_a0 = _fit_peak_from_grid(a0_grid_1e10[i0 : i0 + 3], lzs[i0 : i0 + 3])
            lz_hat = sum(
                gal_map_and_laplace(
                    g,
                    a0_hat * 1.0e-10,
                    law,
                    sig_int_v_frac=float(s_val),
                    compute_hessian=True,
                )[1]
                for g in s_gals
            )
            lz_best = float(max(lz_hat, float(np.max(lzs))))
            lz_curve[s_idx] = lz_best
            rows.append(
                {
                    "sig_int_v_frac": float(s_val),
                    "sig_int_log10_g_dex_equiv": float((2.0 / math.log(10.0)) * float(s_val)),
                    "a0_hat_1e10": float(a0_hat),
                    "sigma_stat_1e10": float(sig_a0),
                    "logZ_max": lz_best,
                }
            )

        best_idx = int(np.argmax(lz_curve))
        j0 = max(0, min(len(sig_arr) - 3, best_idx - 1))
        coef = np.polyfit(sig_arr[j0 : j0 + 3], lz_curve[j0 : j0 + 3], 2)
        if coef[0] < 0.0:
            sig_peak = float(-coef[1] / (2.0 * coef[0]))
            sig_peak = float(min(max(sig_peak, float(sig_arr[0])), float(sig_arr[-1])))
        else:
            sig_peak = float(sig_arr[best_idx])

        # Evaluate a0 and exact Laplace evidence directly at the interpolated peak scatter
        # (avoids asymmetric 3-point parabolic overshoot in skewed logZ(sig_int) curves).
        lzs_pk = np.array(
            [
                sum(
                    gal_map_and_laplace(g, float(a0_v), law, sig_int_v_frac=sig_peak, compute_hessian=True)[1]
                    for g in s_gals
                )
                for a0_v in a0_grid
            ],
            dtype=np.float64,
        )
        ib_p = int(np.argmax(lzs_pk))
        i0_p = max(0, min(len(a0_grid) - 3, ib_p - 1))
        a0_pk, sig_a0_pk = _fit_peak_from_grid(a0_grid_1e10[i0_p : i0_p + 3], lzs_pk[i0_p : i0_p + 3])
        lz_at_pk = float(
            sum(
                gal_map_and_laplace(g, a0_pk * 1.0e-10, law, sig_int_v_frac=sig_peak, compute_hessian=True)[1]
                for g in s_gals
            )
        )
        lz_peak = float(max(lz_at_pk, float(np.max(lzs_pk))))

        ref_rows = [r for r in rows if abs(r["sig_int_v_frac"] - 0.05) < 1.0e-9]
        if ref_rows:
            r05 = ref_rows[0]
            dlogz_vs_05 = float(lz_peak - r05["logZ_max"])
            da0_vs_05 = float(a0_pk - r05["a0_hat_1e10"])
        else:
            dlogz_vs_05 = float("nan")
            da0_vs_05 = float("nan")

        out_subsets[s_name] = {
            "n_galaxies": len(s_gals),
            "sig_int_hat_v_frac": sig_peak,
            "sig_int_hat_log10_g_dex_equiv": float((2.0 / math.log(10.0)) * sig_peak),
            "a0_hat_at_peak_1e10": float(a0_pk),
            "sigma_stat_at_peak_1e10": float(sig_a0_pk),
            "logZ_peak": lz_peak,
            "dlogZ_peak_vs_0p05": dlogz_vs_05,
            "delta_a0_peak_vs_0p05_1e10": da0_vs_05,
            "rows": rows,
        }

    return {
        "law": str(law),
        "sig_grid_v_frac": [float(s) for s in sig_arr],
        "reference_desmond2023_sigma_int_dex": 0.034,
        "subsets": out_subsets,
    }
