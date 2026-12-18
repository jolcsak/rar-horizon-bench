"""High-redshift (z ~ 0.9) JWST/HST disk cross-check and Fisher 3-sigma survey roadmap."""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np

from .constants import G_SI, KPC_M, M_SUN_KG, PLANCK18, Cosmology, resolve_candidates
from .data import load_mancerapina2025_disks
from .interpolating import InterpolatingLaw, freeman_v2_over_gmr, g_pred

DEFAULT_SURVEY_SCENARIOS: Tuple[Tuple[str, int, float, float, float, float, float], ...] = (
    # (label, N_gas_rich, sigma_ZP, sigma_HI, sigma_SPS_dex, sps_scale_fac, sigma_H0)
    ("Current_SPARC_GoldGas_15_PlanckFixed", 15, 0.015, 0.020, 0.05, 1.0, 0.008),
    ("Current_SPARC_GoldGas_15_H0BimodalHalf", 15, 0.015, 0.020, 0.05, 1.0, 0.0422),
    ("JWST_TRGB_SKA_HI_150_SPS0p05dex", 150, 0.008, 0.010, 0.05, 1.0, 0.005),
    ("JWST_TRGB_SKA_HI_300_UltraGas85_EuclidH0", 300, 0.005, 0.008, 0.05, 0.30, 0.005),
    ("NextGen_500_UltraGas90_0p3pctZP", 500, 0.003, 0.005, 0.05, 0.20, 0.004),
)


def run_highz_and_fisher_roadmap(
    systematics_report: Dict[str, Any],
    *,
    law: InterpolatingLaw = "simple_aest",
    candidates: Mapping[str, float] | None = None,
    cosmology: Cosmology = PLANCK18,
    scenarios: Sequence[Tuple[str, int, float, float, float, float, float]] = DEFAULT_SURVEY_SCENARIOS,
    mp25_data: Dict[str, np.ndarray] | None = None,
) -> Dict[str, Any]:
    """
    Evaluate 43 JWST/HST z ~ 0.9 disks (Mancera Pina et al. 2025) under constant vs.
    H(z)-evolving acceleration scales, and compute the correlated-systematics Fisher
    forecast for future HI + TRGB + Euclid/DESI surveys.
    """
    mp = load_mancerapina2025_disks() if mp25_data is None else mp25_data
    cand_map = resolve_candidates(candidates, cosmology)

    z_arr = mp["z"]
    n_disks = len(z_arr)
    m_s = np.power(10.0, mp["log_mstar"])
    m_g = np.power(10.0, mp["log_mgas"])
    m_b_msun = m_s + m_g
    sig_m_bar_kg = (
        np.sqrt(
            (m_s * math.log(10.0) * mp["log_mstar_err"]) ** 2
            + (m_g * math.log(10.0) * mp["log_mgas_err"]) ** 2
        )
        * M_SUN_KG
    )
    sig_ln_mb = sig_m_bar_kg / (m_b_msun * M_SUN_KG)

    r_eval_m = mp["r_eval_kpc"] * KPC_M
    r_d_m = mp["r_d_kpc"] * KPC_M
    r_ratio = mp["r_eval_kpc"] / mp["r_d_kpc"]

    # (1) Uncalibrated compact stress test: all gas placed inside stellar r_d
    v2_compact = (G_SI * (m_b_msun * M_SUN_KG) / r_d_m) * freeman_v2_over_gmr(r_ratio)
    gb_compact = v2_compact / r_eval_m

    # (2) Calibrated extended-gas geometry: stellar M_star in r_d, gas M_gas in 2 * r_d (+0.10 dex scatter)
    v2_ext_gas = (
        (G_SI * (m_s * M_SUN_KG) / r_d_m) * freeman_v2_over_gmr(r_ratio)
        + (G_SI * (m_g * M_SUN_KG) / (2.0 * r_d_m)) * freeman_v2_over_gmr(r_ratio / 2.0)
    )
    gb_ext = v2_ext_gas / r_eval_m

    v_obs = mp["v_circ_kms"]
    g_obs_si = ((v_obs * 1000.0) ** 2) / r_eval_m
    sig_ln_gobs = 2.0 * mp["v_circ_err_kms"] / v_obs
    n_sub_compact = int(np.sum(g_obs_si < gb_compact))
    n_sub_ext = int(np.sum(g_obs_si < gb_ext))

    ez = np.sqrt(cosmology.omega_m0 * ((1.0 + z_arr) ** 3) + cosmology.omega_l0)

    def _eval_geometry(gb_arr: np.ndarray, sig_int_dex: float) -> Dict[str, Any]:
        out_c: Dict[str, Any] = {}
        sig_int_ln = sig_int_dex * math.log(10.0)
        for cname, a0_0 in cand_map.items():
            entry: Dict[str, Any] = {}
            for mode_lbl, a0_arr in (
                ("constant_a0", np.full_like(z_arr, a0_0)),
                ("evolving_Hz_a0", a0_0 * ez),
            ):
                eps = 1.0e-4
                gt_0 = g_pred(gb_arr, a0_arr, law)
                gt_p = g_pred(gb_arr * (1.0 + eps), a0_arr, law)
                dln_gt = (np.log(gt_p) - np.log(gt_0)) / math.log(1.0 + eps)
                sig_ln_tot = np.sqrt(sig_ln_gobs**2 + (dln_gt * sig_ln_mb) ** 2 + sig_int_ln**2)
                res_ln = np.log(g_obs_si) - np.log(gt_0)
                chi2 = float(np.sum((res_ln / sig_ln_tot) ** 2))
                log_l = float(-0.5 * np.sum((res_ln / sig_ln_tot) ** 2 + np.log(2.0 * math.pi * (sig_ln_tot**2))))
                entry[mode_lbl] = {
                    "chi2": chi2,
                    "chi2_per_dof": float(chi2 / n_disks),
                    "log_likelihood": log_l,
                    "mean_bias_dex": float(np.mean(res_ln) / math.log(10.0)),
                    "rms_dex": float(np.sqrt(np.mean(res_ln**2)) / math.log(10.0)),
                }
            out_c[cname] = {"kappa_dS_Planck18": cosmology.kappa_ds(a0_0), "models": entry}
        return out_c

    mp_compact = _eval_geometry(gb_compact, sig_int_dex=0.0)
    mp_ext = _eval_geometry(gb_ext, sig_int_dex=0.10)

    # Fisher survey roadmap anchored to measured GOLD_GAS_15 sensitivities
    gas_sens = systematics_report["systematics_sensitivity"]["GOLD_GAS_eD_le_10pct_fg_ge_50"]
    eta_d_abs = abs(gas_sens["eta_D_dln_a0_dln_DZP"])
    eta_u_abs = abs(gas_sens["eta_Upsilon_dln_a0_dlog10Y"])
    sig_stat_base = gas_sens["sigma_stat_1e10"] / gas_sens["a0_base_1e10"]
    n_base = 15.0

    a_k4 = cand_map["K4_OCSR"]
    a_verl = cand_map["Verlinde_pi3"]
    a_ch6 = cand_map["Verlinde_cH0_6"]
    split_k4_verl = (a_k4 - a_verl) / a_verl
    split_k4_verl_mid = (a_k4 - a_verl) / (0.5 * (a_k4 + a_verl))
    split_ch6_k4 = (a_ch6 - a_k4) / a_k4

    scenario_rows = []
    for s_lbl, n_gal, sig_zp, sig_hi, sig_sps_dex, sps_scale_fac, sig_h0 in scenarios:
        sig_stat = sig_stat_base * math.sqrt(n_base / n_gal)
        sig_d_prop = eta_d_abs * sig_zp
        sig_sps_prop = eta_u_abs * sps_scale_fac * sig_sps_dex
        sig_tot = math.sqrt(sig_stat**2 + sig_d_prop**2 + sig_hi**2 + sig_sps_prop**2 + sig_h0**2)
        scenario_rows.append(
            {
                "scenario": s_lbl,
                "N_gas_rich_galaxies": n_gal,
                "sigma_stat_pct": float(100.0 * sig_stat),
                "sigma_ZP_prop_pct": float(100.0 * sig_d_prop),
                "sigma_SPS_prop_pct": float(100.0 * sig_sps_prop),
                "sigma_tot_a0_pct": float(100.0 * sig_tot),
                "Z_sep_K4_vs_Verl_mid_pct": float(split_k4_verl_mid / sig_tot),
                "Z_sep_K4_vs_Verl_base_pct": float(split_k4_verl / sig_tot),
                "Z_sep_cH0_6_vs_K4_pct": float(split_ch6_k4 / sig_tot),
            }
        )

    return {
        "mancera_pina_2025_43_disks_z0p9": {
            "n_disks": n_disks,
            "z_min_max": [float(np.min(z_arr)), float(np.max(z_arr))],
            "n_vobs_lt_vbar_compact": n_sub_compact,
            "n_vobs_lt_vbar_ext_gas_2x": n_sub_ext,
            "caveat": (
                "Compact stellar-disk model places 100% of Tacconi+20 gas inside r_d "
                "(uncalibrated stress test). Extended-gas (2*r_d) + 0.10 dex intrinsic scatter "
                "provides the calibrated comparison while explicitly retaining its residual mean bias."
            ),
            "raw_compact_disk_uncalibrated": {
                "candidates": mp_compact,
                "dchi2_Hz_minus_const_K4": float(
                    mp_compact["K4_OCSR"]["models"]["evolving_Hz_a0"]["chi2"]
                    - mp_compact["K4_OCSR"]["models"]["constant_a0"]["chi2"]
                ),
            },
            "extended_gas_2x_plus_0p10dex_scatter": {
                "candidates": mp_ext,
                "dlogL_const_minus_Hz_K4": float(
                    mp_ext["K4_OCSR"]["models"]["constant_a0"]["log_likelihood"]
                    - mp_ext["K4_OCSR"]["models"]["evolving_Hz_a0"]["log_likelihood"]
                ),
            },
        },
        "future_survey_fisher_roadmap": {
            "measured_GOLD_GAS_eta_D": float(eta_d_abs),
            "measured_GOLD_GAS_eta_Upsilon": float(eta_u_abs),
            "target_split_K4_vs_Verlinde_VerlBase_pct": float(100.0 * split_k4_verl),
            "target_split_K4_vs_Verlinde_Midpoint_pct": float(100.0 * split_k4_verl_mid),
            "target_split_cH0_6_vs_K4_pct": float(100.0 * split_ch6_k4),
            "h0_tension_note": (
                "The discrete 8.43% Planck18-SH0ES discrepancy is approximated as a 4.22% "
                "half-width only in the comparison scenario Current_SPARC_GoldGas_15_H0BimodalHalf."
            ),
            "scenarios": scenario_rows,
        },
    }
