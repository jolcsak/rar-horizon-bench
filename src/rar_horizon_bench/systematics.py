"""Correlated systematic error budget, uniform EFE scan, and H0 degeneracy analysis."""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Sequence

from .constants import PLANCK18, SHOES, Cosmology, default_candidates, resolve_candidates
from .interpolating import InterpolatingLaw
from .laplace import fit_subset_a0


def compute_h0_degeneracy(
    cosmology_low: Cosmology = PLANCK18,
    cosmology_high: Cosmology = SHOES,
) -> Dict[str, float]:
    """
    Quantify the near-exact degeneracy between ``Verlinde_pi3(SH0ES)`` and ``K4_OCSR(Planck18)``.
    """
    c_low = default_candidates(cosmology_low)
    c_high = default_candidates(cosmology_high)
    verl_sh = c_high["Verlinde_pi3"]
    k4_pl = c_low["K4_OCSR"]
    return {
        "Verlinde_pi3_SH0ES_a0_1e10": float(verl_sh * 1.0e10),
        "K4_OCSR_Planck18_a0_1e10": float(k4_pl * 1.0e10),
        "relative_gap_pct": float(100.0 * abs(verl_sh - k4_pl) / k4_pl),
        "h0_ratio_SH0ES_over_Planck18_pct": float(100.0 * (cosmology_high.h0_si / cosmology_low.h0_si - 1.0)),
    }


def run_systematics_and_efe(
    sparc_gals: Sequence[Dict[str, Any]],
    sparc_report: Dict[str, Any],
    *,
    law: InterpolatingLaw = "simple_aest",
    candidates: Mapping[str, float] | None = None,
    cosmology_primary: Cosmology = PLANCK18,
    cosmology_secondary: Cosmology = SHOES,
    e_n_grid: Sequence[float] = (0.0, 0.005, 0.015, 0.030),
    sps_sigma_dex: float = 0.05,
) -> Dict[str, Any]:
    """
    Measure coherent distance (``eta_D``) and SPS M/L (``eta_Upsilon``) sensitivities
    and scan the uniform shifted-argument spherical External Field Effect (``e_N``).
    """
    law_key = law if isinstance(law, str) else getattr(law, "__name__", "custom_law")
    cand_map = resolve_candidates(candidates, cosmology_primary)

    gold_gals = [g for g in sparc_gals if g["eD"] / g["D"] <= 0.07]
    gas_gals = [g for g in sparc_gals if g["eD"] / g["D"] <= 0.10 and g["fg_med"] >= 0.50]

    sens_table: Dict[str, Any] = {}
    for s_name, s_gals in (
        ("ALL_146_unclamped", sparc_gals),
        ("GOLD_eD_le_7pct", gold_gals),
        ("GOLD_GAS_eD_le_10pct_fg_ge_50", gas_gals),
    ):
        a0_base = sparc_report[s_name]["laws"][law_key]["a0_hat_1e10"]
        sig_stat = sparc_report[s_name]["laws"][law_key]["sigma_stat_1e10"]

        f_dp = fit_subset_a0(s_gals, law, d_global_scale=1.02, n_grid=9)
        f_dm = fit_subset_a0(s_gals, law, d_global_scale=0.98, n_grid=9)
        eta_d = (math.log(f_dp["a0_hat_1e10"]) - math.log(f_dm["a0_hat_1e10"])) / (
            math.log(1.02) - math.log(0.98)
        )

        mu0 = math.log10(0.5)
        f_up = fit_subset_a0(s_gals, law, log10_yd_mu=mu0 + 0.05, n_grid=9)
        f_um = fit_subset_a0(s_gals, law, log10_yd_mu=mu0 - 0.05, n_grid=9)
        eta_u = (math.log(f_up["a0_hat_1e10"]) - math.log(f_um["a0_hat_1e10"])) / 0.10

        sig_u_frac = abs(eta_u) * sps_sigma_dex
        budgets: Dict[str, Any] = {}
        for zp_pct in (0.0, 1.0, 1.5, 2.0):
            sig_zp_frac = abs(eta_d) * (zp_pct / 100.0)
            sig_stat_frac = sig_stat / a0_base
            sig_tot_frac = math.sqrt(sig_stat_frac**2 + sig_zp_frac**2 + sig_u_frac**2)
            sig_tot_1e10 = a0_base * sig_tot_frac
            z_map = {
                f"z_tot_{cname}": float((a0_c * 1.0e10 - a0_base) / sig_tot_1e10)
                for cname, a0_c in cand_map.items()
            }
            budgets[f"sigma_ZP_{zp_pct:.1f}pct"] = {
                "sigma_stat_pct": float(100.0 * sig_stat_frac),
                "sigma_ZP_propagated_pct": float(100.0 * sig_zp_frac),
                "sigma_SPS_0p05dex_propagated_pct": float(100.0 * sig_u_frac),
                "sigma_tot_pct": float(100.0 * sig_tot_frac),
                "sigma_tot_1e10": float(sig_tot_1e10),
                **z_map,
            }

        sens_table[s_name] = {
            "a0_base_1e10": a0_base,
            "sigma_stat_1e10": sig_stat,
            "eta_D_dln_a0_dln_DZP": float(eta_d),
            "eta_Upsilon_dln_a0_dlog10Y": float(eta_u),
            "budgets_with_0p05dex_SPS_ZP": budgets,
        }

    efe_scan: Dict[str, Any] = {}
    for s_name, s_gals in (("ALL_146_unclamped", sparc_gals), ("GOLD_GAS_eD_le_10pct_fg_ge_50", gas_gals)):
        rows = []
        for e_v in e_n_grid:
            fit_e = fit_subset_a0(s_gals, law, e_n=float(e_v), a0_min=0.65e-10, a0_max=1.80e-10, n_grid=13)
            rows.append(
                {
                    "e_N": float(e_v),
                    "a0_hat_1e10": fit_e["a0_hat_1e10"],
                    "sigma_stat_1e10": fit_e["sigma_stat_1e10"],
                    "kappa_dS_Planck18": cosmology_primary.kappa_ds(fit_e["a0_hat_1e10"] * 1.0e-10),
                    "logZ_max_laplace": fit_e["logZ_max_laplace"],
                }
            )
        efe_scan[s_name] = rows

    return {
        "systematics_sensitivity": sens_table,
        "efe_scan_shifted_argument": efe_scan,
        "efe_ansatz_note": (
            "Shifted-argument spherical approximation gb*0.5*(1+sqrt(1+4/(y+e_N))); "
            "not a full angular QUMOND/AQUAL external-field solver."
        ),
        "h0_tension_degeneracy": compute_h0_degeneracy(cosmology_primary, cosmology_secondary),
    }
