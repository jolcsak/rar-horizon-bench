#!/usr/bin/env python3
"""Minimal example: fit a custom interpolating function to gas-rich SPARC galaxies."""

from __future__ import annotations

import numpy as np

from rar_horizon_bench import (
    PLANCK18,
    SHOES,
    fit_subset_a0,
    load_sparc_galaxies,
)


def rar_simple(gb: np.ndarray, a0: float, e_n: float = 0.0) -> np.ndarray:
    """Custom simple interpolating function g_tot = 0.5 * g_b * (1 + sqrt(1 + 4/(y + e_N)))."""
    y = np.maximum(gb / a0, 1.0e-30)
    return 0.5 * gb * (1.0 + np.sqrt(1.0 + 4.0 / (y + e_n)))


def main() -> None:
    galaxies, n_excluded = load_sparc_galaxies(exclude_clamped_edge_on=True)
    gold_gas = [g for g in galaxies if g["eD"] / g["D"] <= 0.10 and g["fg_med"] >= 0.50]

    fit = fit_subset_a0(gold_gas, rar_simple, n_grid=11)
    a0_si = fit["a0_hat_1e10"] * 1.0e-10
    print(f"Loaded {len(galaxies)} unclamped SPARC galaxies ({n_excluded} edge-on excluded).")
    print(f"GOLD_GAS subset: N = {len(gold_gas)} galaxies")
    print(f"  a0_hat       = {fit['a0_hat_1e10']:.3f} +/- {fit['sigma_stat_1e10']:.3f} x 10^-10 m/s^2")
    print(f"  kappa_dS(Pl) = {PLANCK18.kappa_ds(a0_si):.3f}  (Planck 2018: H0 = {PLANCK18.h0_kms_mpc:.2f})")
    print(f"  kappa_dS(SH) = {SHOES.kappa_ds(a0_si):.3f}  (SH0ES:       H0 = {SHOES.h0_kms_mpc:.2f})")


if __name__ == "__main__":
    main()
