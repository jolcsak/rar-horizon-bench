"""Verification tests for rar-horizon-bench algebraic identities, numerics, and extensibility."""

from __future__ import annotations

import math

from pathlib import Path

import numpy as np
import pytest
import sympy as sp

from rar_horizon_bench import (
    BUILTIN_LAWS,
    fit_subset_a0,
    freeman_v2_over_gmr,
    g_pred,
    gal_map_and_laplace,
    gauss_hermite_evidence_3d,
    importance_sampling_evidence,
    load_sparc_galaxies,
    plot_benchmark_summary,
    plot_validation_and_efe,
    run_free_scatter_profile,
    simple_aqual_efe,
    verify_bundled_data_checksums,
)
from rar_horizon_bench.cli import run_full_benchmark, run_self_verification
from rar_horizon_bench.constants import KMS2_PER_KPC_TO_SI
from rar_horizon_bench.per_galaxy_efe import _gal_log_z_marginal_en


def test_bundled_data_checksums() -> None:
    sums = verify_bundled_data_checksums()
    assert len(sums) == 2


def test_sympy_distance_invariance_and_deep_mond_limits() -> None:
    d_s, r0_s, vb0_s = sp.symbols("delta_D R_0 V_b0", positive=True)
    assert sp.simplify((d_s * vb0_s**2) / (d_s * r0_s) - vb0_s**2 / r0_s) == 0

    y_s = sp.symbols("y", positive=True)
    bq = sp.Rational(632, 100)
    assert sp.limit((y_s / (1 - sp.exp(-sp.sqrt(y_s)))) / sp.sqrt(y_s), y_s, 0, "+") == 1
    assert sp.limit(y_s * sp.Rational(1, 2) * (1 + sp.sqrt(1 + 4 / y_s)) / sp.sqrt(y_s), y_s, 0, "+") == 1
    assert sp.limit((y_s + sp.sqrt(sp.Rational(1, 2) * (-1 + sp.sqrt(1 + 4 * y_s)))) / sp.sqrt(y_s), y_s, 0, "+") == 1
    assert sp.limit((y_s + sp.sqrt((-1 + sp.sqrt(1 + 4 * bq * y_s)) / (2 * bq))) / sp.sqrt(y_s), y_s, 0, "+") == 1


def test_laplace_matches_3d_gauss_hermite() -> None:
    r_syn = np.array([1.0, 2.5, 4.5, 7.0, 10.0], dtype=np.float64)
    vg2_syn = np.array([100.0, 260.0, 400.0, 440.0, 380.0], dtype=np.float64)
    vd2_syn = np.array([300.0, 620.0, 750.0, 680.0, 520.0], dtype=np.float64)
    gb_true = (vg2_syn + 0.5 * vd2_syn) * KMS2_PER_KPC_TO_SI / r_syn
    v_true = np.sqrt(r_syn * g_pred(gb_true, 1.05e-10, "simple_aest") / KMS2_PER_KPC_TO_SI)
    syn_gal = {
        "name": "SYN_TEST",
        "D": 10.0,
        "eD": 0.7,
        "inc": 60.0,
        "einc": 5.0,
        "has_bul": False,
        "fg_med": 0.5,
        "R": r_syn,
        "V": v_true,
        "eV": np.full_like(v_true, 2.0),
        "Vg2": vg2_syn,
        "Vd2": vd2_syn,
        "Vb2": np.zeros_like(r_syn),
    }
    _, lz_lap, spd = gal_map_and_laplace(syn_gal, 1.05e-10, "simple_aest", compute_hessian=True)
    lz_gh = gauss_hermite_evidence_3d(syn_gal, 1.05e-10, "simple_aest", order=7)
    assert spd is True
    assert abs(lz_lap - lz_gh) < 0.002


def test_freeman_1970_peak_and_efe_zero_limit() -> None:
    rr = np.linspace(1.5, 2.8, 2601)
    v2f = freeman_v2_over_gmr(rr)
    ip = int(np.argmax(v2f))
    assert float(rr[ip]) == pytest.approx(2.150, abs=0.003)
    assert float(v2f[ip]) == pytest.approx(0.38705, abs=0.0004)

    for law in BUILTIN_LAWS:
        gt0 = float(g_pred(np.array([0.5e-10]), 1.0e-10, law, e_n=0.0)[0])
        gt1 = float(g_pred(np.array([0.5e-10]), 1.0e-10, law, e_n=1.0e-14)[0])
        assert abs(gt0 - gt1) / gt0 < 1.0e-12
    with pytest.raises(ValueError, match="e_n must be >= 0"):
        g_pred(np.array([0.5e-10]), 1.0e-10, "simple_aest", e_n=-0.01)


def test_sparc_edge_on_exclusion_and_mls_benchmark() -> None:
    gals_146, n_excl = load_sparc_galaxies(exclude_clamped_edge_on=True)
    assert len(gals_146) == 146
    assert n_excl == 11

    gals_157, n_excl_0 = load_sparc_galaxies(exclude_clamped_edge_on=False)
    assert len(gals_157) == 157 and n_excl_0 == 0
    # Retaining clamped edge-on fits triggers a non-SPD Hessian (UGC07125).
    with pytest.raises(ValueError, match="Non-SPD Hessian"):
        fit_subset_a0(gals_157, "mls", n_grid=13)

    mls_146 = fit_subset_a0(gals_146, "mls", n_grid=13)
    assert mls_146["a0_hat_1e10"] == pytest.approx(1.0252, abs=0.001)
    assert mls_146["sigma_stat_1e10"] == pytest.approx(0.0320, abs=0.001)


def test_custom_interpolating_callable() -> None:
    """Ensure external users can pass any custom interpolating function callable."""

    def standard_mond(gb: np.ndarray, a0: float, e_n: float = 0.0) -> np.ndarray:
        y = np.maximum(gb / a0 + e_n, 1.0e-30)
        return gb * np.sqrt(0.5 * (1.0 + np.sqrt(1.0 + 4.0 / (y * y))))

    gals, _ = load_sparc_galaxies()
    gold_gas = [g for g in gals if g["eD"] / g["D"] <= 0.10 and g["fg_med"] >= 0.50]
    fit = fit_subset_a0(gold_gas, standard_mond, n_grid=9)
    assert 0.70 < fit["a0_hat_1e10"] < 1.30
    assert fit["hessian_non_spd_count_at_peak3"] == 0


def test_self_verification_cli_helper() -> None:
    out = run_self_verification()
    assert out["all_checks_passed"] is True
    assert out["laplace_vs_3d_gh_diff_nats"] < 0.002


@pytest.fixture(scope="module")
def full_results() -> dict:
    return run_full_benchmark(include_highz=True)


def test_full_pipeline_numerical_parity(full_results: dict) -> None:
    sparc = full_results["hierarchical_sparc"]
    syst = full_results["systematics_and_efe"]
    highz = full_results["highz_and_fisher"]

    # Zero non-SPD Hessians across all 5 subsets x 4 IFs x 5 candidates
    for s_block in sparc.values():
        for l_block in s_block["laws"].values():
            assert l_block["hessian_non_spd_count_at_peak3"] == 0
            for c_block in l_block["candidates"].values():
                assert c_block["hessian_non_spd_count"] == 0
                assert c_block["dlogZ_vs_max"] <= 1.0e-12

    # Key subset posteriors (simple_aest)
    s_all = sparc["ALL_146_unclamped"]["laws"]["simple_aest"]
    assert s_all["a0_hat_1e10"] == pytest.approx(1.060, abs=0.002)
    assert s_all["sigma_stat_1e10"] == pytest.approx(0.031, abs=0.002)

    s_gold7 = sparc["GOLD_eD_le_7pct"]["laws"]["simple_aest"]
    assert s_gold7["a0_hat_1e10"] == pytest.approx(0.979, abs=0.002)
    assert s_gold7["kappa_dS_Planck18_hat"] == pytest.approx(1.136, abs=0.002)
    assert s_gold7["kappa_dS_SH0ES_hat"] == pytest.approx(1.048, abs=0.002)

    s_gas = sparc["GOLD_GAS_eD_le_10pct_fg_ge_50"]["laws"]["simple_aest"]
    assert s_gas["a0_hat_1e10"] == pytest.approx(0.938, abs=0.002)

    s_dm = sparc["DEEP_MOND_gbar_lt_0p35a0"]["laws"]["simple_aest"]
    assert s_dm["a0_hat_1e10"] == pytest.approx(0.963, abs=0.002)

    # Correlated systematics & H0 degeneracy
    sens_all = syst["systematics_sensitivity"]["ALL_146_unclamped"]
    sens_gas = syst["systematics_sensitivity"]["GOLD_GAS_eD_le_10pct_fg_ge_50"]
    assert sens_all["eta_D_dln_a0_dln_DZP"] == pytest.approx(-1.58, abs=0.02)
    assert sens_all["eta_Upsilon_dln_a0_dlog10Y"] == pytest.approx(-0.41, abs=0.02)
    assert sens_gas["eta_D_dln_a0_dln_DZP"] == pytest.approx(-2.24, abs=0.02)
    assert sens_gas["eta_Upsilon_dln_a0_dlog10Y"] == pytest.approx(-0.54, abs=0.02)
    assert syst["h0_tension_degeneracy"]["relative_gap_pct"] == pytest.approx(0.165, abs=0.005)

    # Uniform shifted-argument EFE shifts a0 upward and collapses logZ
    efe_a = syst["efe_scan_shifted_argument"]["ALL_146_unclamped"]
    efe_g = syst["efe_scan_shifted_argument"]["GOLD_GAS_eD_le_10pct_fg_ge_50"]
    assert efe_a[-1]["a0_hat_1e10"] > efe_a[0]["a0_hat_1e10"]
    assert (efe_a[-1]["logZ_max_laplace"] - efe_a[0]["logZ_max_laplace"]) == pytest.approx(-315.5, abs=1.0)
    assert efe_g[-1]["a0_hat_1e10"] > efe_g[0]["a0_hat_1e10"]
    assert (efe_g[-1]["logZ_max_laplace"] - efe_g[0]["logZ_max_laplace"]) == pytest.approx(-124.1, abs=1.0)

    # Mancera Pina et al. (2025) calibrated comparison & Fisher roadmap
    mp = highz["mancera_pina_2025_43_disks_z0p9"]
    assert mp["n_disks"] == 43
    assert mp["n_vobs_lt_vbar_ext_gas_2x"] == 14
    ext = mp["extended_gas_2x_plus_0p10dex_scatter"]
    assert ext["dlogL_const_minus_Hz_K4"] == pytest.approx(24.03, abs=0.05)
    assert ext["candidates"]["K4_OCSR"]["models"]["constant_a0"]["mean_bias_dex"] == pytest.approx(-0.122, abs=0.002)

    scens = highz["future_survey_fisher_roadmap"]["scenarios"]
    assert [round(s["sigma_tot_a0_pct"], 2) for s in (scens[0], scens[2], scens[3], scens[4])] == [
        8.59,
        4.10,
        2.31,
        1.63,
    ]
    assert math.isfinite(scens[3]["Z_sep_K4_vs_Verl_mid_pct"])
    assert scens[3]["Z_sep_K4_vs_Verl_mid_pct"] == pytest.approx(3.43, abs=0.02)


def test_plot_benchmark_summary(full_results: dict, tmp_path: Path) -> None:
    pdf_p, png_p = plot_benchmark_summary(
        full_results,
        tmp_path / "summary.pdf",
        tmp_path / "summary.png",
    )
    assert pdf_p.is_file() and pdf_p.stat().st_size > 10_000
    assert png_p is not None and png_p.is_file() and png_p.stat().st_size > 50_000


def test_importance_sampling_matches_gauss_hermite() -> None:
    r_syn = np.array([1.0, 2.5, 4.5, 7.0, 10.0], dtype=np.float64)
    vg2_syn = np.array([100.0, 260.0, 400.0, 440.0, 380.0], dtype=np.float64)
    vd2_syn = np.array([300.0, 620.0, 750.0, 680.0, 520.0], dtype=np.float64)
    gb_true = (vg2_syn + 0.5 * vd2_syn) * KMS2_PER_KPC_TO_SI / r_syn
    v_true = np.sqrt(r_syn * g_pred(gb_true, 1.05e-10, "simple_aest") / KMS2_PER_KPC_TO_SI)
    syn_gal = {
        "name": "SYN_IS",
        "D": 10.0,
        "eD": 0.7,
        "inc": 60.0,
        "einc": 5.0,
        "has_bul": False,
        "fg_med": 0.5,
        "R": r_syn,
        "V": v_true,
        "eV": np.full_like(v_true, 2.0),
        "Vg2": vg2_syn,
        "Vd2": vd2_syn,
        "Vb2": np.zeros_like(r_syn),
    }
    lz_gh = gauss_hermite_evidence_3d(syn_gal, 1.05e-10, "simple_aest", order=7)
    lz_is, mcse, ess_f = importance_sampling_evidence(
        syn_gal, 1.05e-10, "simple_aest", n_samples=16000, df=4.0, seed=20261218
    )
    assert abs(lz_is - lz_gh) < 0.015
    assert abs(lz_is - lz_gh) < 3.5 * max(mcse, 0.002)
    assert ess_f > 0.20


def test_per_galaxy_efe_zero_sigma_limit() -> None:
    gals, _ = load_sparc_galaxies()
    gal = next(g for g in gals if g["eD"] / g["D"] <= 0.10 and g["fg_med"] >= 0.50)
    _, lz_fixed, _ = gal_map_and_laplace(gal, 1.0e-10, "simple_aest", e_n=0.005)
    lz_marg, mean_u = _gal_log_z_marginal_en(
        gal, 1.0e-10, "simple_aest", mu_log10_en=math.log10(0.005), sig_log10_en=0.0, n_quad=17
    )
    assert lz_marg == pytest.approx(lz_fixed, abs=1.0e-6)
    assert mean_u == pytest.approx(math.log10(0.005), abs=1.0e-12)


def test_plot_validation_and_efe_smoke(tmp_path: Path) -> None:
    from rar_horizon_bench.per_galaxy_efe import run_per_galaxy_efe_benchmark
    from rar_horizon_bench.validation_mc import run_real_galaxy_mc_validation

    g146, _ = load_sparc_galaxies(exclude_clamped_edge_on=True)
    g157, _ = load_sparc_galaxies(exclude_clamped_edge_on=False)
    val = run_real_galaxy_mc_validation(g146, g157, n_samples_real=2000, n_samples_edge=4000)
    efe = run_per_galaxy_efe_benchmark(g146, n_quad_gold=13, n_quad_all=9)
    ext = {"validation_mc": val, "per_galaxy_efe": efe}
    pdf_p, png_p = plot_validation_and_efe(ext, tmp_path / "val.pdf", tmp_path / "val.png")
    assert pdf_p.is_file() and pdf_p.stat().st_size > 10_000
    assert png_p is not None and png_p.is_file() and png_p.stat().st_size > 50_000


def test_simple_aqual_efe_symbolic_and_limits() -> None:
    y_s, e_s = sp.symbols("y e", positive=True)
    ae_s = e_s * (1 + e_s / 2) / (1 + e_s)
    be_s = 1 + e_s
    nu_e_s = sp.Rational(1, 2) - ae_s / y_s + sp.sqrt((sp.Rational(1, 2) - ae_s / y_s) ** 2 + be_s / y_s)
    # Exact 1D AQUAL algebraic identity: mu(x+e)*(x+e) - mu(e)*e = y
    assert sp.simplify((y_s * nu_e_s + e_s) ** 2 / (1 + y_s * nu_e_s + e_s) - e_s**2 / (1 + e_s) - y_s) == 0
    # Exact deep-EFE limit y -> 0+ and Newtonian limit y -> oo
    assert sp.simplify(sp.limit(nu_e_s, y_s, 0, "+") - (1 + e_s) ** 2 / (e_s * (2 + e_s))) == 0
    assert sp.limit(nu_e_s, y_s, sp.oo) == 1

    # Continuity at e_N -> 0+ vs. isolated simple_aest
    a0 = 1.0e-10
    gb = np.array([0.5e-10])
    iso = float(g_pred(gb, a0, "simple_aest", e_n=0.0)[0])
    aq0 = float(simple_aqual_efe(gb, a0, e_n=0.0)[0])
    aq_tiny = float(simple_aqual_efe(gb, a0, e_n=1.0e-14)[0])
    assert aq0 == pytest.approx(iso, rel=1.0e-14)
    assert aq_tiny == pytest.approx(iso, rel=1.0e-6)
    # Deep-EFE cancellation-free accuracy at y = 1e-10, e_N = 0.005
    e_n = 0.005
    e_val = 0.5 * e_n * (1.0 + math.sqrt(1.0 + 4.0 / e_n))
    expected_nu = ((1.0 + e_val) ** 2) / (e_val * (2.0 + e_val))
    gb_deep = np.array([1.0e-10 * a0])
    num_nu = float(simple_aqual_efe(gb_deep, a0, e_n=e_n)[0] / gb_deep[0])
    assert num_nu == pytest.approx(expected_nu, rel=1.0e-6)
    # g_pred dispatch parity & negative e_n guard
    assert float(g_pred(gb, a0, "simple_aqual_efe", e_n=e_n)[0]) == pytest.approx(
        float(simple_aqual_efe(gb, a0, e_n=e_n)[0]), rel=1.0e-14
    )
    with pytest.raises(ValueError, match="e_n must be >= 0"):
        simple_aqual_efe(gb, a0, e_n=-0.01)


def test_free_scatter_profile_gold_gas() -> None:
    gals, _ = load_sparc_galaxies(exclude_clamped_edge_on=True)
    gold_gas = [g for g in gals if g["eD"] / g["D"] <= 0.10 and g["fg_med"] >= 0.50]
    prof = run_free_scatter_profile(gold_gas, sig_grid=(0.04, 0.05, 0.07, 0.09), n_grid=7)
    row = prof["subsets"]["GOLD_GAS_eD_le_10pct_fg_ge_50"]
    assert 0.04 <= row["sig_int_hat_v_frac"] <= 0.09
    assert math.isfinite(row["logZ_peak"])
    r05 = next(r for r in row["rows"] if abs(r["sig_int_v_frac"] - 0.05) < 1.0e-9)
    assert row["logZ_peak"] >= r05["logZ_max"] - 1.0e-9
