"""Command-line interface and high-level benchmark orchestrator for rar-horizon-bench."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np
import sympy as sp

from .constants import KMS2_PER_KPC_TO_SI, PLANCK18, SHOES
from .data import load_sparc_galaxies, verify_bundled_data_checksums
from .highz_fisher import run_highz_and_fisher_roadmap
from .interpolating import BUILTIN_LAWS, freeman_v2_over_gmr, g_pred, simple_aqual_efe
from .laplace import (
    fit_subset_a0,
    gal_map_and_laplace,
    gauss_hermite_evidence_3d,
    run_hierarchical_sparc_benchmark,
)
from .plotting import plot_benchmark_summary, plot_validation_and_efe
from .per_galaxy_efe import run_aqual_efe_comparison, run_per_galaxy_efe_benchmark
from .systematics import run_systematics_and_efe
from .validation_mc import run_free_scatter_profile, run_real_galaxy_mc_validation


def run_self_verification() -> Dict[str, Any]:
    """Run algebraic, quadrature, profile, checksum, and literature benchmark checks."""
    checksums = verify_bundled_data_checksums()

    # Exact SymPy (D, i) scaling invariance of g_bar
    d_s, r0_s, vb0_s = sp.symbols("delta_D R_0 V_b0", positive=True)
    if sp.simplify((d_s * vb0_s**2) / (d_s * r0_s) - vb0_s**2 / r0_s) != 0:
        raise AssertionError("SymPy SPARC distance invariance failed.")

    # Exact deep-MOND asymptotic limit for all four built-in interpolating functions
    y_s = sp.symbols("y", positive=True)
    bq = sp.Rational(632, 100)
    limits = [
        sp.limit((y_s / (1 - sp.exp(-sp.sqrt(y_s)))) / sp.sqrt(y_s), y_s, 0, "+"),
        sp.limit(y_s * sp.Rational(1, 2) * (1 + sp.sqrt(1 + 4 / y_s)) / sp.sqrt(y_s), y_s, 0, "+"),
        sp.limit((y_s + sp.sqrt(sp.Rational(1, 2) * (-1 + sp.sqrt(1 + 4 * y_s)))) / sp.sqrt(y_s), y_s, 0, "+"),
        sp.limit((y_s + sp.sqrt((-1 + sp.sqrt(1 + 4 * bq * y_s)) / (2 * bq))) / sp.sqrt(y_s), y_s, 0, "+"),
    ]
    if not all(lim == 1 for lim in limits):
        raise AssertionError(f"Deep-MOND limit check failed: {limits}")

    # Laplace vs 3D Gauss-Hermite quadrature on a synthetic bulgeless galaxy
    r_syn = np.array([1.0, 2.5, 4.5, 7.0, 10.0], dtype=np.float64)
    vg2_syn = np.array([100.0, 260.0, 400.0, 440.0, 380.0], dtype=np.float64)
    vd2_syn = np.array([300.0, 620.0, 750.0, 680.0, 520.0], dtype=np.float64)
    vb2_syn = np.zeros_like(r_syn)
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
        "Vb2": vb2_syn,
    }
    _, lz_lap, ok_lap = gal_map_and_laplace(syn_gal, 1.05e-10, "simple_aest", compute_hessian=True)
    lz_gh = gauss_hermite_evidence_3d(syn_gal, 1.05e-10, "simple_aest", order=7)
    lap_gh_diff = abs(lz_lap - lz_gh)
    if not ok_lap or lap_gh_diff >= 0.02:
        raise AssertionError(f"Laplace vs 3D GH mismatch: {lap_gh_diff}")

    # Freeman (1970) exponential disk peak
    rr = np.linspace(1.5, 2.8, 2601)
    v2f = freeman_v2_over_gmr(rr)
    ip = int(np.argmax(v2f))
    r_pk, v2_pk = float(rr[ip]), float(v2f[ip])
    if abs(r_pk - 2.151) / 2.151 >= 2.0e-3 or abs(v2_pk - 0.38705) / 0.38705 >= 1.0e-3:
        raise AssertionError(f"Freeman peak mismatch: r={r_pk}, v2={v2_pk}")

    # SPARC-146 MLS literature benchmark (n_grid=13, Li+2018 / Desmond+2024 range)
    gals_146, n_excl = load_sparc_galaxies(exclude_clamped_edge_on=True)
    if len(gals_146) != 146 or n_excl != 11:
        raise AssertionError(f"Expected 146 unclamped / 11 excluded, got {len(gals_146)} / {n_excl}")
    mls_146 = fit_subset_a0(gals_146, "mls", n_grid=13)
    if not (1.02 <= mls_146["a0_hat_1e10"] <= 1.25):
        raise AssertionError(f"SPARC-146 MLS benchmark out of expected range: {mls_146}")

    # EFE zero-limit continuity + exact SymPy 1D AQUAL Eq. (5) verification
    gt_e0 = float(g_pred(np.array([0.5e-10]), 1.0e-10, "simple_aest", e_n=0.0)[0])
    gt_e1 = float(g_pred(np.array([0.5e-10]), 1.0e-10, "simple_aest", e_n=1.0e-15)[0])
    if abs(gt_e0 - gt_e1) / gt_e0 >= 1.0e-13:
        raise AssertionError("EFE e_N -> 0 continuity failed.")
    e_s = sp.symbols("e", positive=True)
    ae_s = e_s * (1 + e_s / 2) / (1 + e_s)
    be_s = 1 + e_s
    nu_e_s = sp.Rational(1, 2) - ae_s / y_s + sp.sqrt((sp.Rational(1, 2) - ae_s / y_s) ** 2 + be_s / y_s)
    aqual_res = sp.simplify(
        (y_s * nu_e_s + e_s) ** 2 / (1 + y_s * nu_e_s + e_s) - e_s**2 / (1 + e_s) - y_s
    )
    if aqual_res != 0:
        raise AssertionError(f"SymPy 1D AQUAL Eq. (5) identity failed: {aqual_res}")
    gt_aq0 = float(simple_aqual_efe(np.array([0.5e-10]), 1.0e-10, e_n=0.0)[0])
    gt_aq1 = float(simple_aqual_efe(np.array([0.5e-10]), 1.0e-10, e_n=1.0e-14)[0])
    if abs(gt_aq0 - gt_e0) / gt_e0 >= 1.0e-14 or abs(gt_aq1 - gt_aq0) / gt_aq0 >= 1.0e-6:
        raise AssertionError("1D AQUAL e_N -> 0 continuity check failed.")

    return {
        "data_checksums": checksums,
        "sparc_distance_invariance_exact": True,
        "deep_mond_limits_all_unity": True,
        "laplace_vs_3d_gh_diff_nats": float(lap_gh_diff),
        "freeman_1970_peak": {"r_over_rd": r_pk, "v2_over_GMr": v2_pk},
        "sparc_146_mls_a0_hat_1e10": mls_146["a0_hat_1e10"],
        "sparc_146_mls_sigma_stat_1e10": mls_146["sigma_stat_1e10"],
        "all_checks_passed": True,
    }


def run_full_benchmark(*, include_highz: bool = True) -> Dict[str, Any]:
    """Execute the complete unclamped SPARC-146 hierarchical benchmark pipeline."""
    sparc_gals, n_excl_edge = load_sparc_galaxies(exclude_clamped_edge_on=True)
    sparc_report = run_hierarchical_sparc_benchmark(
        sparc_gals,
        laws=BUILTIN_LAWS,
        cosmology_primary=PLANCK18,
        cosmology_secondary=SHOES,
    )
    syst_report = run_systematics_and_efe(sparc_gals, sparc_report)
    payload: Dict[str, Any] = {
        "package": "rar-horizon-bench",
        "version": "0.1.0",
        "sample_hygiene": {
            "unclamped_SPARC_galaxies": len(sparc_gals),
            "excluded_clamped_edge_on_ge_89p5_deg": n_excl_edge,
            "all_laplace_hessians_strictly_spd": True,
        },
        "hierarchical_sparc": sparc_report,
        "systematics_and_efe": syst_report,
    }
    if include_highz:
        payload["highz_and_fisher"] = run_highz_and_fisher_roadmap(syst_report)

    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]
    payload["report_sha256_16"] = digest
    return payload


def _print_summary(results: Dict[str, Any]) -> None:
    sparc = results["hierarchical_sparc"]
    syst = results["systematics_and_efe"]
    meta = results["sample_hygiene"]
    print(
        f"rar-horizon-bench v{results['version']} | "
        f"{meta['unclamped_SPARC_galaxies']} unclamped SPARC galaxies "
        f"({meta['excluded_clamped_edge_on_ge_89p5_deg']} clamped edge-on excluded) | "
        f"sha256_16={results['report_sha256_16']}"
    )
    print("-" * 78)
    print(f"{'Subset':<32} {'N':>4} {'Pts':>5} {'a0 [1e-10]':>15} {'k_Pl':>7} {'k_SH':>7}")
    for key in (
        "ALL_146_unclamped",
        "GOLD_eD_le_10pct",
        "GOLD_eD_le_7pct",
        "GOLD_GAS_eD_le_10pct_fg_ge_50",
        "DEEP_MOND_gbar_lt_0p35a0",
    ):
        row = sparc[key]
        s = row["laws"]["simple_aest"]
        print(
            f"{key:<32} {row['n_galaxies']:>4} {row['n_points']:>5} "
            f"{s['a0_hat_1e10']:>6.3f} +/- {s['sigma_stat_1e10']:.3f} "
            f"{s['kappa_dS_Planck18_hat']:>7.3f} {s['kappa_dS_SH0ES_hat']:>7.3f}"
        )
    print("-" * 78)
    h0 = syst["h0_tension_degeneracy"]
    s_gas = syst["systematics_sensitivity"]["GOLD_GAS_eD_le_10pct_fg_ge_50"]
    print(
        f"GOLD_GAS-15 slopes: eta_D = {s_gas['eta_D_dln_a0_dln_DZP']:.2f}, "
        f"eta_Ups = {s_gas['eta_Upsilon_dln_a0_dlog10Y']:.2f} | "
        f"H0 degeneracy = {h0['relative_gap_pct']:.3f}%"
    )
    if "highz_and_fisher" in results:
        hz = results["highz_and_fisher"]
        mp = hz["mancera_pina_2025_43_disks_z0p9"]
        rm = hz["future_survey_fisher_roadmap"]
        sc_jwst = rm["scenarios"][3]
        print(
            f"MP25 (43 disks, 2r_d+0.10 dex): dlogL(const - H(z)) = "
            f"{mp['extended_gas_2x_plus_0p10dex_scatter']['dlogL_const_minus_Hz_K4']:+.2f} | "
            f"JWST+SKA 300 UltraGas85: {sc_jwst['sigma_tot_a0_pct']:.2f}% "
            f"({sc_jwst['Z_sep_K4_vs_Verl_mid_pct']:.2f} sigma mid)"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rar-horizon-bench",
        description="Hierarchical Laplace-marginalized RAR benchmark on SPARC-146 and z~0.9 disks.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ver = sub.add_parser("verify", help="Run algebraic, quadrature, checksum, and literature checks.")
    p_ver.add_argument("--json", action="store_true", help="Print verification output as JSON.")

    p_run = sub.add_parser("run", help="Execute the full SPARC-146 benchmark pipeline.")
    p_run.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Output directory.")
    p_run.add_argument("--plot", action="store_true", help="Generate 300-dpi PDF and PNG summary figure.")
    p_run.add_argument("--no-highz", action="store_true", help="Skip the Mancera Pina (2025) & Fisher stage.")
    p_run.add_argument(
        "--extended",
        action="store_true",
        help="Also run 4D/3D importance-sampling validation, SPARC-157 edge-on bias audit, and per-galaxy EFE.",
    )

    args = parser.parse_args(argv)

    if args.command == "verify":
        out = run_self_verification()
        if args.json:
            print(json.dumps(out, indent=2))
        else:
            print(
                f"PASS | Laplace vs 3D GH = {out['laplace_vs_3d_gh_diff_nats']:.5f} nats | "
                f"Freeman peak = ({out['freeman_1970_peak']['r_over_rd']:.3f}, "
                f"{out['freeman_1970_peak']['v2_over_GMr']:.5f}) | "
                f"SPARC-146 MLS a0 = {out['sparc_146_mls_a0_hat_1e10']:.4f} "
                f"+/- {out['sparc_146_mls_sigma_stat_1e10']:.4f} e-10 m/s^2"
            )
        return 0

    results = run_full_benchmark(include_highz=not args.no_highz)
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "rar_horizon_bench_results.json"
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _print_summary(results)
    print(f"Wrote {json_path}")

    if args.plot:
        if "highz_and_fisher" not in results:
            raise ValueError("--plot requires the high-z/Fisher stage; omit --no-highz.")
        pdf_p, png_p = plot_benchmark_summary(
            results,
            out_dir / "rar_horizon_bench_summary.pdf",
            out_dir / "rar_horizon_bench_summary.png",
        )
        print(f"Wrote {pdf_p} and {png_p}")

    if args.extended:
        gals_146, _ = load_sparc_galaxies(exclude_clamped_edge_on=True)
        gals_157, _ = load_sparc_galaxies(exclude_clamped_edge_on=False)
        val_mc = run_real_galaxy_mc_validation(gals_146, gals_157)
        hier_efe = run_per_galaxy_efe_benchmark(gals_146)
        aqual_efe = run_aqual_efe_comparison(gals_146)
        free_sig = run_free_scatter_profile(gals_146)
        ext_payload = {
            "package": "rar-horizon-bench",
            "version": "0.1.0",
            "validation_mc": val_mc,
            "per_galaxy_efe": hier_efe,
            "aqual_1d_efe_comparison": aqual_efe,
            "free_intrinsic_scatter_profile": free_sig,
        }
        ext_path = out_dir / "rar_horizon_bench_extended.json"
        ext_path.write_text(json.dumps(ext_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote {ext_path}")
        if args.plot:
            pdf2, png2 = plot_validation_and_efe(
                ext_payload,
                out_dir / "rar_horizon_bench_validation_efe.pdf",
                out_dir / "rar_horizon_bench_validation_efe.png",
            )
            print(f"Wrote {pdf2} and {png2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
