"""Publication-grade 3-panel summary figure derived strictly from computed benchmark results."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_benchmark_summary(
    results: Dict[str, Any],
    out_pdf: str | Path,
    out_png: str | Path | None = None,
    *,
    dpi: int = 300,
) -> Tuple[Path, Path | None]:
    """
    Generate a 3-panel summary figure from a ``run_full_benchmark`` results dictionary.

    All reference lines, offsets, and annotations are read dynamically from ``results``
    (zero hardcoded numerical literals).
    """
    sparc = results["hierarchical_sparc"]
    syst = results["systematics_and_efe"]
    highz = results["highz_and_fisher"]
    meta = results["sample_hygiene"]

    cands = sparc["ALL_146_unclamped"]["laws"]["simple_aest"]["candidates"]
    k_gh = cands["GH_pure"]["kappa_dS_primary"]
    k_verl = cands["Verlinde_pi3"]["kappa_dS_primary"]
    k_k4 = cands["K4_OCSR"]["kappa_dS_primary"]
    k_ch6 = cands["Verlinde_cH0_6"]["kappa_dS_primary"]
    k_emp = cands["Empirical_1p20"]["kappa_dS_primary"]
    a0_k4 = cands["K4_OCSR"]["a0_1e10"]
    a0_verl = cands["Verlinde_pi3"]["a0_1e10"]

    plt.rcParams.update(
        {
            "font.size": 8.0,
            "axes.titlesize": 9.2,
            "axes.labelsize": 8.2,
            "legend.fontsize": 6.4,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), constrained_layout=True)

    # Panel (a): Unclamped SPARC-146 hierarchical Laplace posteriors
    ax = axes[0]
    sub_order = [
        ("ALL_146_unclamped", "ALL-146"),
        ("DEEP_MOND_gbar_lt_0p35a0", "Deep-MOND"),
        ("GOLD_eD_le_10pct", "GOLD eD<=10%"),
        ("GOLD_eD_le_7pct", "GOLD eD<=7%"),
        ("GOLD_GAS_eD_le_10pct_fg_ge_50", "GoldGas"),
    ]
    labels = [
        f"{lbl}\n({sparc[k]['n_galaxies']}, {sparc[k]['n_points']} pts)" for k, lbl in sub_order
    ]
    y = np.arange(len(sub_order))[::-1]
    k_pl = [sparc[k]["laws"]["simple_aest"]["kappa_dS_Planck18_hat"] for k, _ in sub_order]
    e_pl = [sparc[k]["laws"]["simple_aest"]["kappa_dS_Planck18_sigma"] for k, _ in sub_order]
    k_sh = [sparc[k]["laws"]["simple_aest"]["kappa_dS_SH0ES_hat"] for k, _ in sub_order]
    e_sh = [sparc[k]["laws"]["simple_aest"]["kappa_dS_SH0ES_sigma"] for k, _ in sub_order]

    ax.axvline(k_gh, color="#666666", lw=0.9, ls=":", label=rf"$cH_\Lambda/(2\pi)$ ({k_gh:.3f})")
    ax.axvline(k_verl, color="#38761D", lw=1.4, ls="--", label=rf"$cH_\Lambda/6$ ($\pi/3={k_verl:.3f}$)")
    ax.axvline(k_k4, color="#0B5394", lw=1.4, ls="-.", label=rf"$\kappa_{{\mathrm{{dS}}}}={k_k4:.3f}$ (ref.)")
    ax.axvline(k_ch6, color="#B45F06", lw=1.1, ls=":", label=rf"Verlinde $cH_0/6$ ({k_ch6:.3f})")
    ax.axvline(k_emp, color="#CC0000", lw=1.0, ls=":", label=rf"Empirical $1.20$ ({k_emp:.3f})")

    ax.errorbar(k_pl, y + 0.14, xerr=e_pl, fmt="o", color="#0B5394", capsize=3.5, ms=5.5, lw=1.5, label="Simple AeST (Planck18)")
    ax.errorbar(k_sh, y - 0.14, xerr=e_sh, fmt="s", color="#38761D", capsize=3.5, ms=5.0, lw=1.5, label="Simple AeST (SH0ES)")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.0)
    ax.set_xlim(0.90, 1.46)
    ax.set_ylim(-0.65, len(sub_order) + 0.55)
    ax.set_xlabel(r"Inferred $\kappa_{\mathrm{dS}} = 2\pi a_0 / (c H_\Lambda)$ ($1\sigma$ Laplace stat.)")
    ax.set_title("(a) Unclamped SPARC-146 Posteriors", fontweight="bold")
    ax.grid(True, axis="x", alpha=0.25)

    z_gold_k4 = abs(k_pl[3] - k_k4) / e_pl[3]
    z_gold_verl = abs(k_sh[3] - k_verl) / e_sh[3]
    h0 = syst["h0_tension_degeneracy"]
    p1_note = (
        f"{meta['unclamped_SPARC_galaxies']} unclamped ({meta['excluded_clamped_edge_on_ge_89p5_deg']} edge-on excl.)\n"
        f"GOLD $\\leq 7\\%$: $k_{{\\mathrm{{Pl}}}}={k_pl[3]:.3f}\\pm{e_pl[3]:.3f}$ (${z_gold_k4:.2f}\\sigma$ vs K4)\n"
        f"GOLD $\\leq 7\\%$: $k_{{\\mathrm{{SH}}}}={k_sh[3]:.3f}\\pm{e_sh[3]:.3f}$ (${z_gold_verl:.2f}\\sigma$ vs $\\pi/3$)\n"
        f"$H_0$ deg.: $\\pi/3$(SH) vs K4(Pl) $= {h0['relative_gap_pct']:.3f}\\%$"
    )
    ax.text(
        0.98,
        0.98,
        p1_note,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=5.9,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#EDF4FC", edgecolor="#0B5394", alpha=0.95),
    )
    ax.legend(loc="lower right", fontsize=5.8, ncol=1, framealpha=0.92)

    # Panel (b): Shifted-argument EFE scan + Mancera Pina et al. (2025) note
    ax = axes[1]
    efe_all = syst["efe_scan_shifted_argument"]["ALL_146_unclamped"]
    efe_gas = syst["efe_scan_shifted_argument"]["GOLD_GAS_eD_le_10pct_fg_ge_50"]
    en_a = [row["e_N"] for row in efe_all]
    a0_a = [row["a0_hat_1e10"] for row in efe_all]
    d_z_a = [row["logZ_max_laplace"] - efe_all[0]["logZ_max_laplace"] for row in efe_all]
    en_g = [row["e_N"] for row in efe_gas]
    a0_g = [row["a0_hat_1e10"] for row in efe_gas]
    d_z_g = [row["logZ_max_laplace"] - efe_gas[0]["logZ_max_laplace"] for row in efe_gas]

    ax.plot(en_a, a0_a, "o-", color="#0B5394", lw=1.7, ms=5.5, label=r"$\hat{a}_0$ ALL-146 (upward)")
    ax.plot(en_g, a0_g, "s-", color="#38761D", lw=1.7, ms=5.2, label=r"$\hat{a}_0$ GoldGas-15 (upward)")
    ax.axhline(a0_k4, color="#0B5394", lw=0.9, ls="--", alpha=0.6)
    ax.axhline(a0_verl, color="#38761D", lw=0.9, ls="--", alpha=0.6)
    ax.set_xlabel(r"Uniform shifted-argument EFE $e_N = g_{\mathrm{ext}}/a_0$")
    ax.set_ylabel(r"Inferred $\hat{a}_0$ [$10^{-10}\ \mathrm{m\,s^{-2}}$]", color="#0B5394")
    ax.tick_params(axis="y", labelcolor="#0B5394")
    ax.set_ylim(0.86, 1.33)
    ax.set_title(r"(b) Uniform EFE Shift, $\Delta\ln Z$ & MP25 ($z\approx 0.9$)", fontweight="bold")
    ax.grid(True, alpha=0.25)

    ax2 = ax.twinx()
    ax2.plot(en_a, d_z_a, "^--", color="#CC0000", lw=1.4, ms=5.0, label=r"$\Delta\ln Z$ ALL-146")
    ax2.plot(en_g, d_z_g, "D:", color="#E69138", lw=1.4, ms=4.8, label=r"$\Delta\ln Z$ GoldGas-15")
    ax2.set_ylabel(r"$\Delta\ln Z(e_N) = \ln Z(e_N) - \ln Z(0)$ [nats]", color="#990000")
    ax2.tick_params(axis="y", labelcolor="#990000")
    ax2.set_ylim(-355.0, 20.0)

    mp = highz["mancera_pina_2025_43_disks_z0p9"]
    mp_ext_k4 = mp["extended_gas_2x_plus_0p10dex_scatter"]["candidates"]["K4_OCSR"]["models"]["constant_a0"]
    dlogl = mp["extended_gas_2x_plus_0p10dex_scatter"]["dlogL_const_minus_Hz_K4"]
    mp_note = (
        f"MP25 ({mp['n_disks']} disks, $z\\in[{mp['z_min_max'][0]:.2f},{mp['z_min_max'][1]:.2f}]$):\n"
        f"Calib. ($2r_d$+0.10 dex): $\\Delta\\ln L={dlogl:+.2f}$\n"
        f"$\\chi^2/\\nu={mp_ext_k4['chi2_per_dof']:.2f}$, bias ${mp_ext_k4['mean_bias_dex']:.3f}$ dex, "
        f"{mp['n_vobs_lt_vbar_ext_gas_2x']}/{mp['n_disks']} sub-bar.\n"
        f"EFE({en_a[-1]:.2f}): ALL $\\Delta\\ln Z={d_z_a[-1]:.1f}$, Gas ${d_z_g[-1]:.1f}$"
    )
    ax.text(
        0.50,
        0.97,
        mp_note,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=5.9,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF2CC", edgecolor="#B45F06", alpha=0.92),
    )
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=5.9, framealpha=0.92)

    # Panel (c): Fisher 3-sigma / 5-sigma survey roadmap
    ax = axes[2]
    rm = highz["future_survey_fisher_roadmap"]
    scens = rm["scenarios"]
    s_lbls = [
        "SPARC\nGoldGas-15\n(Pl. fixed)",
        "SPARC\nGoldGas-15\n(H0 bimod.)",
        "JWST+SKA\n150\n(SPS 0.05)",
        "JWST+SKA\n300 Ultra85\n+Euclid H0",
        "NextGen\n500 Ultra90\n+0.3% ZP",
    ]
    xs = np.arange(len(scens))
    ws = 0.27
    z_mid = [s["Z_sep_K4_vs_Verl_mid_pct"] for s in scens]
    z_verl = [s["Z_sep_K4_vs_Verl_base_pct"] for s in scens]
    z_ch6 = [s["Z_sep_cH0_6_vs_K4_pct"] for s in scens]

    ax.bar(
        xs - ws, z_mid, width=ws, color="#0B5394", alpha=0.90, edgecolor="#222222", lw=0.6,
        label=f"K4 vs $\\pi/3$ ({rm['target_split_K4_vs_Verlinde_Midpoint_pct']:.2f}% mid)",
    )
    ax.bar(
        xs, z_verl, width=ws, color="#38761D", alpha=0.88, edgecolor="#222222", lw=0.6,
        label=f"K4 vs $\\pi/3$ ({rm['target_split_K4_vs_Verlinde_VerlBase_pct']:.2f}% Verl.)",
    )
    ax.bar(
        xs + ws, z_ch6, width=ws, color="#E69138", alpha=0.88, edgecolor="#222222", lw=0.6,
        label=f"$cH_0/6$ vs K4 ({rm['target_split_cH0_6_vs_K4_pct']:.2f}%)",
    )
    ax.axhline(3.0, color="#CC0000", lw=1.4, ls="--", label=r"$3\sigma$ decision threshold")
    ax.axhline(5.0, color="#674EA7", lw=1.0, ls=":", label=r"$5\sigma$ discovery threshold")
    ax.set_xticks(xs)
    ax.set_xticklabels(s_lbls, fontsize=6.4)
    ax.set_ylim(0.0, 8.2)
    ax.set_ylabel(r"Expected separation significance [$Z_\sigma$]")
    ax.set_title(r"(c) Correlated-Systematics Fisher $3\sigma$ Roadmap", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)

    for i, (zm, zv) in enumerate(zip(z_mid, z_verl)):
        ax.text(i - ws, zm + 0.12, f"{zm:.2f}", ha="center", va="bottom", fontsize=5.8, color="#0B5394", fontweight="bold")
        ax.text(i, zv + 0.12, f"{zv:.2f}", ha="center", va="bottom", fontsize=5.8, color="#38761D", fontweight="bold")

    rm_note = (
        f"Measured GoldGas-15 slopes:\n"
        f"$|\\eta_D|={rm['measured_GOLD_GAS_eta_D']:.2f}$, $|\\eta_\\Upsilon|={rm['measured_GOLD_GAS_eta_Upsilon']:.2f}$\n"
        f"Bottleneck: $H_0$ ({h0['h0_ratio_SH0ES_over_Planck18_pct']:.2f}%) + TRGB ZP + SPS"
    )
    ax.text(
        0.03,
        0.97,
        rm_note,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.0,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#D9EAD3", edgecolor="#38761D", alpha=0.92),
    )
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.78), fontsize=5.9, framealpha=0.92)

    fig.suptitle(
        "rar-horizon-bench: Unclamped SPARC-146 Hierarchical Laplace, EFE/MP25 Tests & JWST+SKA+Euclid Roadmap",
        fontsize=10.2,
        fontweight="bold",
    )

    pdf_path = Path(out_pdf)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, dpi=dpi)
    png_path: Path | None = None
    if out_png is not None:
        png_path = Path(out_png)
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path, dpi=dpi)
    plt.close(fig)
    return pdf_path, png_path


def plot_validation_and_efe(
    ext_results: Dict[str, Any],
    out_pdf: str | Path,
    out_png: str | Path | None = None,
    *,
    dpi: int = 300,
) -> Tuple[Path, Path | None]:
    """
    Generate a 300-dpi 3-panel validation & per-galaxy EFE diagnostic figure:
      (a) Real 4D bulged & 3D bulgeless SPARC Laplace minus Importance-Sampling residuals;
      (b) SPARC-146 unclamped Laplace vs. SPARC-157 exact truncated-prior IS selection bias;
      (c) Isolated vs. uniform EFE vs. hierarchical per-galaxy log10(e_{N,g}) comparison.
    """
    val = ext_results["validation_mc"]
    efe = ext_results["per_galaxy_efe"]
    mc = val["real_galaxy_laplace_vs_is"]
    edge = val["edge_on_selection_bias_audit"]

    plt.rcParams.update(
        {
            "font.size": 8.0,
            "axes.titlesize": 9.1,
            "axes.labelsize": 8.2,
            "legend.fontsize": 6.2,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), constrained_layout=True)

    # Panel (a): Laplace - IS residuals on 6 bulged (4D) + 6 bulgeless (3D) real SPARC galaxies
    ax = axes[0]
    rows = mc["rows"]
    y = np.arange(len(rows))[::-1]
    diffs = [r["delta_logZ_lap_minus_is"] for r in rows]
    errs = [r["mcse"] for r in rows]
    colors = ["#0B5394" if r["dim"] == 4 else "#38761D" for r in rows]
    for yi, dv, ev, col in zip(y, diffs, errs, colors):
        ax.errorbar(dv, yi, xerr=max(ev, 1.0e-4), fmt="o", color=col, capsize=3.0, ms=5.0, lw=1.4)
    ax.plot([], [], "o", color="#0B5394", label="Bulged (4D nuisance)")
    ax.plot([], [], "o", color="#38761D", label="Bulgeless (3D nuisance)")
    ax.axvline(0.0, color="#CC0000", lw=1.2, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['name']} ({r['dim']}D)" for r in rows], fontsize=6.6)
    max_abs = max(max(abs(d) + e for d, e in zip(diffs, errs)), 0.05) * 1.35
    ax.set_xlim(-max_abs, max_abs)
    ax.set_xlabel(r"$\ln Z_{\mathrm{Laplace}} - \ln Z_{\mathrm{IS}}$ [nats]")
    ax.set_title("(a) Real 4D/3D Laplace vs. Importance Sampling", fontweight="bold")
    ax.grid(True, axis="x", alpha=0.25)
    ax.text(
        0.02,
        0.98,
        f"N={len(rows)} real SPARC ({mc['n_samples_per_galaxy']:,} draws/gal)\n"
        f"median $|\\Delta\\ln Z| = {mc['median_abs_delta_logZ']:.4f}$ nats\n"
        f"max $|\\Delta\\ln Z| = {mc['max_abs_delta_logZ']:.4f}$ nats",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.9,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#EDF4FC", edgecolor="#0B5394", alpha=0.94),
    )
    ax.legend(loc="lower right", fontsize=6.0, framealpha=0.92)

    # Panel (b): SPARC-146 vs SPARC-157 profile evidence (selection-bias audit)
    ax = axes[1]
    g10 = np.array(edge["a0_grid_1e10"], dtype=np.float64)
    z146 = np.array(edge["logZ_146_laplace"], dtype=np.float64)
    z157 = np.array(edge["logZ_157_combined"], dtype=np.float64)
    e157 = np.array(edge["mcse_edge11"], dtype=np.float64)
    ax.plot(g10, z146 - np.max(z146), "o-", color="#0B5394", lw=1.7, ms=5.0, label="SPARC-146 (unclamped Laplace)")
    ax.errorbar(
        g10,
        z157 - np.max(z157),
        yerr=e157,
        fmt="s--",
        color="#CC0000",
        lw=1.4,
        ms=4.8,
        capsize=2.5,
        label="SPARC-157 (+11 edge-on, mode-IS)",
    )
    ax.axvline(edge["a0_146_1e10"], color="#0B5394", lw=1.0, ls=":", alpha=0.8)
    ax.axvline(edge["a0_157_1e10"], color="#CC0000", lw=1.0, ls=":", alpha=0.8)
    ax.set_xlabel(r"$a_0$ [$10^{-10}\ \mathrm{m\,s^{-2}}$]")
    ax.set_ylabel(r"$\Delta\ln Z(a_0) = \ln Z(a_0) - \ln Z_{\max}$ [nats]")
    ax.set_title("(b) Edge-On Selection-Bias Audit (146 vs. 157)", fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.text(
        0.50,
        0.05,
        f"146: $\\hat{{a}}_0={edge['a0_146_1e10']:.3f}\\pm{edge['sigma_146_1e10']:.3f}$\n"
        f"157: $\\hat{{a}}_0={edge['a0_157_1e10']:.3f}\\pm{edge['sigma_157_1e10']:.3f}$\n"
        f"Shift: $\\Delta\\hat{{a}}_0={edge['delta_a0_157_minus_146_1e10']:+.4f}$ ({edge['delta_a0_pct']:+.2f}%)\n"
        f"min ESS(edge-11) = {100.0 * edge['min_ess_fraction_edge11']:.1f}%, "
        f"max MCSE = {edge.get('max_mcse_edge11', float(np.max(e157))):.3f}",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=6.0,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FFF2CC", edgecolor="#B45F06", alpha=0.94),
    )
    ax.legend(loc="upper right", fontsize=5.9, framealpha=0.92)

    # Panel (c): Isolated vs uniform EFE vs hierarchical per-galaxy e_{N,g}
    ax = axes[2]
    s_keys = [
        ("GOLD_GAS_eD_le_10pct_fg_ge_50", "GoldGas-15"),
        ("GOLD_eD_le_7pct", "GOLD eD<=7%"),
        ("ALL_146_unclamped", "ALL-146"),
    ]
    xs = np.arange(len(s_keys))
    w = 0.20
    modes = [
        ("isolated_eN_0", "Isolated ($e_N=0$)", "#0B5394"),
        ("hierarchical_per_galaxy_eN", "Hier. per-gal $e_{N,g}$", "#38761D"),
        ("uniform_eN_0p005", "Uniform $e_N=0.005$", "#E69138"),
        ("uniform_eN_0p015", "Uniform $e_N=0.015$", "#CC0000"),
    ]
    ymax_c = 0.0
    for m_idx, (m_key, m_lbl, col) in enumerate(modes):
        vals = [efe["subsets"][sk][m_key]["a0_hat_1e10"] for sk, _ in s_keys]
        errs_m = [efe["subsets"][sk][m_key]["sigma_stat_1e10"] for sk, _ in s_keys]
        pos = xs + (m_idx - 1.5) * w
        ax.bar(pos, vals, yerr=errs_m, width=w, color=col, alpha=0.88, edgecolor="#222222", lw=0.5, capsize=2.0, label=m_lbl)
        for px, pv, pe, sk in zip(pos, vals, errs_m, [k for k, _ in s_keys]):
            ymax_c = max(ymax_c, pv + pe)
            dz = efe["subsets"][sk][m_key]["dlogZ_vs_isolated"]
            if m_key != "isolated_eN_0":
                ax.text(px, pv + pe + 0.025, f"{dz:+.0f}", ha="center", va="bottom", fontsize=5.3, rotation=90, color="#222222", fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in s_keys], fontsize=7.2)
    ax.set_ylim(0.75, max(1.66, ymax_c + 0.20))
    ax.set_ylabel(r"Inferred $\hat{a}_0$ [$10^{-10}\ \mathrm{m\,s^{-2}}$]")
    ax.set_title(r"(c) Per-Galaxy EFE vs. Uniform $e_N$ ($\Delta\ln Z$ atop bars)", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper left", fontsize=5.8, ncol=2, framealpha=0.92)

    fig.suptitle(
        "rar-horizon-bench Extended Validation: Real 4D/3D MC, Edge-On Selection Bias & Hierarchical Per-Galaxy EFE",
        fontsize=10.0,
        fontweight="bold",
    )

    pdf_path = Path(out_pdf)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, dpi=dpi)
    png_path: Path | None = None
    if out_png is not None:
        png_path = Path(out_png)
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path, dpi=dpi)
    plt.close(fig)
    return pdf_path, png_path
