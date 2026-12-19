---
title: 'rar-horizon-bench: A model-agnostic Python package for hierarchical Laplace RAR inference, systematics decomposition, and horizon-scale survey forecasting'
tags:
  - Python
  - astronomy
  - astrophysics
  - galaxy rotation curves
  - radial acceleration relation
  - Bayesian inference
  - external field effect
authors:
  - name: József Olcsák
    orcid: 0009-0003-7311-6522
    affiliation: 1
affiliations:
  - name: Independent Researcher, Hungary
    index: 1
date: 18 December 2026
bibliography: paper.bib
---

# Summary

`rar-horizon-bench` is an open-source, MIT-licensed Python package for reproducible hierarchical Bayesian inference of the Radial Acceleration Relation (RAR) on public galaxy rotation-curve datasets. Rather than targeting a single modified-gravity or dark-matter parametrization, it provides a modular, model-agnostic benchmark harness: researchers can compare built-in interpolating laws (`mls`, `simple_aest`, `quad_b1`, `quad_b6p32`) or supply any custom callable `g_tot(g_b, a0, e_n)`, specify arbitrary flat $\Lambda\mathrm{CDM}$ cosmologies $(H_0, \Omega_m, \Omega_\Lambda)$, and evaluate any catalog of acceleration-scale candidates $a_0$ (including Verlinde's $cH_0/6$ emergent-gravity benchmark [@Verlinde2017; @Lelli2017], its de Sitter-only variant $cH_\Lambda/6 = (\pi/3)\,a_{\mathrm{GH}}$, Milgrom's empirical $1.20 \times 10^{-10}\;\mathrm{m\,s^{-2}}$ [@Milgrom1983], and an illustrative geometric test candidate $\kappa_{\mathrm{dS}} = 5\pi\sqrt{3}/24 \approx 1.1336$ [@Olcsak2026]).

The package bundles checksum-verified copies of the public SPARC rotation-curve catalog [@Lelli2016] (whose individual-galaxy RAR fitting framework was established by @Li2018) and the 43 $z \approx 0.9$ JWST/HST rotating disks from Table B1 of @ManceraPina2026, along with a command-line interface (`rar-horizon-bench`), automated verification suite, walkthrough notebook, and 300-dpi figure generators whose reference lines and annotations are computed dynamically from the output JSON.

# Statement of Need

Comparing empirical estimates of the galactic acceleration scale $a_0$ against cosmological horizon scales $a_{\mathrm{GH}} = cH_\Lambda/(2\pi)$ [@GibbonsHawking1977; @Milgrom1999] is sensitive to four methodological details that are easily obscured in point-estimate fits:

1. **Boundary-clamped edge-on inclinations:** In the standard quality-selected SPARC sample ($Q \in \{1,2\}$, $i \ge 30^\circ$, 157 galaxies), 11 edge-on galaxies lie at $i \ge 89.5^\circ$ where hard inclination bounds violate the interior-mode assumption of Laplace approximations and yield non-positive-definite Hessians (e.g., `UGC07125`).
2. **Coherent systematic error propagation:** Global distance zero-point and stellar population synthesis (SPS) mass-to-light shifts correlate across every galaxy in a sample, creating steep sensitivity slopes ($\eta_D$, $\eta_\Upsilon$) that cap statistical gains from sample size alone.
3. **Hubble-tension degeneracy:** Mapping measured $a_0$ to the dimensionless ratio $\kappa_{\mathrm{dS}} = 2\pi a_0/(cH_\Lambda)$ directly inherits the $8.43\%$ discrepancy between *Planck* 2018 [@Planck2020] and SH0ES [@Riess2022] $H_0$, producing a $0.165\%$ overlap between the de Sitter-only variant $cH_\Lambda/6$ ($\kappa_{\mathrm{dS}}=\pi/3$) under SH0ES and $\kappa_{\mathrm{dS}}=1.1336$ under *Planck* 2018.
4. **Uniform versus heterogeneous external fields (EFE):** While uniform isotropic EFE shifts suppress Bayesian evidence across SPARC, galaxy-by-galaxy environmental variations motivated by cosmic-web reconstructions [@Chae2020; @Chae2021] substantially alter both evidence and inferred $\hat{a}_0$.

Full Hamiltonian Monte Carlo pipelines [@Desmond2023] remain the benchmark method for global joint inference, but they are computationally heavy for rapid ablation tests across interpolating laws, cosmology priors, and survey forecasts. `rar-horizon-bench` fills the need for a fast, deterministic, warning-clean, and independently audited benchmark tool that exposes all four diagnostics in a single reproducible command.

# Software Design and Validation

The package follows a clean `src/` layout using `numpy`, `scipy`, `sympy`, and `matplotlib`, with zero hardcoded paths and continuous integration verified on Python 3.10, 3.11, and 3.12:

- **`constants.py` and `interpolating.py`:** SI constants, configurable `Cosmology` dataclasses, candidate registries, overflow-safe thin exponential disk curves [@Freeman1970] using exponentially scaled Bessel functions (`i0e`, `i1e`, `k0e`, `k1e`), built-in [@McGaugh2016; @FamaeyBinney2005] or user-callable interpolating functions with explicit `e_n >= 0` validation, and the exact cancellation-free 1D AQUAL external-field law `simple_aqual_efe` [@FamaeyMcGaugh2012; @Chae2020].
- **`data.py`:** SHA-256-checked dataset loaders for SPARC (with configurable inclination, quality-tier, and velocity-error filters) and @ManceraPina2026 Table B1.
- **`laplace.py`:** Normalized negative log-posterior in physical nuisance coordinates $(\delta_D, \delta i, \log_{10}\Upsilon_{\mathrm{disk}}, [\log_{10}\Upsilon_{\mathrm{bul}}])$ with a fixed $0.05\,V_{\mathrm{obs}}$ intrinsic velocity floor, L-BFGS-B optimization, central-difference Hessian SPD checks, and 3D Gauss–Hermite quadrature verification.
- **`validation_mc.py`:** Deterministic heavy-tailed Student-$t$ importance sampling with exact inclination and distance truncation normalizations for real 4D bulged and 3D bulgeless SPARC galaxies (yielding median $|\Delta\ln Z| = 0.0062\;\mathrm{nats}$ across 12 galaxies and flagging skewness in `NGC2841` at $+0.156\;\mathrm{nats}$), regularized mode-centered Student-$t$ importance sampling with physical-domain rejection over $i \in [10^\circ, 90^\circ]$ for the 11 excluded edge-on galaxies (minimum ESS $36.85\%$, maximum MCSE $0.023\;\mathrm{nats}$, quantifying a $+4.08\%$ upward shift between `SPARC-146` and `SPARC-157`), prior/scatter-floor sensitivity grids compared against @Desmond2023, and global intrinsic velocity scatter profiling (`run_free_scatter_profile`: $\hat{\sigma}_{\mathrm{int},V} = 0.0424$ on `ALL_146`, $0.0468$ on `GOLD` $e_D\le 7\%$, and $0.0803$ on `GOLD_GAS`).
- **`systematics.py` and `per_galaxy_efe.py`:** Finite-difference sensitivity slopes ($\eta_D$, $\eta_\Upsilon$), $H_0$-degeneracy calculator, uniform shifted-argument EFE scans, and dense composite trapezoidal quadrature marginalization of both shifted-argument and exact 1D AQUAL (`run_aqual_efe_comparison`) per-galaxy priors $\log_{10} e_{N,g} \sim \mathcal{N}(\mu, \sigma^2)$ (converged to $\le 5.4\times 10^{-4}\;\mathrm{nats}$ between 25 and 49 nodes on `GOLD_GAS`).
- **`highz_fisher.py` and `plotting.py`:** Compact versus calibrated extended-gas ($2r_d + 0.10\;\mathrm{dex}$) evaluation of the 43 $z \approx 0.9$ disks from @ManceraPina2026 (explicitly reporting the $-0.122\;\mathrm{dex}$ residual mean bias and $14/43$ sub-baryonic count), Fisher $3\sigma/5\sigma$ survey roadmaps for *JWST*, SKA, and *Euclid* (spanning both the pure-literature $18.88\%$ $cH_\Lambda/6$-vs.-$cH_0/6$ split and tighter $\sim 8\%$ test splits; complementing $\Lambda\mathrm{CDM}$ galaxy-formation studies such as @Ludlow2017 and @KellerWadsley2017), and publication-ready 3-panel summary and diagnostic figures.

# Example Usage

Users can run the entire suite, including self-verification and plots, directly from the command line:

```bash
rar-horizon-bench verify
rar-horizon-bench run --output-dir outputs --plot --extended
```

Alternatively, external models plug directly into `fit_subset_a0` via any Python callable matching `fn(gb, a0, e_n=0.0) -> g_tot`, as illustrated in `examples/quickstart.py` and `examples/rar_horizon_bench_walkthrough.ipynb`.

# Acknowledgements

This package builds on the publicly released SPARC database [@Lelli2016] and Table B1 of @ManceraPina2026. The illustrative benchmark constant $\kappa_{\mathrm{dS}} = 5\pi\sqrt{3}/24 \approx 1.1336$ references @Olcsak2026 alongside established literature scales [@Verlinde2017; @Desmond2023].

# References
