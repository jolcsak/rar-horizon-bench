# `rar-horizon-bench`

[![CI](https://github.com/jolcsak/rar-horizon-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/jolcsak/rar-horizon-bench/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25399249.svg)](https://doi.org/10.5281/zenodo.25399249)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

A lightweight, reproducible Python package for **hierarchical Laplace-marginalized Radial Acceleration Relation (RAR) inference**, correlated systematic error decomposition, uniform and per-galaxy External Field Effect (EFE) diagnostics, high-redshift disk cross-checks, and Fisher survey forecasting on public galaxy rotation-curve datasets.

`rar-horizon-bench` is designed to be **model-agnostic**: users can test any built-in interpolating function (`mls`, `simple_aest`, `quad_b1`, `quad_b6p32`) or supply an arbitrary Python callable `g_tot(g_b, a0, e_n)`, against any $(H_0, \Omega_\Lambda)$ cosmology or catalog of candidate acceleration scales.

---

## Why This Benchmark Exists

When comparing horizon-scale acceleration predictions $a_0 = \kappa_{\mathrm{dS}}\,c H_\Lambda / (2\pi)$ — such as Verlinde's emergent-gravity scale $cH_0/6$, its de Sitter-only variant $cH_\Lambda/6 = (\pi/3)\,a_{\mathrm{GH}}$, an illustrative geometric benchmark ($\kappa_{\mathrm{dS}} \approx 1.134$), or Milgrom's canonical $1.20 \times 10^{-10}\;\mathrm{m\,s^{-2}}$ — three subtleties dominate the statistical conclusion:

1. **Boundary-clamped edge-on inclinations:** In the standard `Q1/2` `SPARC` sample (`157` galaxies), `11` edge-on galaxies hit the hard $90^\circ$ inclination boundary, which can produce non-positive-definite Hessians in Laplace marginalization. Excluding `inc >= 89.5 deg` leaves **`146` unclamped galaxies** with strictly SPD Hessians across all tested subset/model/candidate cells (`0` failures across `100` cells) and `0.00182 nats` agreement against direct 3D Gauss–Hermite quadrature.
2. **Correlated distance zero-point and SPS systematics:** Global distance-scale and stellar mass-to-light shifts are strongly correlated across galaxies ($\eta_D = -1.58$ on `ALL_146`, $-2.24$ on `GOLD_GAS_15`; $\eta_\Upsilon = -0.41$ / $-0.54$), making them—not sample size alone—the real bottleneck for $3\sigma$ discrimination.
3. **The $0.165\%$ $H_0$-tension degeneracy:** Under `SH0ES` ($H_0 = 73.04$), the de Sitter-only variant $cH_\Lambda/6$ ($\pi/3$) predicts $a_0 = 0.9787 \times 10^{-10}\;\mathrm{m\,s^{-2}}$, while under `Planck18` ($H_0 = 67.36$), the illustrative $\kappa_{\mathrm{dS}} = 1.1336$ benchmark predicts $a_0 = 0.9770 \times 10^{-10}\;\mathrm{m\,s^{-2}}$ — a `0.165%` gap that sits far inside current local uncertainties.

---

## Installation

```bash
git clone https://github.com/jolcsak/rar-horizon-bench.git
cd rar-horizon-bench
python3 -m pip install -e ".[dev]"
```

Run the self-checks and test suite:

```bash
rar-horizon-bench verify
python3 -W error -m pytest -v
```

---

## Quickstart CLI

Run the full pipeline (unclamped `SPARC-146` hierarchical Laplace, systematics & EFE scan, `Mancera Piña et al. 2026` $z \approx 0.9$ cross-check, Fisher survey roadmap, and 300-dpi 3-panel summary figure; add `--extended` for 4D/3D IS validation, `SPARC-157` edge-on audit, shifted-argument and exact 1D AQUAL per-galaxy EFE, and global intrinsic scatter profiling):

```bash
rar-horizon-bench run --output-dir outputs --plot --extended
```

Outputs written to `outputs/`:
- `rar_horizon_bench_results.json` (deterministic digest `report_sha256_16`)
- `rar_horizon_bench_summary.pdf` and `rar_horizon_bench_summary.png` (300 dpi; all reference lines and $\sigma$-offsets computed dynamically from the results dict)

---

## Key Benchmark Results (`simple_aest` interpolating law)

| SPARC Subset | Galaxies | Points | $\hat{a}_0$ [$10^{-10}\;\mathrm{m\,s^{-2}}$] | $\kappa_{\mathrm{dS}}$ (`Planck18`) | $\kappa_{\mathrm{dS}}$ (`SH0ES`) |
| --- | ---: | ---: | :---: | :---: | :---: |
| `ALL_146_unclamped` | 146 | 2,581 | `1.060 ± 0.031` | `1.230 ± 0.036` | `1.135 ± 0.033` |
| `DEEP_MOND_gbar_lt_0p35a0` | 137 | 1,545 | `0.963 ± 0.035` | `1.117 ± 0.041` | `1.030 ± 0.038` |
| `GOLD_eD_le_7pct` | 30 | 505 | `0.979 ± 0.046` | `1.136 ± 0.053` | `1.048 ± 0.049` |
| `GOLD_GAS_eD_le_10pct_fg_ge_50` | 15 | 178 | `0.938 ± 0.067` | `1.089 ± 0.077` | `1.004 ± 0.071` |

Additional headline diagnostics:
- **Uniform shifted-argument EFE (`e_N = 0 -> 0.03`):** shifts $\hat{a}_0$ *upward* (`ALL_146`: `1.061 -> 1.257`, `GOLD_GAS_15`: `0.942 -> 1.186`) while collapsing Laplace evidence ($\Delta\ln Z = -315.5$ / $-124.1\;\mathrm{nats}$).
- **High-redshift $z \approx 0.9$ cross-check (`Mancera Piña et al. 2026`, 43 disks):** raw compact-disk stress test (`17/43` sub-baryonic) vs. calibrated extended-gas (`2 r_d + 0.10 dex` scatter: $\Delta\ln L(\text{const} - H(z)) = +24.03$, $\chi^2/\nu = 1.97$ vs. $3.11$).
- **Extended diagnostics (`--extended`):**
  - **1D AQUAL per-galaxy EFE (`Famaey & McGaugh 2012`; `Chae et al. 2020`, Eq. 5; $\mu_{\log_{10} e_N} = -3.00$, med. $e = 0.032$):** `ALL_146`: `1.732 ± 0.075` (`+88.51 nats`); `GOLD e_D<=7%`: `1.532 ± 0.117` (`+22.35 nats`); `GOLD_GAS`: `1.283 ± 0.120` (`−8.64 nats`).
  - **Global intrinsic velocity scatter profile:** `ALL_146`: $\hat{\sigma}_{\mathrm{int},V} = 0.0424$ (`0.0368 dex` equiv., $\Delta\hat{a}_0 = +0.0025$); `GOLD e_D<=7%`: `0.0468` ($\Delta\ln Z = +0.71\;\mathrm{nats}$); `GOLD_GAS`: `0.0803` ($\Delta\hat{a}_0 = -0.0557$).
- **Fisher $3\sigma$ survey roadmap (against `7.93%` midpoint / `8.25%` `cH_Λ/6`-base split):**
  - Current `SPARC GoldGas-15` (Planck fixed): `8.59%` (`0.92σ` / `0.96σ`)
  - `JWST + SKA 150` (`SPS = 0.05 dex`): `4.10%` (`1.93σ` / `2.01σ`, SPS-limited)
  - `JWST + SKA 300 UltraGas85 + Euclid H0`: **`2.31%` (`3.43σ` / `3.58σ`)**
  - `NextGen 500 UltraGas90 + 0.3% ZP`: **`1.63%` (`4.85σ` / `5.05σ`)**

---

## Using a Custom Interpolating Function

See [`examples/quickstart.py`](examples/quickstart.py):

```python
import numpy as np
from rar_horizon_bench import PLANCK18, fit_subset_a0, load_sparc_galaxies

def my_if(gb: np.ndarray, a0: float, e_n: float = 0.0) -> np.ndarray:
    y = np.maximum(gb / a0 + e_n, 1.0e-30)
    return gb * np.sqrt(0.5 * (1.0 + np.sqrt(1.0 + 4.0 / (y * y))))

galaxies, _ = load_sparc_galaxies(exclude_clamped_edge_on=True)
gold_gas = [g for g in galaxies if g["eD"] / g["D"] <= 0.10 and g["fg_med"] >= 0.50]
fit = fit_subset_a0(gold_gas, my_if)
print(fit["a0_hat_1e10"], PLANCK18.kappa_ds(fit["a0_hat_1e10"] * 1.0e-10))
```

---

## Honest Methodological Limitations

- **Spherical EFE approximations:** `--extended` evaluates both the isotropic shifted-argument proxy and the exact 1D AQUAL law (`Chae et al. 2020`, Eq. 5), while full 3D angular `QUMOND`/`AQUAL` external-field solvers remain future work.
- **Residual bias in the high-$z$ sample:** Even the calibrated extended-gas (`2 r_d + 0.10 dex`) `Mancera Piña et al. (2026)` model retains a mean residual bias of `-0.122 dex` and `14/43` sub-baryonic disks ($v_{\mathrm{obs}} < v_{\mathrm{bar}}$), reflecting gas-mass (`0.25 dex`) and geometry uncertainties at $z \approx 0.9$.
- **Fixed intrinsic velocity scatter floor:** The baseline hierarchical likelihood uses a fixed observed `(0.05 * V_obs)^2` floor to prevent parameter-dependent `ln(sigma^2)` bias; `--extended` profiles this hyperparameter globally (`0.0424` on `ALL_146`, shifting $\hat{a}_0$ by only `+0.0025`).
- **`H_0` tension dominates candidate separation:** Local rotation curves constrain $a_0$ directly; mapping $a_0 \to \kappa_{\mathrm{dS}}$ inherits the discrete `8.43%` `Planck18`–`SH0ES` discrepancy (approximated as a `4.22%` half-width in the `H0BimodalHalf` comparison scenario).

---

## Data Attribution & Citations

Bundled astronomical tables are documented in [`DATA_ATTRIBUTION.md`](DATA_ATTRIBUTION.md). Please cite the upstream observational works:

- Lelli, F., McGaugh, S. S., & Schombert, J. M. (2016), *AJ*, 152, 157 (`SPARC`).
- Li, P., Lelli, F., McGaugh, S. S., & Schombert, J. M. (2018), *A&A*, 615, A3.
- Chae, K.-H., Lelli, F., Desmond, H., McGaugh, S. S., Li, P., & Schombert, J. M. (2020), *ApJ*, 904, 51.
- Chae, K.-H., Desmond, H., Lelli, F., McGaugh, S. S., & Schombert, J. M. (2021), *ApJ*, 921, 104 (`doi:10.3847/1538-4357/ac1bba`).
- Desmond, H. (2023), *MNRAS*, 526, 3342 (`doi:10.1093/mnras/stad2762`).
- Mancera Piña, P. E., Di Teodoro, E. M., Fall, S. M., Marasco, A., Kriek, M., & Martorano, M. (2026), *A&A*, 705, A180 (`arXiv:2511.08685`, `doi:10.1051/0004-6361/202557349`, Table B1).
- Famaey, B., & McGaugh, S. S. (2012), *Living Rev. Rel.*, 15, 10 (`doi:10.12942/lrr-2012-10`).
- Verlinde, E. P. (2017), *SciPost Phys.*, 2, 016.
- Companion context for the illustrative `kappa_dS = 1.1336` benchmark constant (`K4_OCSR` key retained for `v0.1.0` API parity): Olcsák, J. (2026), Zenodo DOI [`10.5281/zenodo.25397653`](https://doi.org/10.5281/zenodo.25397653).

## License

Code is released under the [MIT License](LICENSE).
