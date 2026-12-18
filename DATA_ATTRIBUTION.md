# Data Attribution

This package bundles two redistribution copies of published, publicly accessible astronomical tables strictly for exact offline reproducibility of the benchmarks and unit tests. The MIT License in `LICENSE` applies to the software code written in this repository; upstream copyright and citation requirements remain with the original survey and paper authors.

## 1. SPARC (Spitzer Photometry & Accurate Rotation Curves)

- **Bundled file:** `src/rar_horizon_bench/data/sparc_175_rotmod.json`
- **Primary reference:** Lelli, F., McGaugh, S. S., & Schombert, J. M. (2016), *SPARC: Mass Models for 175 Disk Galaxies with Spitzer Photometry and Accurate Rotation Curves*, **AJ**, 152, 157 (`arXiv:1606.09251`).
- **Related RAR analyses:** McGaugh, S. S., Lelli, F., & Schombert, J. M. (2016), **PRL**, 117, 201101; Li, P., Lelli, F., McGaugh, S. S., & Schombert, J. M. (2018), **A&A**, 615, A3; Desmond, H. (2024), **MNRAS**, 527, 8118.
- **Upstream portal:** <http://astroweb.cwru.edu/SPARC/>

## 2. High-Redshift ($z \approx 0.9$) JWST/HST Rotating Disks

- **Bundled file:** `src/rar_horizon_bench/data/df1_z09_jwst_hst_mancerapina2025_43disks.csv`
- **Primary reference:** Mancera Piña, P. E., et al. (2025), *Table B1* (`arXiv:2511.08685`).
- **Note on units & gas masses:** Gas masses follow the Tacconi et al. (2020) scaling relations reported in Table B1 (`log_mgas_tacconi20`, nominal uncertainty `0.25 dex`). As documented in the README, placing all gas inside the compact stellar scale length $r_d$ produces an uncalibrated stress test; the calibrated benchmark adopts an extended gas disk ($2r_d$) plus `0.10 dex` intrinsic scatter.

Please cite the upstream observational papers directly in any scientific work that uses these datasets via `rar-horizon-bench`.
