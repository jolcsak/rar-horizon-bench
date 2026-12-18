# Data Attribution

This package bundles two redistribution copies of published, publicly accessible astronomical tables strictly for exact offline reproducibility of the benchmarks and unit tests. The MIT License in `LICENSE` applies to the software code written in this repository; upstream copyright and citation requirements remain with the original survey and paper authors.

## 1. SPARC (Spitzer Photometry & Accurate Rotation Curves)

- **Bundled file:** `src/rar_horizon_bench/data/sparc_175_rotmod.json`
- **Primary reference:** Lelli, F., McGaugh, S. S., & Schombert, J. M. (2016), *SPARC: Mass Models for 175 Disk Galaxies with Spitzer Photometry and Accurate Rotation Curves*, **AJ**, 152, 157 (`arXiv:1606.09251`).
- **Related RAR analyses:** McGaugh, S. S., Lelli, F., & Schombert, J. M. (2016), **PRL**, 117, 201101; Li, P., Lelli, F., McGaugh, S. S., & Schombert, J. M. (2018), **A&A**, 615, A3; Chae, K.-H., et al. (2020), **ApJ**, 904, 51; Chae, K.-H., et al. (2021), **ApJ**, 921, 104; Desmond, H. (2023), **MNRAS**, 526, 3342 (`arXiv:2303.11314`).
- **Upstream portal:** <http://astroweb.cwru.edu/SPARC/>

## 2. High-Redshift ($z \approx 0.9$) JWST/HST Rotating Disks

- **Bundled file:** `src/rar_horizon_bench/data/df1_z09_jwst_hst_mancerapina2025_43disks.csv`
- **Primary reference:** Mancera Piña, P. E., Di Teodoro, E. M., Fall, S. M., Marasco, A., Kriek, M., & Martorano, M. (2026), *Kinematic scaling relations of disc galaxies from ionised gas at $z\sim 1$ and their connection with dark matter haloes*, **A&A**, 705, A180 (`doi:10.1051/0004-6361/202557349`, `arXiv:2511.08685`, Table B1).
- **Note on units & gas masses:** Gas masses follow the Tacconi et al. (2020, **ARA&A**, 58, 157, `doi:10.1146/annurev-astro-082812-141034`) scaling relations reported in Table B1 (`log_mgas_tacconi20`, nominal uncertainty `0.25 dex`). As documented in the README, placing all gas inside the compact stellar scale length $r_d$ produces an uncalibrated stress test; the calibrated benchmark adopts an extended gas disk ($2r_d$) plus `0.10 dex` intrinsic scatter.

Please cite the upstream observational papers directly in any scientific work that uses these datasets via `rar-horizon-bench`.
