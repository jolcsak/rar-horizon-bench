# Contributing to `rar-horizon-bench`

Thank you for your interest in contributing to `rar-horizon-bench`!

## Development Setup

```bash
git clone https://github.com/jolcsak/rar-horizon-bench.git
cd rar-horizon-bench
python3 -m pip install -e ".[dev]"
```

## Running Tests & Verification

All pull requests should pass the full warning-as-error test suite and CLI self-checks:

```bash
python3 -W error -m pytest -v
rar-horizon-bench verify
```

## Guidelines

- Keep the library **model-agnostic**: new interpolating laws should work with the `(gb, a0, e_n) -> g_tot` callable interface.
- Avoid hardcoded user-specific file paths; load bundled tables via `rar_horizon_bench.data`.
- Document assumptions and priors explicitly, and add unit tests for any new statistical estimator or analytical limit.
- Report bugs or feature requests via [GitHub Issues](https://github.com/jolcsak/rar-horizon-bench/issues).
