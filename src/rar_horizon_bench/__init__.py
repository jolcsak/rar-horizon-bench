"""rar-horizon-bench: Hierarchical Laplace RAR benchmark on SPARC-146 and z~0.9 disks."""

from .constants import (
    ALPHA_K4_OCSR,
    PLANCK18,
    SHOES,
    Cosmology,
    default_candidates,
)
from .data import (
    build_deep_mond_subset,
    default_sparc_subsets,
    load_mancerapina2025_disks,
    load_sparc_galaxies,
    verify_bundled_data_checksums,
)
from .highz_fisher import run_highz_and_fisher_roadmap
from .interpolating import BUILTIN_LAWS, freeman_v2_over_gmr, g_pred
from .laplace import (
    fit_subset_a0,
    gal_map_and_laplace,
    gal_nll_norm,
    gauss_hermite_evidence_3d,
    run_hierarchical_sparc_benchmark,
)
from .plotting import plot_benchmark_summary
from .systematics import compute_h0_degeneracy, run_systematics_and_efe

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ALPHA_K4_OCSR",
    "BUILTIN_LAWS",
    "PLANCK18",
    "SHOES",
    "Cosmology",
    "build_deep_mond_subset",
    "compute_h0_degeneracy",
    "default_candidates",
    "default_sparc_subsets",
    "fit_subset_a0",
    "freeman_v2_over_gmr",
    "g_pred",
    "gal_map_and_laplace",
    "gal_nll_norm",
    "gauss_hermite_evidence_3d",
    "load_mancerapina2025_disks",
    "load_sparc_galaxies",
    "plot_benchmark_summary",
    "run_highz_and_fisher_roadmap",
    "run_hierarchical_sparc_benchmark",
    "run_systematics_and_efe",
    "verify_bundled_data_checksums",
]
