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
from .interpolating import BUILTIN_LAWS, freeman_v2_over_gmr, g_pred, simple_aqual_efe
from .laplace import (
    fit_subset_a0,
    gal_map_and_laplace,
    gal_nll_norm,
    gauss_hermite_evidence_3d,
    run_hierarchical_sparc_benchmark,
)
from .per_galaxy_efe import (
    fit_subset_per_galaxy_efe,
    run_aqual_efe_comparison,
    run_per_galaxy_efe_benchmark,
)
from .plotting import plot_benchmark_summary, plot_validation_and_efe
from .systematics import compute_h0_degeneracy, run_systematics_and_efe
from .validation_mc import (
    importance_sampling_evidence,
    run_free_scatter_profile,
    run_real_galaxy_mc_validation,
)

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
    "fit_subset_per_galaxy_efe",
    "freeman_v2_over_gmr",
    "g_pred",
    "gal_map_and_laplace",
    "gal_nll_norm",
    "gauss_hermite_evidence_3d",
    "importance_sampling_evidence",
    "load_mancerapina2025_disks",
    "load_sparc_galaxies",
    "plot_benchmark_summary",
    "plot_validation_and_efe",
    "run_aqual_efe_comparison",
    "run_free_scatter_profile",
    "run_highz_and_fisher_roadmap",
    "run_hierarchical_sparc_benchmark",
    "run_per_galaxy_efe_benchmark",
    "run_real_galaxy_mc_validation",
    "run_systematics_and_efe",
    "simple_aqual_efe",
    "verify_bundled_data_checksums",
]
