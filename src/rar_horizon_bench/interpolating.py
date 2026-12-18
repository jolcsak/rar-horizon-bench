"""RAR/MOND interpolating functions and Freeman (1970) exponential disk profile."""

from __future__ import annotations

from typing import Callable, Tuple, Union

import numpy as np
from scipy.special import i0e, i1e, k0e, k1e

InterpolatingLaw = Union[str, Callable[[np.ndarray, float, float], np.ndarray]]
BUILTIN_LAWS: Tuple[str, ...] = ("mls", "simple_aest", "quad_b1", "quad_b6p32")


def g_pred(
    gb: np.ndarray,
    a0: float | np.ndarray,
    law: InterpolatingLaw = "simple_aest",
    e_n: float = 0.0,
) -> np.ndarray:
    """
    Compute total radial acceleration g_tot given baryonic acceleration g_b [m/s^2].

    Parameters
    ----------
    gb:
        Baryonic Newtonian acceleration array [m/s^2].
    a0:
        Characteristic acceleration scale [m/s^2] (scalar or array broadcastable with ``gb``).
    law:
        One of ``("mls", "simple_aest", "quad_b1", "quad_b6p32")`` or a user-supplied
        callable ``fn(gb, a0, e_n) -> g_tot``.
    e_n:
        Dimensionless uniform external field strength ``g_ext / a0`` applied via the
        shifted-argument spherical approximation. Set ``0.0`` for isolated galaxies.
    """
    if e_n < 0.0:
        raise ValueError(f"External field strength e_n must be >= 0, got {e_n}")
    if callable(law):
        return np.asarray(law(gb, a0, e_n), dtype=np.float64)

    y = np.maximum(gb / a0, 1.0e-30)
    if law == "mls":
        if e_n == 0.0:
            return gb / (1.0 - np.exp(-np.sqrt(y)))
        return gb * (1.0 / (1.0 - np.exp(-np.sqrt(y + e_n))))
    if law == "simple_aest":
        return gb * 0.5 * (1.0 + np.sqrt(1.0 + 4.0 / (y + e_n)))
    if law == "quad_b1":
        if e_n > 0.0:
            return gb * (
                1.0 + np.sqrt(0.5 * (-1.0 + np.sqrt(1.0 + 4.0 * (y + e_n)))) / np.maximum(y, 1.0e-30)
            )
        return gb + a0 * np.sqrt(0.5 * (-1.0 + np.sqrt(1.0 + 4.0 * y)))
    if law == "quad_b6p32":
        bq = 6.32
        if e_n > 0.0:
            return gb * (
                1.0
                + np.sqrt((-1.0 + np.sqrt(1.0 + 4.0 * bq * (y + e_n))) / (2.0 * bq))
                / np.maximum(y, 1.0e-30)
            )
        return gb + a0 * np.sqrt((-1.0 + np.sqrt(1.0 + 4.0 * bq * y)) / (2.0 * bq))
    raise ValueError(f"Unknown interpolating law {law!r}; expected one of {BUILTIN_LAWS} or a callable.")


def law_label(law: InterpolatingLaw) -> str:
    """Return a clean string identifier for a built-in or callable interpolating law."""
    if isinstance(law, str):
        return law
    return getattr(law, "__name__", "custom_law")


def freeman_v2_over_gmr(r_over_rd: np.ndarray) -> np.ndarray:
    """
    Exact Freeman (1970) thin exponential disk rotation curve in units of G M / r_d.

    Uses exponentially scaled Bessel functions ``i0e, i1e, k0e, k1e`` to avoid overflow
    at large radii. Peaks at ``r / r_d = 2.150`` with ``v^2 / (G M / r_d) = 0.38705``.
    """
    y = 0.5 * np.maximum(r_over_rd, 1.0e-12)
    return 2.0 * (y**2) * (i0e(y) * k0e(y) - i1e(y) * k1e(y))
