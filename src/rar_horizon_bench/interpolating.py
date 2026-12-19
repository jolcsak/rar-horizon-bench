"""RAR/MOND interpolating functions and Freeman (1970) exponential disk profile."""

from __future__ import annotations

from typing import Callable, Tuple, Union

import numpy as np
from scipy.special import i0e, i1e, k0e, k1e

InterpolatingLaw = Union[str, Callable[[np.ndarray, float, float], np.ndarray]]
BUILTIN_LAWS: Tuple[str, ...] = ("mls", "simple_aest", "quad_b1", "quad_b6p32")


def simple_aqual_efe(
    gb: np.ndarray,
    a0: float | np.ndarray,
    e_n: float = 0.0,
) -> np.ndarray:
    """
    Exact cancellation-free 1D AQUAL external-field interpolating function for the
    simple interpolating law (Famaey & McGaugh 2012, Living Rev. Rel. 15, 10, Eq. 59
    footnote; Chae et al. 2020, ApJ 904, 51, Eq. 5).

    Solves ``mu(x + e) * (x + e) - mu(e) * e = y`` where ``y = gb / a0``,
    ``mu(s) = s / (1 + s)``, and ``e = 0.5 * e_n * (1 + sqrt(1 + 4 / e_n))``
    is the total MOND external field corresponding to Newtonian ``e_n = g_Ne / a0 >= 0``.
    """
    if e_n < 0.0:
        raise ValueError(f"External field strength e_n must be >= 0, got {e_n}")
    gb_arr = np.asarray(gb, dtype=np.float64)
    y = np.maximum(gb_arr / a0, 1.0e-30)
    if e_n == 0.0:
        return gb_arr * 0.5 * (1.0 + np.sqrt(1.0 + 4.0 / y))
    e_val = 0.5 * e_n * (1.0 + float(np.sqrt(1.0 + 4.0 / e_n)))
    ae = e_val * (1.0 + 0.5 * e_val) / (1.0 + e_val)
    be = 1.0 + e_val
    u = 0.5 - ae / y
    rad = np.sqrt(u * u + be / y)
    # Rationalized branch for u < 0 prevents catastrophic cancellation as y -> 0+;
    # evaluate each branch only on its own mask to avoid divide-by-zero warnings at extreme y.
    nu = np.empty_like(y, dtype=np.float64)
    pos = u >= 0.0
    nu[pos] = u[pos] + rad[pos]
    neg = ~pos
    if np.any(neg):
        nu[neg] = (be / y[neg]) / (rad[neg] - u[neg])
    return gb_arr * nu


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
        One of ``("mls", "simple_aest", "quad_b1", "quad_b6p32", "simple_aqual_efe")`` or a user-supplied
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
    if law == "simple_aqual_efe":
        return simple_aqual_efe(gb, a0, e_n=e_n)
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
    raise ValueError(
        f"Unknown interpolating law {law!r}; expected one of {BUILTIN_LAWS + ('simple_aqual_efe',)} or a callable."
    )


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
