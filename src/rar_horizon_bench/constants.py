"""Physical constants, reference cosmologies, and acceleration-scale candidates (SI units)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Mapping

# Fundamental and astronomical constants (SI)
G_SI: float = 6.67430e-11
C_SI: float = 299792458.0
AU_M: float = 1.495978707e11
PC_M: float = AU_M * (648000.0 / math.pi)
KPC_M: float = 1.0e3 * PC_M
MPC_M: float = 1.0e6 * PC_M
M_SUN_KG: float = 1.98847e30
KMS2_PER_KPC_TO_SI: float = 1.0e6 / KPC_M

# Default cosmological parameters (Planck 2018 & SH0ES baseline)
H0_PLANCK_KMS_MPC: float = 67.36
H0_SHOES_KMS_MPC: float = 73.04
OMEGA_M0_DEFAULT: float = 0.3153
OMEGA_L0_DEFAULT: float = 0.6847

H0_PLANCK_SI: float = H0_PLANCK_KMS_MPC * 1.0e3 / MPC_M
H0_SHOES_SI: float = H0_SHOES_KMS_MPC * 1.0e3 / MPC_M
H_LAMBDA_PLANCK_SI: float = H0_PLANCK_SI * math.sqrt(OMEGA_L0_DEFAULT)
H_LAMBDA_SHOES_SI: float = H0_SHOES_SI * math.sqrt(OMEGA_L0_DEFAULT)

# Gibbons-Hawking de Sitter horizon acceleration scale: a_GH = c H_Lambda / (2 pi)
A_GH_PLANCK_SI: float = C_SI * H_LAMBDA_PLANCK_SI / (2.0 * math.pi)
A_GH_SHOES_SI: float = C_SI * H_LAMBDA_SHOES_SI / (2.0 * math.pi)

# Geometric benchmark constants
ALPHA_K4_OCSR: float = 5.0 * math.sqrt(3.0) / 24.0
A0_MILGROM_EMPIRICAL_SI: float = 1.20e-10
SIG_INT_V_FRAC_DEFAULT: float = 0.05


@dataclass(frozen=True)
class Cosmology:
    """Flat Lambda-CDM background used to map between a0 and kappa_dS = a0 / a_GH."""

    name: str
    h0_kms_mpc: float
    omega_m0: float = OMEGA_M0_DEFAULT
    omega_l0: float = OMEGA_L0_DEFAULT

    @property
    def h0_si(self) -> float:
        return self.h0_kms_mpc * 1.0e3 / MPC_M

    @property
    def h_lambda_si(self) -> float:
        return self.h0_si * math.sqrt(self.omega_l0)

    @property
    def a_gh_si(self) -> float:
        return C_SI * self.h_lambda_si / (2.0 * math.pi)

    def kappa_ds(self, a0_si: float) -> float:
        """Return dimensionless ratio kappa_dS = 2 pi a0 / (c H_Lambda)."""
        return float(a0_si / self.a_gh_si)


PLANCK18 = Cosmology("Planck18", H0_PLANCK_KMS_MPC, OMEGA_M0_DEFAULT, OMEGA_L0_DEFAULT)
SHOES = Cosmology("SH0ES", H0_SHOES_KMS_MPC, OMEGA_M0_DEFAULT, OMEGA_L0_DEFAULT)


def default_candidates(cosmology: Cosmology = PLANCK18) -> Dict[str, float]:
    """
    Return the standard catalog of acceleration-scale candidates (in SI m/s^2).

    Includes:
      - ``GH_pure``: a0 = c H_Lambda / (2 pi) (kappa_dS = 1)
      - ``Verlinde_pi3``: a0 = (pi / 3) * a_GH (kappa_dS = pi / 3 ~ 1.0472)
      - ``K4_OCSR``: a0 = pi * (5 sqrt(3) / 24) * a_GH (kappa_dS ~ 1.1336)
      - ``Verlinde_cH0_6``: a0 = c H0 / 6 (kappa_dS = pi / (3 sqrt(Omega_L0)) ~ 1.2655)
      - ``Empirical_1p20``: canonical empirical MOND scale 1.20e-10 m/s^2
    """
    a_gh = cosmology.a_gh_si
    return {
        "GH_pure": a_gh,
        "Verlinde_pi3": (math.pi / 3.0) * a_gh,
        "K4_OCSR": math.pi * ALPHA_K4_OCSR * a_gh,
        "Verlinde_cH0_6": C_SI * cosmology.h0_si / 6.0,
        "Empirical_1p20": A0_MILGROM_EMPIRICAL_SI,
    }


def resolve_candidates(
    candidates: Mapping[str, float] | None = None,
    cosmology: Cosmology = PLANCK18,
) -> Dict[str, float]:
    """Validate and return a candidate dictionary mapping name -> a0 [m/s^2]."""
    raw = default_candidates(cosmology) if candidates is None else dict(candidates)
    for name, val in raw.items():
        if float(val) <= 0.0:
            raise ValueError(f"Candidate '{name}' must have positive a0 [m/s^2], got {val}")
    return {str(k): float(v) for k, v in raw.items()}
