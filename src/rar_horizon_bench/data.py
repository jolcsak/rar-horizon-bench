"""Loaders and integrity checks for the bundled SPARC and Mancera Pina et al. (2025) tables."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .constants import A0_MILGROM_EMPIRICAL_SI, KMS2_PER_KPC_TO_SI

DATA_DIR: Path = Path(__file__).resolve().parent / "data"
SPARC_FILENAME: str = "sparc_175_rotmod.json"
MP25_FILENAME: str = "df1_z09_jwst_hst_mancerapina2025_43disks.csv"

EXPECTED_SHA256: Dict[str, str] = {
    SPARC_FILENAME: "7e8f8bb834f1fa9b31448593571ba48b585b5148beba69a55a3cd60e2b0cbc76",
    MP25_FILENAME: "5e6abd3e837bfa31d7a602436fbd28a74e82742dc9ec13499b923c46a86cfddc",
}


def verify_bundled_data_checksums() -> Dict[str, str]:
    """Verify SHA-256 digests of both bundled astronomical tables."""
    out: Dict[str, str] = {}
    for fname, expected in EXPECTED_SHA256.items():
        path = DATA_DIR / fname
        if not path.is_file():
            raise FileNotFoundError(f"Bundled dataset missing: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f"Checksum mismatch for {fname}: got {digest}, expected {expected}")
        out[fname] = digest
    return out


def load_sparc_galaxies(
    path: str | Path | None = None,
    *,
    quality_tiers: Tuple[int, ...] = (1, 2),
    min_inc_deg: float = 30.0,
    max_inc_deg: float = 89.5,
    max_rel_vel_err: float = 0.10,
    exclude_clamped_edge_on: bool = True,
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Load quality-selected SPARC galaxies with optional exclusion of clamped edge-on fits.

    Excluding ``inc >= 89.5 deg`` removes the 11 galaxies whose inclination prior hits
    the hard edge-on boundary, preventing non-SPD Laplace Hessians at the boundary.

    Returns
    -------
    galaxies, n_excluded_edge_on:
        List of galaxy dictionaries and the count removed by the edge-on cut.
    """
    sparc_path = DATA_DIR / SPARC_FILENAME if path is None else Path(path)
    raw = json.loads(sparc_path.read_text(encoding="utf-8"))["galaxies"]

    galaxies: List[Dict[str, Any]] = []
    n_excluded_edge_on = 0
    for g in raw:
        if g.get("quality_tier", 3) not in quality_tiers or float(g.get("inc_deg", 0.0)) < min_inc_deg:
            continue
        pts = []
        for r in g["data"]:
            rv, vo, ev, vg, vd, vb = (
                float(r["Rad"]),
                float(r["Vobs"]),
                float(r["errV"]),
                float(r["Vgas"]),
                float(r["Vdisk"]),
                float(r["Vbul"]),
            )
            if rv <= 0.0 or vo <= 0.0 or ev <= 0.0 or (ev / vo) > max_rel_vel_err:
                continue
            vg2 = math.copysign(vg * vg, vg)
            if vg2 + 0.5 * vd * vd + 0.7 * vb * vb <= 0.0:
                continue
            pts.append((rv, vo, ev, vg2, vd * vd, vb * vb))
        if not pts:
            continue
        if exclude_clamped_edge_on and float(g["inc_deg"]) >= max_inc_deg:
            n_excluded_edge_on += 1
            continue
        arr = np.array(pts, dtype=np.float64)
        fg_med = float(np.median(arr[:, 3] / (arr[:, 3] + 0.5 * arr[:, 4] + 0.7 * arr[:, 5])))
        galaxies.append(
            {
                "name": str(g["galaxy"]),
                "D": float(g["distance_mpc"]),
                "eD": float(g["e_distance_mpc"]),
                "inc": float(g["inc_deg"]),
                "einc": float(g["e_inc_deg"]),
                "has_bul": bool(np.any(arr[:, 5] > 0.0)),
                "fg_med": fg_med,
                "R": arr[:, 0],
                "V": arr[:, 1],
                "eV": arr[:, 2],
                "Vg2": arr[:, 3],
                "Vd2": arr[:, 4],
                "Vb2": arr[:, 5],
            }
        )
    return galaxies, n_excluded_edge_on


def build_deep_mond_subset(
    galaxies: List[Dict[str, Any]],
    *,
    y_cut: float = 0.35,
    a0_ref_si: float = A0_MILGROM_EMPIRICAL_SI,
) -> List[Dict[str, Any]]:
    """
    Filter data points to the low-acceleration regime ``g_bar < y_cut * a0_ref_si``.

    Uses fixed nominal mass-to-light ratios (``Upsilon_disk = 0.5, Upsilon_bul = 0.7``)
    for reproducible point selection across models.
    """
    out: List[Dict[str, Any]] = []
    for g in galaxies:
        gb_nom = (g["Vg2"] + 0.5 * g["Vd2"] + 0.7 * g["Vb2"]) * KMS2_PER_KPC_TO_SI / g["R"]
        mask = gb_nom < (y_cut * a0_ref_si)
        if int(np.sum(mask)) >= 1:
            g_sub = dict(g)
            for key in ("R", "V", "eV", "Vg2", "Vd2", "Vb2"):
                g_sub[key] = g[key][mask]
            g_sub["has_bul"] = bool(np.any(g_sub["Vb2"] > 0.0))
            out.append(g_sub)
    return out


def default_sparc_subsets(galaxies: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Return the five standard precision and acceleration-regime SPARC subsets."""
    return {
        "ALL_146_unclamped": galaxies,
        "GOLD_eD_le_10pct": [g for g in galaxies if g["eD"] / g["D"] <= 0.10],
        "GOLD_eD_le_7pct": [g for g in galaxies if g["eD"] / g["D"] <= 0.07],
        "GOLD_GAS_eD_le_10pct_fg_ge_50": [
            g for g in galaxies if g["eD"] / g["D"] <= 0.10 and g["fg_med"] >= 0.50
        ],
        "DEEP_MOND_gbar_lt_0p35a0": build_deep_mond_subset(galaxies, y_cut=0.35),
    }


def load_mancerapina2025_disks(path: str | Path | None = None) -> Dict[str, np.ndarray]:
    """Load the 43 JWST/HST z ~ 0.9 rotating disks from Mancera Pina et al. (2025, Table B1)."""
    mp_path = DATA_DIR / MP25_FILENAME if path is None else Path(path)
    with mp_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {
        "name": np.array([r["name"] for r in rows]),
        "z": np.array([float(r["z"]) for r in rows], dtype=np.float64),
        "log_mstar": np.array([float(r["log_mstar"]) for r in rows], dtype=np.float64),
        "log_mstar_err": np.array([float(r["log_mstar_err"]) for r in rows], dtype=np.float64),
        "log_mgas": np.array([float(r["log_mgas_tacconi20"]) for r in rows], dtype=np.float64),
        "log_mgas_err": np.array([float(r["log_mgas_err"]) for r in rows], dtype=np.float64),
        "r_d_kpc": np.array([float(r["r_d_kpc"]) for r in rows], dtype=np.float64),
        "r_eval_kpc": np.array([float(r["r_eval_2reff_kpc"]) for r in rows], dtype=np.float64),
        "v_circ_kms": np.array([float(r["v_circ_flat_kms"]) for r in rows], dtype=np.float64),
        "v_circ_err_kms": np.array([float(r["v_circ_err_sym_kms"]) for r in rows], dtype=np.float64),
    }
