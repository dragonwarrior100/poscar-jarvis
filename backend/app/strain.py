"""Pure strain math for heterostructure assembly (task 16).

Lattices are 2x2 numpy arrays whose COLUMNS are the in-plane lattice
vectors. All stiffness values live in backend/app/data/stiffness.yaml;
no stiffness numbers are hardcoded here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pymatgen.core import Lattice, Structure
from scipy.optimize import least_squares

_STIFFNESS_PATH = Path(__file__).resolve().parent / "data" / "stiffness.yaml"


def _norm(s: Any) -> str:
    """Normalize a material name: case/space/hyphen/underscore insensitive."""
    return "".join(str(s).lower().split()).replace("_", "").replace("-", "")


def _load_stiffness_map() -> dict[str, float]:
    try:
        with open(_STIFFNESS_PATH, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    except FileNotFoundError:
        return {}
    raw = data.get("stiffness", {}) or {}
    return {_norm(k): v for k, v in raw.items()}


_MAP: dict[str, float] = _load_stiffness_map()


def stiffness_for(name: str | None) -> float | None:
    """In-plane stiffness k (N/m) for a material, or None if unknown.

    Name matching is case/space/hyphen insensitive, so "hBN" matches "h-BN".
    """
    if name is None:
        return None
    return _MAP.get(_norm(name))


def deformation(L: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Deformation gradient F = T @ inv(L).

    Columns of L and T are in-plane lattice vectors.
    """
    L = np.asarray(L, dtype=float)
    T = np.asarray(T, dtype=float)
    return T @ np.linalg.inv(L)


def polar(F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Polar decomposition F = R @ U.

    R is a rotation, U is symmetric positive definite. Uses the symmetric
    eigenvalue decomposition of F.T @ F so U is exactly symmetric.
    """
    F = np.asarray(F, dtype=float)
    M = F.T @ F
    w, V = np.linalg.eigh(M)
    w = np.clip(w, 0.0, None)
    U = V @ np.diag(np.sqrt(w)) @ V.T
    U = (U + U.T) / 2.0
    # guard singular U
    try:
        R = F @ np.linalg.inv(U)
    except np.linalg.LinAlgError:
        R = np.eye(2)
    return R, U


def strain_report(L: np.ndarray, T: np.ndarray) -> dict[str, Any]:
    """Per-component strain report for deforming lattice L onto target T.

    Returns principal strains in percent (tensile positive, sorted
    descending), area strain in percent, max absolute principal strain in
    percent, and the absolute rotation angle of R in degrees.
    """
    R, U = polar(deformation(L, T))
    e = U - np.eye(2)
    w = np.linalg.eigvalsh(e)
    e1, e2 = sorted(w, reverse=True)
    area_pct = (np.linalg.det(U) - 1.0) * 100.0
    max_abs_pct = max(abs(e1), abs(e2)) * 100.0
    angle = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    return {
        "principal_pct": [float(e1 * 100.0), float(e2 * 100.0)],
        "area_pct": float(area_pct),
        "max_abs_pct": float(max_abs_pct),
        "rotation_deg": float(abs(angle)),
    }


def choose_target(
    lattices: list[np.ndarray],
    stiffness: list[float | None] | None = None,
    rigid: list[bool] | None = None,
) -> np.ndarray:
    """Pick the common target lattice T (2x2, columns are vectors)."""
    lattices = [np.asarray(L, dtype=float) for L in lattices]
    n = len(lattices)
    if n == 0:
        raise ValueError("choose_target requires at least one lattice")
    if n == 1:
        return np.asarray(lattices[0], dtype=float).copy()

    if rigid is not None and any(bool(r) for r in rigid):
        idx = int(next(i for i, r in enumerate(rigid) if r))
        return np.asarray(lattices[idx], dtype=float).copy()

    if stiffness is None or any(s is None for s in stiffness):
        ws = [1.0] * n
    else:
        ws = [float(s) for s in stiffness]

    areas = [abs(float(np.linalg.det(L))) for L in lattices]
    coeffs = [np.sqrt(w * a) for w, a in zip(ws, areas)]

    L0 = lattices[0]
    meanL = np.mean(np.asarray(lattices, dtype=float), axis=0)
    try:
        S0 = np.linalg.solve(L0, meanL)
    except np.linalg.LinAlgError:
        S0 = np.eye(2)
    S0 = (S0 + S0.T) / 2.0
    x0 = np.array([S0[0, 0], S0[0, 1], S0[1, 1]], dtype=float)

    def residual(x: np.ndarray) -> np.ndarray:
        S = np.array([[x[0], x[1]], [x[1], x[2]]], dtype=float)
        T = L0 @ S
        parts = []
        for L, c in zip(lattices, coeffs):
            F = deformation(L, T)
            U = polar(F)[1]
            e = U - np.eye(2)
            parts.append((c * e).ravel())
        return np.concatenate(parts)

    res = least_squares(residual, x0, method="trf", max_nfev=50)
    S = np.array([[res.x[0], res.x[1]], [res.x[1], res.x[2]]], dtype=float)
    T = L0 @ S
    return np.asarray(T, dtype=float)


# ---------------------------------------------------------------------------
# Task 16d1: applying strain and supercells to pymatgen Structures.
# ---------------------------------------------------------------------------


def supercell_inplane(structure: Structure, M: np.ndarray) -> Structure:
    """Replicate ``structure`` in-plane by the 2x2 integer matrix ``M``.

    Columns of M follow the same convention as the lattice: the new
    in-plane lattice is L_new = L @ M (columns are lattice vectors).
    Atoms are replicated (|det M| times as many), z coordinates are
    unchanged, and the input structure is not modified.
    """
    Mi = np.round(np.asarray(M, dtype=float)).astype(int)
    if Mi.shape != (2, 2):
        raise ValueError(f"supercell_inplane expects a 2x2 matrix, got shape {Mi.shape}")
    scaling = np.array(
        [
            [Mi[0, 0], Mi[1, 0], 0],
            [Mi[0, 1], Mi[1, 1], 0],
            [0, 0, 1],
        ],
        dtype=int,
    )
    out = structure.copy()
    out.make_supercell(scaling)
    return out


def strain_to_target(
    structure: Structure,
    T: np.ndarray,
    expected_report: dict[str, Any] | None = None,
) -> tuple[Structure, dict[str, Any]]:
    """Deform the in-plane lattice of ``structure`` to the target ``T``.

    Columns of T are the new in-plane lattice vectors. Fractional
    coordinates are unchanged, every atom keeps its Cartesian z, and the
    c vector is untouched (no Poisson effect). A target that requires a
    rotation of the in-plane lattice raises ValueError. The strain report
    is recomputed from the final structure. If ``expected_report`` is
    given and any principal strain differs by more than 0.01 percent,
    RuntimeError is raised. The input structure is not modified.
    """
    L = np.asarray(structure.lattice.matrix[:2, :2], dtype=float).T
    T = np.asarray(T, dtype=float)
    if T.shape != (2, 2):
        raise ValueError(f"strain_to_target expects a 2x2 target lattice, got shape {T.shape}")

    F = deformation(L, T)
    R, _U = polar(F)
    angle = abs(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    if angle > 1e-6:
        raise ValueError(
            f"target lattice requires an in-plane rotation of {angle:.6f} degrees; "
            "rotation is not allowed, only pure strain"
        )

    new_matrix = structure.lattice.matrix.copy().astype(float)
    new_matrix[0, :2] = T[:, 0]
    new_matrix[1, :2] = T[:, 1]
    new_struct = structure.copy()
    new_struct.lattice = Lattice(new_matrix)

    report = strain_report(L, new_struct.lattice.matrix[:2, :2].T)
    if expected_report is not None:
        for i in range(2):
            if abs(report["principal_pct"][i] - expected_report["principal_pct"][i]) > 0.01:
                raise RuntimeError(
                    "expected_report mismatch: principal strain "
                    f"{report['principal_pct'][i]:.6f}% differs from expected "
                    f"{expected_report['principal_pct'][i]:.6f}% (tolerance 0.01%)"
                )
    return new_struct, report


def user_strain_matrix(
    kind: str,
    pct: float,
    direction: Any = None,
) -> np.ndarray:
    """Deformation gradient F for a user-requested in-plane strain.

    kind "biaxial" or "hydrostatic": (1 + pct/100) * I.
    kind "uniaxial": I + (pct/100) * n n^T with n the unit vector along
    ``direction`` (a Cartesian 2-vector, which is normalized).
    Unknown kinds raise ValueError naming the kind.
    """
    k = str(kind).strip().lower()
    p = float(pct) / 100.0
    if k in ("biaxial", "hydrostatic"):
        return (1.0 + p) * np.eye(2)
    if k == "uniaxial":
        if direction is None:
            raise ValueError("uniaxial strain requires a direction (Cartesian 2-vector)")
        n = np.asarray(direction, dtype=float).reshape(-1)
        if n.shape != (2,) or not np.all(np.isfinite(n)) or np.linalg.norm(n) < 1e-12:
            raise ValueError(f"invalid direction for uniaxial strain: {direction!r}")
        n = n / np.linalg.norm(n)
        return np.eye(2) + p * np.outer(n, n)
    raise ValueError(f"unknown strain kind {kind!r}: expected 'biaxial', 'hydrostatic' or 'uniaxial'")


def applied_by(mismatch_pct: float, user_pct: float) -> str:
    """Which strain source produced a request: 'mismatch', 'user' or 'both'.

    A zero value means that source was not applied. If both are zero the
    label defaults to 'mismatch'.
    """
    mis = abs(float(mismatch_pct)) > 1e-12
    usr = abs(float(user_pct)) > 1e-12
    if mis and usr:
        return "both"
    if usr:
        return "user"
    return "mismatch"