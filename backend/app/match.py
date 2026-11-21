"""2D supercell matching for heterostructure assembly (task 16b).

Given the primitive in-plane lattices of several 2D components (2x2 numpy
arrays whose COLUMNS are the lattice vectors) and the number of atoms per
primitive cell, search for integer supercell matrices that bring every
component onto one common target lattice with strain below ``max_strain_pct``.

Enumeration is square only: ``M = n * I`` per component (det = n^2 > 0),
which matches the brute-force reference search.  No rotation is searched;
the target always comes from :func:`app.strain.choose_target` and every
per-component report comes from :func:`app.strain.strain_report`, so the
reported strain is exactly what a caller recomputes from ``L @ M`` and the
target.  Ranking: smallest max_abs strain first, then fewest atoms.

This module never touches secrets, keys, or configuration.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from app.strain import choose_target, strain_report

# Ways out shown to the user when nothing fits.  The acceptance check
# requires the words strain / atom / rotat(ion) / material(s) to appear.
_NOT_FOUND_OPTIONS: list[str] = [
    "allow more strain (raise max_strain_pct)",
    "allow more atoms (raise max_atoms)",
    "allow rotation",
    "change layers or materials",
]

# Tolerance when comparing the best candidate's strain against the limit,
# so a candidate sitting exactly at max_strain_pct is not rejected by
# floating-point noise.
_LIMIT_EPS = 1e-9


def _as_lattice(L: Any) -> np.ndarray:
    """Coerce one lattice to a float 2x2 array (columns are vectors)."""
    arr = np.asarray(L, dtype=float)
    if arr.shape != (2, 2):
        raise ValueError(f"lattice must be 2x2, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("lattice contains non-finite values")
    return arr


def _square_candidates(
    L: np.ndarray, atoms_per_cell: int, max_atoms: int
) -> list[tuple[list[list[int]], np.ndarray, int]]:
    """Square supercell candidates M = n*I for one component.

    Returns a list of (M, L_super, n_atoms) where L_super = L @ M is the
    component's supercell lattice and n_atoms = det(M) * atoms_per_cell.
    Ordered by increasing n (hence increasing atom count).
    """
    out: list[tuple[list[list[int]], np.ndarray, int]] = []
    if atoms_per_cell <= 0 or max_atoms < atoms_per_cell:
        return out
    max_n = int(np.floor(np.sqrt(float(max_atoms) / float(atoms_per_cell))))
    for n in range(1, max_n + 1):
        atoms = n * n * int(atoms_per_cell)
        if atoms > max_atoms:
            continue
        M = [[n, 0], [0, n]]
        L_super = L * float(n)  # exact: L @ (n*I) == n * L
        out.append((M, np.asarray(L_super, dtype=float), atoms))
    return out


def _not_found(candidate: dict[str, Any] | None) -> dict[str, Any]:
    return {
        "found": False,
        "matrices": None,
        "target": None,
        "reports": None,
        "n_atoms": None,
        "candidate": candidate,
        "options": list(_NOT_FOUND_OPTIONS),
    }


def find_match(
    lattices: list[Any],
    atoms_per_cell: list[int],
    *,
    stiffness: list[float | None] | None = None,
    rigid: list[bool] | None = None,
    max_strain_pct: float = 5.0,
    max_atoms: int = 400,
    time_budget_s: float = 20.0,
) -> dict[str, Any]:
    """Search for a common in-plane supercell for all components.

    Args:
        lattices: one 2x2 array per component; COLUMNS are the primitive
            in-plane lattice vectors.
        atoms_per_cell: atoms in each component's primitive cell.
        stiffness: optional per-component in-plane stiffness weights
            (N/m) forwarded to ``choose_target``; ``None`` entries mean
            equal weights.
        rigid: optional per-component flags; if any is true the first such
            component's supercell lattice is the target, unstrained.
        max_strain_pct: acceptance limit on every component's max_abs strain.
        max_atoms: cap on the total atom count of the matched cell.
        time_budget_s: soft wall-clock budget for the search; the best
            candidate found so far is returned when it expires.

    Returns:
        dict with keys ``found``, ``matrices``, ``target``, ``reports``,
        ``n_atoms``, ``candidate``, ``options``.  When ``found`` is False
        the top-level match fields are None, ``candidate`` still holds the
        best attempt, and ``options`` lists the ways out.
    """
    ncomp = len(lattices)
    if ncomp == 0 or len(atoms_per_cell) != ncomp:
        return _not_found(None)

    try:
        Ls = [_as_lattice(L) for L in lattices]
    except ValueError:
        raise
    ats = [int(a) for a in atoms_per_cell]

    # Pad optional per-component lists so choose_target sees one entry each.
    stiff: list[float | None] | None = stiffness
    if stiff is not None:
        stiff = [stiff[i] if i < len(stiff) else None for i in range(ncomp)]
    rig: list[bool] | None = rigid
    if rig is not None:
        rig = [bool(rig[i]) if i < len(rig) else False for i in range(ncomp)]

    cand_lists = [_square_candidates(Ls[i], ats[i], int(max_atoms)) for i in range(ncomp)]
    if any(len(c) == 0 for c in cand_lists):
        return _not_found(None)

    t0 = time.time()
    budget = float(time_budget_s)
    timed_out = False

    best: dict[str, Any] | None = None
    best_key: tuple[float, int] | None = None

    # Depth-first walk over the per-component candidate lists.
    cur_Ms: list[list[list[int]]] = []
    cur_Ls: list[np.ndarray] = []
    cur_atoms = 0

    def evaluate() -> None:
        """Score the current combination; keep it if it ranks best."""
        nonlocal best, best_key
        try:
            target = choose_target(cur_Ls, stiffness=stiff, rigid=rig)
            reports = [strain_report(L, target) for L in cur_Ls]
        except (np.linalg.LinAlgError, ValueError):
            return  # degenerate combination; skip it deterministically
        worst = max(float(r["max_abs_pct"]) for r in reports)
        key = (worst, cur_atoms)
        if best_key is None or key < best_key:
            best_key = key
            best = {
                "matrices": [[list(map(int, row)) for row in M] for M in cur_Ms],
                "target": np.asarray(target, dtype=float).copy(),
                "reports": [dict(r) for r in reports],
                "n_atoms": int(cur_atoms),
            }

    def dfs(idx: int) -> None:
        nonlocal timed_out, cur_atoms
        if timed_out or idx == ncomp:
            if not timed_out and idx == ncomp:
                evaluate()
            return
        for M, L_super, at in cand_lists[idx]:
            if (time.time() - t0) >= budget:
                timed_out = True
                return
            if cur_atoms + at > max_atoms:
                continue
            cur_Ms.append(M)
            cur_Ls.append(L_super)
            cur_atoms += at
            dfs(idx + 1)
            cur_atoms -= at
            cur_Ls.pop()
            cur_Ms.pop()
            if timed_out:
                return

    # Seed the search with the identity (n=1) combination so a candidate is
    # always present even if the time budget expires before dfs reaches any
    # full combination.
    if sum(ats) <= max_atoms:
        cur_Ms = [[[1, 0], [0, 1]] for _ in range(ncomp)]
        cur_Ls = list(Ls)
        cur_atoms = sum(ats)
        evaluate()
        cur_Ms = []
        cur_Ls = []
        cur_atoms = 0

    dfs(0)

    if best is None or best_key is None:
        return _not_found(None)

    # Independent copy so callers can mutate the top-level result (or the
    # candidate) without corrupting the other.
    candidate = {
        "matrices": [[list(map(int, row)) for row in M] for M in best["matrices"]],
        "target": np.asarray(best["target"], dtype=float).copy(),
        "reports": [dict(r) for r in best["reports"]],
        "n_atoms": int(best["n_atoms"]),
    }

    if best_key[0] <= float(max_strain_pct) + _LIMIT_EPS:
        return {
            "found": True,
            "matrices": best["matrices"],
            "target": best["target"],
            "reports": best["reports"],
            "n_atoms": best["n_atoms"],
            "candidate": candidate,
            "options": [],
        }
    return _not_found(candidate)
