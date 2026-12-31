"""2D supercell matching for heterostructure assembly (task 16b).

Given the primitive in-plane lattices of several 2D components (2x2 numpy
arrays whose COLUMNS are the lattice vectors) and the number of atoms per
primitive cell, search for integer supercell matrices that bring every
component onto one common target lattice with strain below ``max_strain_pct``.

Enumeration is general integer matrices ``M`` (2x2, det > 0) per component,
combined with the original square-diagonal enumeration.  No rotation is
searched; the target always comes from :func:`app.strain.choose_target` and
every per-component report comes from :func:`app.strain.strain_report`, so the
reported strain is exactly what a caller recomputes from ``L @ M`` and the
target.  Ranking: smallest max_abs strain first, then fewest atoms.

This module never touches secrets, keys, or configuration.
"""

from __future__ import annotations

import time
from functools import lru_cache
from typing import Any

import numpy as np

from app.strain import choose_target, strain_report

_NOT_FOUND_OPTIONS: list[str] = [
    "allow more strain (raise max_strain_pct)",
    "allow more atoms (raise max_atoms)",
    "allow rotation",
    "change layers or materials",
]

_LIMIT_EPS = 1e-9


def _as_lattice(L: Any) -> np.ndarray:
    arr = np.asarray(L, dtype=float)
    if arr.shape != (2, 2):
        raise ValueError(f"lattice must be 2x2, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("lattice contains non-finite values")
    return arr


def _lattice_key(L: Any) -> bytes:
    return np.ascontiguousarray(np.asarray(L, dtype=float)).tobytes()


@lru_cache(maxsize=1 << 16)
def _strain_report_cached(L: bytes, T: bytes) -> dict[str, Any]:
    Larr = np.frombuffer(L, dtype=float).reshape(2, 2).copy()
    Tarr = np.frombuffer(T, dtype=float).reshape(2, 2).copy()
    return dict(strain_report(Larr, Tarr))


@lru_cache(maxsize=4096)
def _choose_target_cached(
    Ls: tuple[bytes, ...],
    stiffness: tuple[float | None, ...] | None,
    rigid: tuple[bool, ...],
) -> np.ndarray:
    lats = [np.frombuffer(b, dtype=float).reshape(2, 2).copy() for b in Ls]
    stiff = None if stiffness is None else list(stiffness)
    return choose_target(lats, stiffness=stiff, rigid=list(rigid)).copy()


def _square_candidates(
    L: np.ndarray, atoms_per_cell: int, max_atoms: int
) -> list[tuple[list[list[int]], np.ndarray, int]]:
    out: list[tuple[list[list[int]], np.ndarray, int]] = []
    if atoms_per_cell <= 0 or max_atoms < atoms_per_cell:
        return out
    max_n = int(np.floor(np.sqrt(float(max_atoms) / float(atoms_per_cell))))
    for n in range(1, max_n + 1):
        atoms = n * n * int(atoms_per_cell)
        if atoms > max_atoms:
            continue
        M = [[n, 0], [0, n]]
        L_super = L * float(n)
        out.append((M, np.asarray(L_super, dtype=float), atoms))
    out.sort(key=lambda x: x[2])
    return out


def _general_candidates(
    L: np.ndarray, atoms_per_cell: int, max_atoms: int,
    B: int = 4, cap: int = 300,
) -> list[tuple[list[list[int]], np.ndarray, int]]:
    out: list[tuple[list[list[int]], np.ndarray, int, tuple]] = []
    if atoms_per_cell <= 0 or max_atoms < atoms_per_cell:
        return []
    for a in range(-B, B + 1):
        for b in range(-B, B + 1):
            for c in range(-B, B + 1):
                for d in range(-B, B + 1):
                    det = a * d - b * c
                    if det <= 0:
                        continue
                    atoms = det * int(atoms_per_cell)
                    if atoms > max_atoms:
                        continue
                    if b == 0 and c == 0 and a == d:
                        continue
                    max_abs = max(abs(a), abs(b), abs(c), abs(d))
                    sum_abs = abs(a) + abs(b) + abs(c) + abs(d)
                    sort_key = (atoms, max_abs, sum_abs)
                    M = [[a, b], [c, d]]
                    L_super = np.asarray(L @ np.array(M, dtype=float), dtype=float)
                    out.append((M, L_super, atoms, sort_key))
    out.sort(key=lambda x: x[3])
    seen: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    uniq: list[tuple[list[list[int]], np.ndarray, int]] = []
    for M, L_super, atoms, _ in out:
        key = (tuple(M[0]), tuple(M[1]))
        if key in seen:
            continue
        seen.add(key)
        uniq.append((M, L_super, atoms))
        if len(uniq) >= cap:
            break
    return uniq


def _component_candidates(
    L: np.ndarray, atoms_per_cell: int, max_atoms: int, rigid: bool,
) -> list[tuple[list[list[int]], np.ndarray, int]]:
    diag = _square_candidates(L, atoms_per_cell, max_atoms)
    if rigid:
        return diag
    diag_keys = {(tuple(M[0]), tuple(M[1])) for M, _, _ in diag}
    general = _general_candidates(L, atoms_per_cell, max_atoms)
    filtered = [g for g in general if (tuple(g[0][0]), tuple(g[0][1])) not in diag_keys]
    combined = diag + filtered
    combined.sort(key=lambda c: c[2])
    return combined


def _is_diag(M: list[list[int]]) -> bool:
    return M[0][1] == 0 and M[1][0] == 0


def _candidate_valid(reports: list[dict[str, Any]], rigid: list[bool]) -> bool:
    # A rotational symmetry of a Bravais lattice need not be a symmetry of
    # its atomic basis. strain_to_target applies pure strain only.
    return all(
        report["rotation_deg"] <= 1e-6
        and (not fixed or report["max_abs_pct"] <= _LIMIT_EPS)
        for report, fixed in zip(reports, rigid)
    )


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
    exact_atoms: int | None = None,
    time_budget_s: float = 20.0,
) -> dict[str, Any]:
    ncomp = len(lattices)
    if ncomp == 0 or len(atoms_per_cell) != ncomp:
        return _not_found(None)

    Ls = [_as_lattice(L) for L in lattices]
    ats = [int(a) for a in atoms_per_cell]

    stiff: list[float | None] | None = stiffness
    if stiff is not None:
        stiff = [stiff[i] if i < len(stiff) else None for i in range(ncomp)]
    rig: list[bool] | None = rigid
    if rig is not None:
        rig = [bool(rig[i]) if i < len(rig) else False for i in range(ncomp)]
    else:
        rig = [False] * ncomp

    stiff_key: tuple[float | None, ...] | None = None
    if stiff is not None:
        stiff_key = tuple(float(s) if s is not None else None for s in stiff)
    rig_key = tuple(bool(r) for r in rig)

    cand_lists = [_component_candidates(Ls[i], ats[i], int(max_atoms), bool(rig[i])) for i in range(ncomp)]
    if any(len(c) == 0 for c in cand_lists):
        return _not_found(None)

    diag_lists = [[c for c in cl if _is_diag(c[0])] for cl in cand_lists]
    general_lists = [[c for c in cl if not _is_diag(c[0])] for cl in cand_lists]
    if any(len(d) == 0 for d in diag_lists):
        diag_lists = [list(cl) for cl in cand_lists]

    t0 = time.time()
    budget = float(time_budget_s)
    timed_out = {"v": False}

    best: dict[str, Any] | None = None
    best_key: tuple[float, int] | None = None
    best_any: dict[str, Any] | None = None
    best_any_key: tuple[float, int] | None = None
    cur_Ms: list[list[list[int]]] = []
    cur_Ls: list[np.ndarray] = []
    cur_atoms = {"v": 0}

    def reset_cur() -> None:
        cur_Ms.clear()
        cur_Ls.clear()
        cur_atoms["v"] = 0

    def time_ok() -> bool:
        return (time.time() - t0) < budget

    def evaluate() -> None:
        nonlocal best, best_key, best_any, best_any_key
        if timed_out["v"]:
            return
        if exact_atoms is not None and cur_atoms["v"] != exact_atoms:
            return
        if cur_atoms["v"] > max_atoms:
            return
        # For a rotation-free deformation with principal strains bounded
        # by e, ||T-L||_F <= e ||L||_F. The triangle inequality cheaply rules
        # out incompatible trial bases before running a nonlinear optimizer.
        # Keep diagonal candidates for the closest-miss diagnostic.
        if best_any is not None and any(not _is_diag(m) for m in cur_Ms):
            bounds = [
                (0.0 if fixed else max_strain_pct / 100.0) * np.linalg.norm(lat)
                for lat, fixed in zip(cur_Ls, rig)
            ]
            if any(
                np.linalg.norm(cur_Ls[0] - cur_Ls[i]) > bounds[0] + bounds[i] + 1e-7
                for i in range(1, ncomp)
            ):
                return
        try:
            target = _choose_target_cached(
                tuple(_lattice_key(L) for L in cur_Ls), stiff_key, rig_key
            )
            target = np.asarray(target, dtype=float)
            t_key = _lattice_key(target)
            reports = [_strain_report_cached(_lattice_key(L), t_key) for L in cur_Ls]
        except (np.linalg.LinAlgError, ValueError):
            return
        worst = max(float(r["max_abs_pct"]) for r in reports)
        key = (worst, cur_atoms["v"])
        if best_any_key is None or key < best_any_key:
            best_any_key = key
            best_any = {
                "matrices": [[list(map(int, row)) for row in M] for M in cur_Ms],
                "target": np.asarray(target, dtype=float).copy(),
                "reports": [dict(r) for r in reports],
                "n_atoms": int(cur_atoms["v"]),
            }
        valid = _candidate_valid(reports, rig)
        if valid and (best_key is None or key < best_key):
            best_key = key
            best = {
                "matrices": [[list(map(int, row)) for row in M] for M in cur_Ms],
                "target": np.asarray(target, dtype=float).copy(),
                "reports": [dict(r) for r in reports],
                "n_atoms": int(cur_atoms["v"]),
            }
        if valid and best_key is not None and best_key[0] <= _LIMIT_EPS:
            timed_out["v"] = True

    def make_dfs(candidate_lists: list[list[tuple]]) -> Any:
        list_mins = [min((c[2] for c in cl), default=0) for cl in candidate_lists]
        suffix_min = [0] * (ncomp + 1)
        for i in range(ncomp - 1, -1, -1):
            suffix_min[i] = list_mins[i] + suffix_min[i + 1]

        def dfs(idx: int) -> None:
            if timed_out["v"]:
                return
            if idx == ncomp:
                if time_ok():
                    evaluate()
                return
            for M, L_super, at in candidate_lists[idx]:
                if not time_ok():
                    timed_out["v"] = True
                    return
                if timed_out["v"]:
                    return
                if cur_atoms["v"] + at > max_atoms:
                    continue
                if cur_atoms["v"] + at + suffix_min[idx + 1] > max_atoms:
                    continue
                cur_Ms.append(M)
                cur_Ls.append(L_super)
                cur_atoms["v"] += at
                dfs(idx + 1)
                cur_atoms["v"] -= at
                cur_Ls.pop()
                cur_Ms.pop()
                if timed_out["v"]:
                    return
        return dfs

    # Phase 0: identity combo
    if sum(ats) <= max_atoms and time_ok():
        cur_Ms.extend([[[1, 0], [0, 1]] for _ in range(ncomp)])
        cur_Ls.extend(list(Ls))
        cur_atoms["v"] = sum(ats)
        evaluate()
        reset_cur()

    # Phase 1: diagonal-only combos
    if not timed_out["v"] and time_ok():
        dfs = make_dfs(diag_lists)
        dfs(0)
        reset_cur()

    # Phase 2: one-general combos
    if not timed_out["v"] and time_ok():
        # 2a: cheap sweep: general candidate paired with smallest diag of others
        smallest_diag = [cl[0] if cl else None for cl in diag_lists]
        for i in range(ncomp):
            if timed_out["v"] or not time_ok():
                break
            if not general_lists[i]:
                continue
            if any(smallest_diag[j] is None for j in range(ncomp) if j != i):
                continue
            base_atoms = sum(int(smallest_diag[j][2]) for j in range(ncomp) if j != i)
            for M, L_super, at in general_lists[i]:
                if timed_out["v"]:
                    break
                if not time_ok():
                    timed_out["v"] = True
                    break
                if base_atoms + at > max_atoms:
                    break
                combo_Ms = []
                combo_Ls = []
                total = 0
                for j in range(ncomp):
                    if j == i:
                        combo_Ms.append(M)
                        combo_Ls.append(L_super)
                        total += int(at)
                    else:
                        o = smallest_diag[j]
                        combo_Ms.append(o[0])
                        combo_Ls.append(o[1])
                        total += int(o[2])
                cur_Ms[:] = combo_Ms
                cur_Ls[:] = combo_Ls
                cur_atoms["v"] = total
                evaluate()
            reset_cur()
            if timed_out["v"]:
                break
        # 2b: full one-general cross products
        if (not timed_out["v"] and time_ok()
                and not (best_key is not None and best_key[0] <= float(max_strain_pct) + _LIMIT_EPS)):
            for i in range(ncomp):
                if timed_out["v"] or not time_ok():
                    break
                if not general_lists[i]:
                    continue
                combined = [diag_lists[j] if j != i else general_lists[j] for j in range(ncomp)]
                if any(len(c) == 0 for c in combined):
                    continue
                dfs = make_dfs(combined)
                dfs(0)
                reset_cur()

    # Phase 3: full search (time permitting).
    if (not timed_out["v"] and time_ok()
            and not (best_key is not None and best_key[0] <= float(max_strain_pct) + _LIMIT_EPS)):
        dfs = make_dfs(cand_lists)
        dfs(0)
        reset_cur()

    if best is None or best_key is None:
        cand = best_any
        return _not_found(cand)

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
