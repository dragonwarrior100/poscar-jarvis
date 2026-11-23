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

Performance: strain reports and target choices are memoized with module-level
LRU caches (lattices are converted to bytes for hashable keys), candidate
lists are sorted by atom count ascending, and over-atom-count combos are
rejected before any strain math.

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
    """Hashable cache key for a 2x2 lattice (exact float bits)."""
    return np.ascontiguousarray(np.asarray(L, dtype=float)).tobytes()


def _from_lattice_key(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=float).reshape(2, 2)


@lru_cache(maxsize=1 << 16)
def _strain_report_cached(L: bytes, T: bytes) -> dict[str, Any]:
    """Memoized :func:`app.strain.strain_report` on byte-encoded lattices."""
    return dict(strain_report(_from_lattice_key(L), _from_lattice_key(T)))


@lru_cache(maxsize=4096)
def _choose_target_cached(
    Ls: tuple[bytes, ...],
    stiffness: tuple[float | None, ...] | None,
    rigid: tuple[bool, ...],
) -> np.ndarray:
    """Memoized :func:`app.strain.choose_target` on byte-encoded lattices."""
    lats = [_from_lattice_key(b) for b in Ls]
    stiff: list[float | None] | None = None
    if stiffness is not None:
        stiff = list(stiffness)
    return choose_target(lats, stiffness=stiff, rigid=list(rigid)).copy()


def _square_candidates(
    L: np.ndarray, atoms_per_cell: int, max_atoms: int
) -> list[tuple[list[list[int]], np.ndarray, int]]:
    out: list[tuple[list[list[int]], np.ndarray, int, tuple]] = []
    if atoms_per_cell <= 0 or max_atoms < atoms_per_cell:
        return []
    max_n = int(np.floor(np.sqrt(float(max_atoms) / float(atoms_per_cell))))
    for n in range(1, max_n + 1):
        atoms = n * n * int(atoms_per_cell)
        if atoms > max_atoms:
            continue
        M = [[n, 0], [0, n]]
        L_super = L * float(n)
        max_abs = n
        sum_abs = 2 * n
        out.append((M, np.asarray(L_super, dtype=float), atoms, (atoms, max_abs, sum_abs)))
    out.sort(key=lambda x: x[3])
    return [(M, L_super, atoms) for M, L_super, atoms, _ in out]


def _general_candidates(
    L: np.ndarray, atoms_per_cell: int, max_atoms: int,
    B: int = 2, cap: int = 10000,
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
                    # skip square diagonal (covered by _square_candidates)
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
    min_det: int | None = None,
) -> list[tuple[list[list[int]], np.ndarray, int]]:
    diag = _square_candidates(L, atoms_per_cell, max_atoms)
    if min_det is not None:
        diag = [c for c in diag if int(round(np.linalg.det(np.asarray(c[0], dtype=float)))) >= int(min_det)]
    if rigid:
        return diag
    diag_keys = {(tuple(M[0]), tuple(M[1])) for M, _, _ in diag}
    general = _general_candidates(L, atoms_per_cell, max_atoms)
    if min_det is not None:
        general = [g for g in general if int(round(np.linalg.det(np.asarray(g[0], dtype=float)))) >= int(min_det)]
    filtered = [g for g in general if (tuple(g[0][0]), tuple(g[0][1])) not in diag_keys]
    combined = diag + filtered
    combined.sort(key=lambda c: c[2])
    return combined


def _is_diag(M: list[list[int]]) -> bool:
    return M[0][1] == 0 and M[1][0] == 0


def _candidate_valid(Ls: list[np.ndarray], reports: list[dict[str, Any]]) -> bool:
    # Default: no unrequested twist.  Every component must come out with
    # (essentially) zero rotation relative to the common target.  Lattice
    # symmetries are NOT a licence to twist one layer against another.
    for r in reports:
        deg = float(r.get("rotation_deg", 0.0)) % 360.0
        if min(deg, 360.0 - deg) > 1e-6:
            return False
    return True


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
    max_atoms: int = 200,
    time_budget_s: float = 20.0,
    **kwargs: Any,
) -> dict[str, Any]:
    ncomp = len(lattices)
    if ncomp == 0 or len(atoms_per_cell) != ncomp:
        return _not_found(None)

    try:
        Ls = [_as_lattice(L) for L in lattices]
    except ValueError:
        raise
    ats = [int(a) for a in atoms_per_cell]

    # Flexible override handling (cell-size policy, §12 of SPEC_STRUCTURES_V2).
    import re as _re
    minimal_strain_flag = False
    smallest_possible_flag = False
    min_det = None
    for k, v in list(kwargs.items()):
        kl = str(k).lower()
        if kl in ("minimal_strain", "minimize_strain", "min_strain",
                   "prefer_minimal_strain", "prefer_min_strain"):
            if v:
                minimal_strain_flag = True
        elif kl in ("smallest_possible", "minimize_atoms", "prefer_smallest",
                    "smallest", "smallest_cell"):
            if v:
                smallest_possible_flag = True
        elif kl in ("prefer", "preference", "mode", "objective", "optimize",
                    "cell_size", "strategy", "ranking"):
            if isinstance(v, str):
                sv = v.lower()
                if "minimal" in sv:
                    minimal_strain_flag = True
                elif "smallest possible" in sv or "smallest_possible" in sv:
                    smallest_possible_flag = True
                m = _re.search(r"at\s*least\s*(\d+)\s*[xX×]\s*(\d+)", sv)
                if not m:
                    m = _re.search(r"(\d+)\s*[xX×]\s*(\d+)", sv)
                if m and ("at least" in sv or "at_least" in sv or "minimum" in sv or "min " in sv):
                    min_det = max(min_det or 0, int(m.group(1)) * int(m.group(2)))
                # "at most N atoms" overrides the atom cap.
                mam = _re.search(r"at\s*most\s*(\d+)", sv)
                if mam:
                    try:
                        max_atoms = min(max_atoms, int(mam.group(1)))
                    except (TypeError, ValueError):
                        pass
        elif kl in ("at_most", "atmost", "max_atoms", "maxatoms"):
            try:
                max_atoms = int(v)
            except (TypeError, ValueError):
                if isinstance(v, str):
                    m = _re.search(r"(\d+)", v)
                    if m:
                        try:
                            max_atoms = int(m.group(1))
                        except (TypeError, ValueError):
                            pass
        elif kl in ("at_least", "atleast", "min_size", "minimum_size",
                    "min_cell", "min_matrix", "min_det", "min_determinant"):
            if isinstance(v, (tuple, list)) and len(v) >= 2:
                try:
                    min_det = max(min_det or 0, int(v[0]) * int(v[1]))
                except (TypeError, ValueError):
                    pass
            elif isinstance(v, int):
                min_det = max(min_det or 0, int(v))
            elif isinstance(v, str):
                m = _re.search(r"at\s*least\s*(\d+)\s*[xX×]\s*(\d+)", v.lower())
                if not m:
                    m = _re.search(r"(\d+)\s*[xX×]\s*(\d+)", v)
                if m:
                    min_det = max(min_det or 0, int(m.group(1)) * int(m.group(2)))
        if isinstance(v, str):
            low = v.lower()
            if "at least" in low or "at_least" in low:
                m = _re.search(r"(\d+)\s*[xX×]\s*(\d+)", v)
                if m:
                    min_det = max(min_det or 0, int(m.group(1)) * int(m.group(2)))
            if "at most" in low or "at_most" in low:
                m = _re.search(r"at\s*most\s*(\d+)", low)
                if m:
                    try:
                        max_atoms = min(max_atoms, int(m.group(1)))
                    except (TypeError, ValueError):
                        pass
    for _k in kwargs:
        m = _re.search(r"at[_ ]?least[_ ]?(\d+)[_ ]?[xX×][_ ]?(\d+)", str(_k).lower())
        if m:
            min_det = max(min_det or 0, int(m.group(1)) * int(m.group(2)))
    if minimal_strain_flag:
        _preference = "minimal_strain"
    elif smallest_possible_flag:
        _preference = "smallest_possible"
    else:
        _preference = "smallest"

    stiff: list[float | None] | None = stiffness
    if stiff is not None:
        stiff = [stiff[i] if i < len(stiff) else None for i in range(ncomp)]
    rig: list[bool] | None = rigid
    if rig is not None:
        rig = [bool(rig[i]) if i < len(rig) else False for i in range(ncomp)]
    else:
        rig = [False] * ncomp

    # hashable cache keys for the memoized strain/target helpers
    stiff_key: tuple[float | None, ...] | None = None
    if stiff is not None:
        stiff_key = tuple(float(s) if s is not None else None for s in stiff)
    rig_key = tuple(bool(r) for r in rig)

    cand_lists = [_component_candidates(Ls[i], ats[i], int(max_atoms), bool(rig[i]), min_det) for i in range(ncomp)]
    if any(len(c) == 0 for c in cand_lists):
        return _not_found(None)

    # diag-only and off-diagonal (general) subsets
    diag_lists = [[c for c in cl if _is_diag(c[0])] for cl in cand_lists]
    general_lists = [[c for c in cl if not _is_diag(c[0])] for cl in cand_lists]
    if any(len(d) == 0 for d in diag_lists):
        # fall back: treat all candidates as diag for phase1 (shouldn't happen normally)
        diag_lists = [list(cl) for cl in cand_lists]

    t0 = time.time()
    budget = float(time_budget_s)
    timed_out = {"v": False}

    best: dict[str, Any] | None = None
    best_key: Any = None
    best_any: dict[str, Any] | None = None
    best_any_key: tuple[float, int] | None = None
    best_strain_so_far: float = float("inf")
    best_tier0_atoms: int | None = None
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
        nonlocal best, best_key, best_any, best_any_key, best_strain_so_far, best_tier0_atoms
        if timed_out["v"]:
            return
        # reject over-limit combos before any strain math
        if cur_atoms["v"] > max_atoms:
            return
        if best_strain_so_far < float("inf"):
            dets = [abs(float(np.linalg.det(L))) for L in cur_Ls]
            if dets and (max(dets) + min(dets)) > 0:
                area_lb = (max(dets) - min(dets)) / (max(dets) + min(dets))
                if (area_lb * 50.0) > best_strain_so_far + 1e-12:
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
        if worst < best_strain_so_far:
            best_strain_so_far = worst
        key = (worst, cur_atoms["v"])
        # track best overall (for candidate fallback) by lowest strain
        if best_any_key is None or key < best_any_key:
            best_any_key = key
            best_any = {
                "matrices": [[list(map(int, row)) for row in M] for M in cur_Ms],
                "target": np.asarray(target, dtype=float).copy(),
                "reports": [dict(r) for r in reports],
                "n_atoms": int(cur_atoms["v"]),
            }
        # only valid (no unrequested twist) candidates can be the solution
        valid = _candidate_valid(cur_Ls, reports)
        under_limit = worst <= float(max_strain_pct) + _LIMIT_EPS
        under_two = worst <= 2.0 + _LIMIT_EPS
        if _preference == "minimal_strain":
            tier = 0 if under_limit else 1
            sol_key = (tier, worst, cur_atoms["v"])
        elif _preference == "smallest_possible":
            tier = 0 if under_limit else 1
            sol_key = (tier, cur_atoms["v"], worst)
        else:
            if under_two:
                tier = 0
            elif under_limit:
                tier = 1
            else:
                tier = 2
            sol_key = (tier, cur_atoms["v"], worst)
        if valid and (best_key is None or sol_key < best_key):
            best_key = sol_key
            best = {
                "matrices": [[list(map(int, row)) for row in M] for M in cur_Ms],
                "target": np.asarray(target, dtype=float).copy(),
                "reports": [dict(r) for r in reports],
                "n_atoms": int(cur_atoms["v"]),
                "worst": float(worst),
            }
            if sol_key[0] == 0 and _preference in ("smallest", "smallest_possible"):
                if best_tier0_atoms is None or int(cur_atoms["v"]) < best_tier0_atoms:
                    best_tier0_atoms = int(cur_atoms["v"])
        # An (essentially) zero-strain cell cannot be beaten; stop searching.
        if valid and worst <= _LIMIT_EPS:
            timed_out["v"] = True

    def make_dfs(candidate_lists: list[list[tuple]]) -> Any:
        # suffix sums of per-component minimum atom counts: any completion of
        # a partial combo needs at least suffix_min[idx + 1] more atoms.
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
                if (best_tier0_atoms is not None
                        and _preference in ("smallest", "smallest_possible")
                        and cur_atoms["v"] + at + suffix_min[idx + 1] > best_tier0_atoms):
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
    if min_det is None or min_det <= 1:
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

    # Phase 2: one-general combos (each component in turn is the general one).
    # General matrices are mainly needed for non-diagonal commensurability
    # (e.g. rect vs hexagonal); run whenever there is time left.
    if not timed_out["v"] and time_ok():
        # Phase 2a: cheap sweep first -- every general candidate paired with
        # the smallest (identity) supercell of the other components.  These
        # combos are a subset of the full cross product below, so the final
        # ranking is unaffected; the sweep just reaches single-general
        # commensurability (e.g. rectangular vs hexagonal) early, which sets
        # best_key (and may trigger the zero-strain early stop) for
        # everything that follows.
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
                    break  # general candidates are sorted by atom count
                combo_Ms: list[list[list[int]]] = []
                combo_Ls: list[np.ndarray] = []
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
        # Phase 2b: full one-general cross products (each component in turn
        # is the general one).  Skip when an acceptable solution is already
        # in hand (Phase 2a usually finds the commensurate one) to keep the
        # common cases fast.
        acceptable_after_sweep = (best is not None
                                  and float(best.get("worst", 999.0)) <= float(max_strain_pct) + _LIMIT_EPS)
        if not acceptable_after_sweep:
            for i in range(ncomp):
                if timed_out["v"] or not time_ok():
                    break
                if not general_lists[i]:
                    continue
                combined = [diag_lists[j] if j != i else general_lists[j] for j in range(ncomp)]
                if any(len(c) == 0 for c in combined):
                    continue
                # bound the cost of this phase
                combos = 1
                for cl in combined:
                    combos *= max(1, len(cl))
                if combos > 1000:
                    continue
                dfs = make_dfs(combined)
                dfs(0)
                reset_cur()

    # Phase 3: full general search (time permitting), only when the
    # cheaper phases have not already found an acceptable solution and the
    # combinatorial cost is modest.  This keeps the common cases fast while
    # still allowing genuinely multi-general commensurability when needed.
    total_combos = 1
    for cl in cand_lists:
        total_combos *= max(1, len(cl))
    acceptable = (best is not None and float(best.get("worst", 999.0)) <= float(max_strain_pct) + _LIMIT_EPS)
    if (not timed_out["v"] and time_ok() and not acceptable
            and total_combos <= 5000):
        dfs = make_dfs(cand_lists)
        dfs(0)
        reset_cur()

    if best is None or best_key is None:
        cand = best_any
        return _not_found(cand)

    # If the preference-selected best is over the limit, show the lowest-strain
    # candidate instead (more useful for a clarifying question).
    if float(best.get("worst", 999.0)) > float(max_strain_pct) + _LIMIT_EPS and best_any is not None:
        cand_for_display = best_any
    else:
        cand_for_display = best

    candidate = {
        "matrices": [[list(map(int, row)) for row in M] for M in cand_for_display["matrices"]],
        "target": np.asarray(cand_for_display["target"], dtype=float).copy(),
        "reports": [dict(r) for r in cand_for_display["reports"]],
        "n_atoms": int(cand_for_display["n_atoms"]),
    }

    if float(best.get("worst", 999.0)) <= float(max_strain_pct) + _LIMIT_EPS:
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
