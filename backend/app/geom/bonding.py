"""Periodic bond-graph machinery (SPEC_STRUCTURES_V2 section 3).

Layers are found from *bonding* — connected components of the periodic bond
graph — never by clustering atom heights. That is the core fix for the
deployed bug where every atom of a 6-atom cell was counted as its own
"layer" (SPEC section 0).

Two bonding engines:

* ``CrystalNN`` + ``pymatgen.analysis.dimensionality.get_structure_components``
  (Larsen dimensionality) — the accurate default, used for structures up to
  :data:`CRYSTALNN_MAX_SITES` atoms (CrystalNN becomes slow beyond that).
* A covalent-radius cutoff (:data:`CUTOFF_SCALE` x the sum of covalent radii)
  with a union-find that tracks lattice translations — the fast fallback for
  large structures and for anything CrystalNN cannot handle. The tracked
  translations give each component's dimensionality (the rank of its
  self-translation sublattice) and, for 2D components, the layer normal.

Everything here is a pure function of the input structure: nothing mutates
it, and no randomness is involved.

Failure modes
-------------
* ``TypeError`` for anything that is not a pymatgen ``Structure``.
* ``ValueError`` from :func:`layer_normal` for components that are not 2D.
* If CrystalNN raises on an odd structure the cutoff engine is used instead
  (logged, not raised) — measuring must never crash a build.
* Elements without a tabulated covalent radius form no cutoff bonds; in the
  degenerate case of *no* known radii at all every atom is its own 0D
  component. The CrystalNN engine (which needs no radii table) is unaffected.
* 2D components whose pymatgen orientation is missing force a re-run on the
  cutoff engine so a normal is always available.
"""

from __future__ import annotations

import logging
import warnings
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from pymatgen.core import Structure
from pymatgen.analysis.local_env import CrystalNN
from pymatgen.analysis.dimensionality import get_structure_components

try:  # optional at import time, mirroring app.validate (no import cycle)
    from pymatgen.core.molecule_structure_comparator import CovalentRadius

    #: Element symbol -> covalent radius in Å (pymatgen 2026.x location).
    _COVALENT_RADII: dict[str, float] = dict(CovalentRadius.radius)
except ImportError:  # pragma: no cover - depends on the pymatgen build
    _COVALENT_RADII = {}

log = logging.getLogger(__name__)

#: Structures above this site count skip CrystalNN (too slow) and use the
#: cutoff engine (SPEC section 3: "over about 200 atoms").
CRYSTALNN_MAX_SITES = 200

#: Cutoff bonds are pairs closer than ``CUTOFF_SCALE`` x the sum of the two
#: covalent radii (SPEC section 3: 1.25 x).
CUTOFF_SCALE = 1.25


# --------------------------------------------------------------------------------------
# Components
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Component:
    """One connected component of the periodic bond graph.

    Attributes:
        dimensionality: 0 (molecule/flake), 1 (chain/ribbon), 2 (layer/slab)
            or 3 (bulk), from the component's self-translation sublattice.
        site_ids: indices of the member sites in the *input* structure.
        normal: unit Cartesian layer normal for 2D components, else ``None``.
            It need NOT be along c — black phosphorus stacks along b.
        method: ``"crystalnn"`` or ``"cutoff"`` — which engine produced it.
    """

    dimensionality: int
    site_ids: tuple[int, ...]
    normal: Optional[tuple[float, float, float]]
    method: str


def bonded_components(
    structure: Structure,
    *,
    method: str = "auto",
    crystalnn_max_sites: int = CRYSTALNN_MAX_SITES,
) -> list[Component]:
    """Connected components of ``structure``'s periodic bond graph.

    Args:
        structure: pymatgen ``Structure`` (never mutated).
        method: ``"auto"`` (default; CrystalNN up to ``crystalnn_max_sites``
            atoms, cutoff beyond), ``"crystalnn"`` or ``"cutoff"`` (forced).
        crystalnn_max_sites: site-count cutoff for ``"auto"``.

    Returns:
        Components sorted by their smallest site index (deterministic order
        for both engines), each with dimensionality, member site ids and —
        for 2D components — the unit Cartesian layer normal.

    Raises:
        TypeError: ``structure`` is not a pymatgen ``Structure``.
        ValueError: unknown ``method``.
    """
    if not isinstance(structure, Structure):
        raise TypeError(
            f"expected a pymatgen Structure, got {type(structure).__name__}"
        )
    if method not in ("auto", "crystalnn", "cutoff"):
        raise ValueError(
            f"method must be 'auto', 'crystalnn' or 'cutoff', got {method!r}"
        )

    components: list[Component]
    if method == "cutoff" or (
        method == "auto" and structure.num_sites > crystalnn_max_sites
    ):
        components = _cutoff_components(structure)
    else:
        try:
            components = _crystalnn_components(structure)
        except Exception as exc:  # noqa: BLE001 - measuring never crashes a build
            log.warning(
                "CrystalNN failed on %s (%d sites: %s); "
                "falling back to the covalent-cutoff engine",
                structure.composition.reduced_formula,
                structure.num_sites,
                exc,
            )
            components = _cutoff_components(structure)

    if any(
        c.dimensionality == 2 and c.normal is None for c in components
    ):  # pragma: no cover - pymatgen always supplies an orientation today
        log.warning(
            "a 2D component had no orientation; re-measuring with the "
            "cutoff engine so a layer normal is available"
        )
        components = _cutoff_components(structure)

    return sorted(components, key=lambda c: min(c.site_ids))


def layer_normal(component: Component) -> tuple[float, float, float]:
    """Unit Cartesian normal of a 2D :class:`Component`.

    The normal need NOT be along c: black phosphorus layers have their
    normal along b. Sign is canonical (first non-negligible of z, y, x is
    positive) so repeated measurements agree.

    Raises:
        TypeError: ``component`` is not a :class:`Component`.
        ValueError: the component is not 2D, or carries no normal.
    """
    if not isinstance(component, Component):
        raise TypeError(
            f"expected a geom Component, got {type(component).__name__}"
        )
    if component.dimensionality != 2:
        raise ValueError(
            "layer_normal needs a 2D component, got dimensionality "
            f"{component.dimensionality}"
        )
    if component.normal is None:  # pragma: no cover - guarded upstream
        raise ValueError("2D component carries no measured normal")
    return component.normal


# --------------------------------------------------------------------------------------
# Normals from Miller indices
# --------------------------------------------------------------------------------------


def normal_from_miller(
    structure: Structure, hkl: Sequence[int]
) -> tuple[float, float, float]:
    """Unit Cartesian normal of the ``(h k l)`` plane family of ``structure``.

    The plane normal is along the reciprocal vector
    ``g = h*b1 + k*b2 + l*b3`` (no 2pi convention; ``b_i`` are the columns of
    ``lattice.inv_matrix`` so ``a_i . b_j = delta_ij``).
    """
    g = structure.lattice.inv_matrix @ np.asarray(hkl, dtype=float)
    return _canonical_unit(g)


def _canonical_unit(vector: np.ndarray) -> tuple[float, float, float]:
    """Unit vector along ``vector`` with a canonical sign.

    Flipped so the first non-negligible component of (z, y, x) is positive:
    hexagonal/honeycomb layers get +z, black phosphorus gets +b.
    """
    v = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(v))
    if norm == 0.0:
        raise ValueError("cannot normalise a zero vector")
    v = v / norm
    for axis in (2, 1, 0):  # z first, then y, then x
        if abs(v[axis]) > 1e-12:
            if v[axis] < 0.0:
                v = -v
            break
    return (float(v[0]), float(v[1]), float(v[2]))


# --------------------------------------------------------------------------------------
# CrystalNN engine
# --------------------------------------------------------------------------------------


def _crystalnn_components(structure: Structure) -> list[Component]:
    """Components via CrystalNN + Larsen dimensionality (accurate engine).

    CrystalNN emits ``UserWarning``s when a structure carries no oxidation
    states ("covalent or atomic radii will be used") — harmless for the
    layered fixtures and slabs this measures, so the warnings are silenced
    locally rather than polluting every build log.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        bonded = CrystalNN().get_bonded_structure(structure)
        raw = get_structure_components(
            bonded, inc_orientation=True, inc_site_ids=True
        )
    components: list[Component] = []
    for comp in raw:
        dim = int(comp["dimensionality"])
        site_ids = tuple(int(i) for i in comp["site_ids"])
        normal: Optional[tuple[float, float, float]] = None
        if dim == 2:
            orientation = comp.get("orientation")
            if orientation is not None:
                hkl = tuple(int(x) for x in orientation)
                if any(hkl):
                    normal = normal_from_miller(structure, hkl)
        components.append(
            Component(
                dimensionality=dim,
                site_ids=site_ids,
                normal=normal,
                method="crystalnn",
            )
        )
    return components


# --------------------------------------------------------------------------------------
# Covalent-cutoff engine (union-find with lattice-translation tracking)
# --------------------------------------------------------------------------------------


class _TranslationUnionFind:
    """Union-find over sites carrying integer lattice-translation offsets.

    Each site ``i`` holds an offset ``s_i`` (an integer triple) relative to
    its component root. A bond between site ``u`` and the image of site
    ``v`` translated by ``t`` (neighbour position ``f_v + t`` next to
    ``f_u``) constrains ``s_v - s_u = t``. Merging two trees respects the
    constraint; a bond inside one tree yields a *cycle vector*
    ``s_u + t - s_v`` — a lattice translation that maps the component onto
    itself. The rank of the cycle vectors is the component's dimensionality.
    """

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.offset = [np.zeros(3, dtype=int) for _ in range(n)]
        self.cycles: dict[int, list[np.ndarray]] = defaultdict(list)

    def find(self, i: int) -> tuple[int, np.ndarray]:
        """``(root, offset)`` with path compression; offset is rel. to root."""
        path: list[int] = []
        node = i
        while self.parent[node] != node:
            path.append(node)
            node = self.parent[node]
        total = np.zeros(3, dtype=int)
        for member in reversed(path):
            total = total + self.offset[member]
            self.parent[member] = node
            self.offset[member] = total
        return node, total

    def union(self, u: int, v: int, translation: np.ndarray) -> None:
        """Merge per the bond ``f_v + translation`` adjacent to ``f_u``."""
        root_u, s_u = self.find(u)
        root_v, s_v = self.find(v)
        if root_u == root_v:
            cycle = s_u + translation - s_v
            if np.any(cycle):
                self.cycles[root_u].append(cycle)
            return
        self.parent[root_v] = root_u
        # After this, find(v) = (root_u, s_v + delta); need s_v' - s_u = t.
        self.offset[root_v] = s_u + translation - s_v


def _cutoff_components(structure: Structure) -> list[Component]:
    """Components via a 1.25x-covalent-radii cutoff + translation union-find.

    A pair bonds when its periodic distance is at most
    ``CUTOFF_SCALE * (r_cov_i + r_cov_j)``. Pairs with a missing tabulated
    radius never bond. Dimensionality is the rank of the component's cycle
    vectors; a 2D component's normal is the cross product of its two
    shortest independent in-plane translations.
    """
    n = structure.num_sites
    uf = _TranslationUnionFind(n)
    radii = [
        _COVALENT_RADII.get(site.specie.symbol, None) for site in structure
    ]
    known = [r for r in radii if r is not None]
    if n == 0 or not known:
        return [
            Component(0, (i,), None, "cutoff") for i in range(n)
        ]

    r_max = CUTOFF_SCALE * 2.0 * max(known)
    for i, neighbors in enumerate(structure.get_all_neighbors(r_max)):
        if radii[i] is None:
            continue
        for neighbor in neighbors:
            j = int(neighbor.index)
            if radii[j] is None:
                continue
            if neighbor.nn_distance <= CUTOFF_SCALE * (radii[i] + radii[j]):
                translation = np.rint(np.asarray(neighbor.image)).astype(int)
                uf.union(i, j, translation)

    members: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        members[uf.find(i)[0]].append(i)

    components: list[Component] = []
    for root, site_ids in members.items():
        cycles = [c for c in uf.cycles.get(root, []) if np.any(c)]
        dim = _sublattice_rank(cycles)
        normal: Optional[tuple[float, float, float]] = None
        if dim == 2:
            t1, t2 = _two_independent_translations(cycles)
            cart = structure.lattice.matrix
            normal = _canonical_unit(
                np.cross(t1 @ cart, t2 @ cart)
            )
        components.append(
            Component(dim, tuple(sorted(site_ids)), normal, "cutoff")
        )
    return components


def _sublattice_rank(cycles: list[np.ndarray]) -> int:
    """Dimensionality 0..3 = rank of the component's self-translations."""
    if not cycles:
        return 0
    return int(np.linalg.matrix_rank(np.array(cycles, dtype=float)))


def _two_independent_translations(
    cycles: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """The two shortest independent cycle vectors (best-conditioned normal).

    ``cycles`` is non-empty with rank >= 2 (2D component).
    """
    ordered = sorted(cycles, key=lambda c: (int(np.dot(c, c)), tuple(c)))
    first = ordered[0]
    for candidate in ordered[1:]:
        if np.linalg.matrix_rank(
            np.array([first, candidate], dtype=float)
        ) == 2:
            return first, candidate
    raise AssertionError(  # pragma: no cover - rank >= 2 guarantees a pair
        "2D component has no pair of independent translations"
    )


__all__ = [
    "CUTOFF_SCALE",
    "CRYSTALNN_MAX_SITES",
    "Component",
    "bonded_components",
    "layer_normal",
    "normal_from_miller",
]
