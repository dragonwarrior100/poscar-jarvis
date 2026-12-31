"""Periodic bond-graph machinery (SPEC_STRUCTURES_V2 section 3).

Layers are found from *bonding* — connected components of the periodic bond
graph — never by clustering atom heights. That is the core fix for the
deployed bug where every atom of a 6-atom cell was counted as its own
"layer" (SPEC section 0).

Two bonding engines:

* A covalent-radius cutoff (:data:`CUTOFF_SCALE` x the sum of covalent radii)
  with a union-find that tracks lattice translations — the **default for
  every structure**. The tracked translations give each component's
  dimensionality (the rank of its self-translation sublattice) and, for 2D
  components, the layer normal. It measures a 6-atom cell in well under a
  millisecond and a 1000-atom cell in ~0.1 s.
* ``CrystalNN`` + ``pymatgen.analysis.dimensionality.get_structure_components``
  (Larsen dimensionality) — the *fallback*, reserved for results the cutoff
  engine cannot trust (missing covalent radii, no bonds at all) and only for
  structures up to :data:`CRYSTALNN_MAX_SITES` atoms, because CrystalNN
  costs ~15 ms at 6 atoms and ~0.9 s at 50-200 atoms — several hundred
  times the cutoff engine on the same cell.

Both engines agree on every structure this app measures (verified against
the task 10 fixtures, cut slabs, bulks, boxed molecules and supercells),
which is why the fast engine is the default and CrystalNN is only consulted
when the cutoff result is *suspect* (see :func:`_cutoff_result_is_suspect`).

Everything here is a pure function of the input structure: nothing mutates
it, and no randomness is involved.

Failure modes
-------------
* ``TypeError`` for anything that is not a pymatgen ``Structure``.
* ``ValueError`` from :func:`layer_normal` for components that are not 2D.
* If CrystalNN raises on an odd structure the cutoff result is kept
  (logged, not raised) — measuring must never crash a build.
* Elements without a tabulated covalent radius form no cutoff bonds, which
  makes the result suspect; the CrystalNN engine (which needs no radii
  table) is then consulted for cells up to
  :data:`CRYSTALNN_MAX_SITES` atoms, and beyond that cap the cutoff result
  is kept with a log note.
* In the degenerate case of *no* known radii at all every atom is its own
  0D component — same fallback rule as the previous bullet.
* 2D components whose measured orientation is missing force a re-run on the
  cutoff engine so a normal is always available.
"""

from __future__ import annotations

import logging
import warnings
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Sequence

import numpy as np
from pymatgen.analysis.dimensionality import get_structure_components
from pymatgen.analysis.local_env import CrystalNN
from pymatgen.core import Structure

try:  # optional at import time, mirroring app.validate (no import cycle)
    from pymatgen.core.molecule_structure_comparator import CovalentRadius

    #: Element symbol -> covalent radius in Å (pymatgen 2026.x location).
    _COVALENT_RADII: dict[str, float] = dict(CovalentRadius.radius)
except ImportError:  # pragma: no cover - depends on the pymatgen build
    _COVALENT_RADII = {}

log = logging.getLogger(__name__)

#: CrystalNN is only ever used as the *fallback* engine (the covalent-radius
#: cutoff engine is the default), and only for structures up to this many
#: atoms: CrystalNN costs ~15 ms at 6 atoms and ~0.9 s at 50-200, while the
#: cutoff engine handles the same cells in 0.3-20 ms (task 10 profiling).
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
        method: ``"auto"`` (default; the covalent-cutoff engine, falling
            back to CrystalNN only when the cutoff result is suspect and the
            cell is at most ``crystalnn_max_sites`` atoms), ``"crystalnn"``
            or ``"cutoff"`` (forced; a forced CrystalNN failure falls back to
            the cutoff engine so measuring never crashes).
        crystalnn_max_sites: site-count cap for any CrystalNN run.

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
    if method == "cutoff":
        components = _cutoff_components(structure)
    elif method == "crystalnn":
        # Forced CrystalNN; a failure falls back to the cutoff engine so
        # measuring never crashes a build.
        try:
            components = _crystalnn_components(structure)
        except Exception as exc:  # noqa: BLE001 - measuring never crashes a build
            log.warning(
                "forced CrystalNN failed on %s (%d sites: %s); "
                "falling back to the covalent-cutoff engine",
                structure.composition.reduced_formula,
                structure.num_sites,
                exc,
            )
            components = _cutoff_components(structure)
    elif structure.num_sites > crystalnn_max_sites:
        # Auto, too big for CrystalNN: cutoff is the only engine available.
        components = _cutoff_components(structure)
    else:
        # Auto within the cap: cutoff is the default; CrystalNN is only
        # consulted when the cutoff result is suspect. The cutoff pass runs
        # exactly once and its result is kept unless the fallback succeeds.
        cutoff_components = _cutoff_components(structure)
        if _cutoff_result_is_suspect(structure, cutoff_components):
            try:
                components = _crystalnn_components(structure)
            except Exception as exc:  # noqa: BLE001 - measuring never crashes a build
                log.warning(
                    "CrystalNN failed on %s (%d sites: %s); "
                    "keeping the covalent-cutoff result",
                    structure.composition.reduced_formula,
                    structure.num_sites,
                    exc,
                )
                components = cutoff_components
        else:
            components = cutoff_components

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
    radii = np.array(
        [_COVALENT_RADII.get(site.specie.symbol, np.nan) for site in structure]
    )
    if n == 0 or np.isnan(radii).all():
        return [Component(0, (i,), None, "cutoff") for i in range(n)]

    # Use the same neighbor list as get_all_neighbors, without constructing
    # a Python PeriodicNeighbor for every candidate pair. Explicit sites
    # preserve pymatgen's coincident-site exclusion. NaN never passes <=.
    i, j, images, distances = structure.get_neighbor_list(
        r=CUTOFF_SCALE * 2.0 * np.nanmax(radii), sites=structure.sites
    )
    bonded = distances <= CUTOFF_SCALE * (radii[i] + radii[j])
    edges = np.column_stack((i[bonded], j[bonded], np.rint(images[bonded]))).astype(
        np.int64
    )
    # Every arrangement gets its own element-specific bond test. On
    # a fixed alloy lattice, longer bonds can change with each ordering.
    # If the shortest-cutoff subset alone connects ALL sites in 3D, no
    # additional edges can change its membership or increase its rank.
    # Never infer a lower-dimensional component from this subset.
    small = n <= 512 and len(edges) <= 4096
    if small:
        cell = np.asarray(structure.lattice.matrix, dtype=np.float64).tobytes()
        core = distances[bonded] <= CUTOFF_SCALE * 2.0 * radii.min()
        if not core.all() and core.sum() >= n + 2:
            base = _small_components(n, cell, edges[core].tobytes())
            if len(base) == 1 and base[0].dimensionality == 3:
                return list(base)
    if len(edges) > 1 and np.any(np.diff(edges[:, 0]) < 0):
        edges = edges[np.argsort(edges[:, 0], kind="stable")]
    if small:
        return list(_small_components(n, cell, edges.tobytes()))
    return _graph_components(n, structure.lattice.matrix, edges)


@lru_cache(maxsize=16)
def _small_components(n: int, cell: bytes, edges: bytes) -> tuple[Component, ...]:
    matrix = np.frombuffer(cell, dtype=np.float64).reshape(3, 3)
    graph = np.frombuffer(edges, dtype=np.int64).reshape(-1, 5)
    return tuple(_graph_components(n, matrix, graph))


def _graph_components(n: int, cart: np.ndarray, edges: np.ndarray) -> list[Component]:
    uf = _TranslationUnionFind(n)
    for edge in edges:
        uf.union(int(edge[0]), int(edge[1]), edge[2:])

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
            normal = _canonical_unit(np.cross(t1 @ cart, t2 @ cart))
        components.append(Component(dim, tuple(sorted(site_ids)), normal, "cutoff"))
    return components


def _cutoff_result_is_suspect(
    structure: Structure, components: Sequence[Component]
) -> bool:
    """Whether the cutoff engine's answer can be trusted for ``structure``.

    ``True`` in exactly two cases:

    (a) any element in the structure lacks a tabulated covalent radius in
        :data:`_COVALENT_RADII` — such sites form no cutoff bonds, so the
        graph may be artificially fragmented;
    (b) the structure has at least two sites yet every component is a
        single-site 0D component, i.e. the cutoff engine found no bonds at
        all — either a genuine molecular crystal or a radii/cutoff mismatch,
        which CrystalNN can disambiguate.
    """
    if any(site.specie.symbol not in _COVALENT_RADII for site in structure):
        return True
    if structure.num_sites >= 2 and all(
        comp.dimensionality == 0 and len(comp.site_ids) == 1
        for comp in components
    ):
        return True
    return False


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
