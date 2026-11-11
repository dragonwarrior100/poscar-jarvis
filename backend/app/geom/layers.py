"""Layer statistics measured from bonding (SPEC_STRUCTURES_V2 section 3).

:func:`layer_stats` finds the 2D bonded components of a structure and
measures, for each, its thickness *unwrapped through the periodic axis*
(the complement of the largest internal gap along the layer normal), plus
the interlayer gaps between consecutive layers — plane to plane and nearest
atom to atom. Every number is measured from the final structure; nothing is
copied from an intent or a template.

``measure_vacuum`` lives in :mod:`app.geom.vacuum`; this module adds
:func:`layer_stats` (measured layer geometry) and :func:`extract_layers`
(cut N consecutive layers out of a layered bulk and rebuild a 2D cell,
normal along z — SPEC section 3, task 11).

Failure modes
-------------
* ``TypeError`` for anything that is not a pymatgen ``Structure``.
* A structure with no 2D components (bulk crystal, isolated molecule)
  returns ``n_layers == 0`` with empty layers/gaps and ``normal is None`` —
  it is a measurement result, not an error.
* All 2D components are measured against the *first* component's normal.
  Components that are parallel (stacked layers, twisted bilayers) are exact;
  a hypothetical structure holding two non-parallel 2D components would
  report bands projected onto the first normal, which is meaningless for
  the second — nothing in tasks 10..22 builds such a cell.
* Plane-to-plane gaps are clamped at 0: two laterally side-by-side layers
  (not stacked) overlap in projection, and a negative "gap" would be
  nonsense rather than a measurement.
* Layer thickness of a flat single-plane layer (graphene) is exactly 0.
* :func:`extract_layers` raises ``ValueError`` for: no bonded 2D component
  (a 3D bulk needs a slab cut, not layer extraction), 2D components with
  non-parallel normals, ``n`` below 1 or above the available layer count,
  a non-positive vacuum, a degenerate resulting cell height, or an
  in-plane lattice that could not be determined from integer lattice
  combinations within the search range.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from pymatgen.core import Lattice, Structure

from app.geom.bonding import bonded_components, layer_normal
from app.geom.vacuum import measure_vacuum, period_along_normal


@dataclass(frozen=True)
class LayerInfo:
    """One measured 2D layer.

    Attributes:
        site_ids: member site indices in the input structure.
        thickness_A: layer thickness in Å, unwrapped through the periodic
            axis (the complement of the largest internal gap along the
            normal). Flat single-plane layers measure 0.
    """

    site_ids: tuple[int, ...]
    thickness_A: float


@dataclass(frozen=True)
class LayerStats:
    """Measured layer geometry of a structure.

    Attributes:
        n_layers: number of 2D bonded components (0 for bulk/molecules).
        normal: unit Cartesian layer normal, or ``None`` when ``n_layers``
            is 0. Need NOT be along c (black phosphorus stacks along b).
        cell_height_A: cell height along the normal (the projection period),
            or ``None`` when ``n_layers`` is 0.
        layers: measured layers ordered along the normal.
        gaps_plane_A: plane-to-plane gaps (Å) between consecutive layers in
            cyclic order (including the wrap-around pair); empty when
            ``n_layers < 2``.
        gaps_atom_A: nearest atom-to-atom distances (Å) for the same
            consecutive pairs, minimum-image; empty when ``n_layers < 2``.
    """

    n_layers: int
    normal: Optional[tuple[float, float, float]]
    cell_height_A: Optional[float]
    layers: tuple[LayerInfo, ...]
    gaps_plane_A: tuple[float, ...]
    gaps_atom_A: tuple[float, ...]


def layer_stats(structure: Structure) -> LayerStats:
    """Measure the 2D layers of ``structure`` (never mutated).

    Layers are the 2D connected components of the periodic bond graph —
    never a clustering of atom heights. Thickness is unwrapped along the
    periodic projection axis, so a layer split across the cell boundary
    still measures its true thickness.

    Raises:
        TypeError: ``structure`` is not a pymatgen ``Structure``.
        ValueError: propagated from :func:`period_along_normal` if the
            layer normal has no rational period (cannot happen for a
            measured component normal, which is lattice-rational by
            construction).
    """
    if not isinstance(structure, Structure):
        raise TypeError(
            f"expected a pymatgen Structure, got {type(structure).__name__}"
        )
    two_d = [
        c
        for c in bonded_components(structure)
        if c.dimensionality == 2
    ]
    if not two_d:
        return LayerStats(0, None, None, (), (), ())

    normal = np.asarray(two_d[0].normal, dtype=float)
    normal /= np.linalg.norm(normal)
    height = period_along_normal(structure.lattice, normal)

    # Per-layer bands along the normal: [start, end] in unwrapped axis
    # coordinates. Unwrapping uses the layer's own largest internal gap,
    # which is exactly "unwrapped through the bond graph" for a connected
    # layer: the band is the complement of that gap.
    bands: list[tuple[float, float, tuple[int, ...], float]] = []
    for component in two_d:
        site_ids = tuple(int(i) for i in component.site_ids)
        projections = structure.cart_coords[list(site_ids)] @ normal
        folded = np.sort(np.mod(projections, height))
        if folded.size == 1:
            start = end = float(folded[0])
        else:
            interior = np.diff(folded)
            wrap_gap = folded[0] + height - folded[-1]
            k = int(np.argmax(np.append(interior, wrap_gap)))
            if k < folded.size - 1:
                start = float(folded[k + 1])
                end = float(folded[k]) + height
            else:  # largest gap is the wrap-around: band spans [q0, q_last]
                start = float(folded[0])
                end = float(folded[-1])
        bands.append((start, end, site_ids, end - start))

    # Order layers along the normal (stable, deterministic).
    order = sorted(range(len(bands)), key=lambda i: (bands[i][0], bands[i][1]))
    bands = [bands[i] for i in order]

    layers = tuple(
        LayerInfo(site_ids=site_ids, thickness_A=thickness)
        for _start, _end, site_ids, thickness in bands
    )

    gaps_plane: list[float] = []
    gaps_atom: list[float] = []
    if len(bands) >= 2:
        frac = structure.frac_coords
        for i in range(len(bands)):
            j = (i + 1) % len(bands)
            next_start = bands[j][0] + (height if j == 0 else 0.0)
            gaps_plane.append(max(next_start - bands[i][1], 0.0))
            # Minimum-image nearest atom-atom distance: exact for interlayer
            # separations (well inside one cell) and wrap-aware.
            distances = structure.lattice.get_all_distances(
                frac[list(bands[i][2])], frac[list(bands[j][2])]
            )
            gaps_atom.append(float(distances.min()))

    return LayerStats(
        n_layers=len(layers),
        normal=(float(normal[0]), float(normal[1]), float(normal[2])),
        cell_height_A=height,
        layers=layers,
        gaps_plane_A=tuple(gaps_plane),
        gaps_atom_A=tuple(gaps_atom),
    )


# --------------------------------------------------------------------------------------
# Layer extraction (SPEC section 3, task 11)
# --------------------------------------------------------------------------------------

#: Integer search range for in-plane lattice vectors: every combination
#: ``m*a1 + n*a2 + p*a3`` with ``m, n, p`` in ``[-r, r]`` is tested for
#: perpendicularity to the layer normal. Layered crystals have low-index
#: normals, so r = 3 is generous (the fixtures need only r = 1).
_IN_PLANE_SEARCH_RANGE = 3

#: Perpendicularity tolerance: ``|t . n| <= tol * |t|`` with ``n`` a unit
#: normal. Exact lattice combinations are perpendicular to far better than
#: this in double precision; the tolerance only absorbs rounding noise.
_PERPENDICULAR_TOL = 1e-6

#: Rank-2 independence check for two candidate in-plane vectors.
_INDEPENDENCE_TOL = 1e-6

#: Cap on Gauss-reduction iterations (2D Lagrange reduction terminates in
#: a handful of steps; the cap only guards against a pathological loop).
_GAUSS_MAX_STEPS = 100


@dataclass(frozen=True)
class LayerExtraction:
    """Result of :func:`extract_layers` — the structure plus MEASURED facts.

    Attributes:
        structure: the extracted 2D cell (normal along z, c = stack
            thickness + requested vacuum, atoms from Cartesian coordinates).
        n_layers: measured 2D layer count of ``structure`` (bond graph).
        nsites: atom count of ``structure``.
        thickness_A: measured stack thickness (Å) along the normal: the
            complement of the largest internal gap of the projected atom
            band, unwrapped through the periodic axis.
        vacuum_A: measured vacuum (Å): the largest periodic gap along the
            normal of ``structure``, wrap-around included.
        cell_height_A: cell height (Å) along the normal (= lattice c,
            which is parallel to z by construction).
        normal: measured unit layer normal of ``structure`` (``(0, 0, 1)``
            up to floating-point noise, canonical sign).
        a_A: measured in-plane lattice length a (Å).
        b_A: measured in-plane lattice length b (Å).
        gamma_deg: measured in-plane angle gamma (degrees).
        selected: site indices of each chosen layer in the *input*
            structure, in stack order (bottom first).
    """

    structure: Structure
    n_layers: int
    nsites: int
    thickness_A: float
    vacuum_A: float
    cell_height_A: float
    normal: tuple[float, float, float]
    a_A: float
    b_A: float
    gamma_deg: float
    selected: tuple[tuple[int, ...], ...]


def extract_layers(
    structure: Structure,
    n: int = 1,
    start: Optional[int] = None,
    vacuum: float = 20.0,
) -> LayerExtraction:
    """Cut ``n`` consecutive layers from a layered structure, rebuild a 2D cell.

    The chosen layers keep their Cartesian positions (so the original
    stacking between them is preserved); the new cell is built from the
    in-plane translation lattice of the input cell perpendicular to the
    layer normal (Gauss-reduced to a compact basis), with the normal
    rotated onto Cartesian z and ``c = stack thickness + vacuum``.

    Layers are 2D connected components of the periodic bond graph — never
    a clustering of atom heights — ordered along the measured normal.
    ``start`` (default 0) selects the first layer; the choice wraps
    cyclically, and a wrapped layer is translated by one cell height along
    the normal so consecutive stacking is kept across the boundary.

    Args:
        structure: pymatgen ``Structure`` (never mutated).
        n: number of consecutive layers to extract (>= 1).
        start: index of the first layer along the stacking direction
            (``None`` = 0); wrapped modulo the available layer count.
        vacuum: vacuum (Å) to add above the stack (> 0).

    Returns:
        :class:`LayerExtraction` — every reported fact is *measured* from
        the final structure, never copied from the arguments.

    Raises:
        TypeError: ``structure`` is not a pymatgen ``Structure``.
        ValueError: no bonded 2D component (3D bulk / molecule); 2D
            components with non-parallel normals; ``n < 1`` or ``n`` above
            the available layers; ``start`` not an integer; vacuum not
            positive; degenerate resulting cell; no in-plane lattice found.
    """
    if not isinstance(structure, Structure):
        raise TypeError(
            f"expected a pymatgen Structure, got {type(structure).__name__}"
        )
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    if start is not None and (
        isinstance(start, bool) or not isinstance(start, int)
    ):
        raise ValueError(f"start must be an integer or None, got {start!r}")
    if not vacuum > 0.0:
        raise ValueError(
            f"vacuum must be positive (got {vacuum!r}): a 2D cell needs "
            "separation along the normal or the layers overlap their own "
            "periodic images"
        )

    two_d = [
        c for c in bonded_components(structure) if c.dimensionality == 2
    ]
    if not two_d:
        raise ValueError(
            f"{structure.composition.reduced_formula} has no bonded 2D "
            "layer to extract: the bond graph is 3D (or 0D). A 3D bulk "
            "needs a Miller-index slab cut, not layer extraction"
        )

    normal = np.asarray(layer_normal(two_d[0]), dtype=float)
    normal /= np.linalg.norm(normal)
    for component in two_d[1:]:
        other = np.asarray(layer_normal(component), dtype=float)
        if abs(float(np.dot(normal, other / np.linalg.norm(other)))) < (
            1.0 - _PERPENDICULAR_TOL
        ):
            raise ValueError(
                "2D components with non-parallel layer normals cannot be "
                "extracted into one cell (nothing in this app builds them)"
            )
    height = period_along_normal(structure.lattice, normal)

    # Per-layer bands along the normal, unwrapped through the periodic
    # axis (same measurement as layer_stats uses for thickness). The
    # folded projections are kept per site: an atom whose band straddles
    # the cell boundary is later lifted by one cell height onto its band
    # position, so a split layer is never glued to its own image.
    bands: list[tuple[float, float, tuple[int, ...], np.ndarray]] = []
    for component in two_d:
        site_ids = tuple(sorted(int(i) for i in component.site_ids))
        projections = structure.cart_coords[list(site_ids)] @ normal
        folded = np.mod(projections, height)
        band_start, band_end = _unwrapped_band(projections, height)
        bands.append((band_start, band_end, site_ids, folded))
    bands.sort(key=lambda b: (b[0], b[1]))

    total = len(bands)
    if n > total:
        raise ValueError(
            f"requested {n} consecutive layers but the structure has only "
            f"{total}"
        )
    start_index = 0 if start is None else start % total

    # Choose n consecutive layers (cyclically); a layer picked after the
    # wrap is translated by one cell height so it stacks above the rest.
    # Per chosen layer, every atom is unwrapped onto the layer's band:
    # q = folded + height if folded < band_start else folded.
    chosen: list[tuple[tuple[int, ...], np.ndarray, float, float]] = []
    for i in range(n):
        index = start_index + i
        band_start, band_end, site_ids, folded = bands[index % total]
        wrap_shift = height if index >= total else 0.0
        q = folded + np.where(folded < band_start, height, 0.0) + wrap_shift
        chosen.append((site_ids, q, band_start + wrap_shift, band_end + wrap_shift))

    stack_lo = min(band_lo for _ids, _q, band_lo, _hi in chosen)
    stack_hi = max(band_hi for _ids, _q, _lo, band_hi in chosen)
    stack_thickness = stack_hi - stack_lo
    new_height = stack_thickness + vacuum
    if new_height <= 0.0:  # pragma: no cover - vacuum > 0 forbids this
        raise ValueError("degenerate extraction: zero cell height")

    # In-plane lattice vectors of the input cell perpendicular to the
    # normal, Gauss-reduced. They are lattice translations, so the chosen
    # layers stay periodic under them; the reduced pair keeps the cell
    # compact (e.g. the hexagonal a1/a2 pair, not a1/a1+a2 supercell).
    v1, v2 = _in_plane_basis(structure.lattice, normal)

    # Frame with the normal as +z: in-plane components in (u, w), zero z.
    u = v1 / np.linalg.norm(v1)
    w = np.cross(normal, u)
    w /= np.linalg.norm(w)
    a_vec = np.array([np.dot(v1, u), np.dot(v1, w), 0.0])
    b_vec = np.array([np.dot(v2, u), np.dot(v2, w), 0.0])
    c_vec = np.array([0.0, 0.0, new_height])
    lattice = Lattice(np.array([a_vec, b_vec, c_vec]))

    # Atoms from Cartesian coordinates; the lift onto the band is a pure
    # normal translation, which is exact: any lattice vector realising the
    # +height normal period differs from it by an in-plane lattice vector,
    # and the new cell absorbs in-plane lattice translations by wrapping.
    # The stack is then centred in the cell along the normal.
    species = []
    cart = []
    for site_ids, q, _band_lo, _band_hi in chosen:
        positions = structure.cart_coords[list(site_ids)]
        in_u = positions @ u
        in_w = positions @ w
        for j, site_id in enumerate(site_ids):
            cart.append([float(in_u[j]), float(in_w[j]), float(q[j])])
            species.append(structure[site_id].specie)
    cart = np.asarray(cart, dtype=float)
    z_mid = (cart[:, 2].min() + cart[:, 2].max()) / 2.0
    cart[:, 2] += new_height / 2.0 - z_mid

    frac = np.mod(lattice.get_fractional_coords(cart), 1.0)
    extracted = Structure(lattice, species, frac)

    # Facts, MEASURED on the final structure (never copied from above).
    new_stats = layer_stats(extracted)
    new_normal = (
        np.asarray(new_stats.normal, dtype=float)
        if new_stats.normal is not None
        else np.array([0.0, 0.0, 1.0])
    )
    new_normal /= np.linalg.norm(new_normal)
    measured_vacuum = measure_vacuum(extracted, new_normal)
    projections = extracted.cart_coords @ new_normal
    band_lo, band_hi = _unwrapped_band(projections, new_height)
    measured_thickness = band_hi - band_lo

    return LayerExtraction(
        structure=extracted,
        n_layers=new_stats.n_layers,
        nsites=extracted.num_sites,
        thickness_A=float(measured_thickness),
        vacuum_A=float(measured_vacuum),
        cell_height_A=float(new_height),
        normal=(float(new_normal[0]), float(new_normal[1]), float(new_normal[2])),
        a_A=float(extracted.lattice.a),
        b_A=float(extracted.lattice.b),
        gamma_deg=float(extracted.lattice.gamma),
        selected=tuple(site_ids for site_ids, _q, _lo, _hi in chosen),
    )


def _unwrapped_band(
    projections: np.ndarray, height: float
) -> tuple[float, float]:
    """Projected band [start, end] of one layer, unwrapped through the axis.

    The band is the complement of the largest gap between consecutive
    projections modulo ``height`` (wrap-around gap included), so a layer
    split across the cell boundary still measures its true extent.
    A single projection measures [p, p] (a flat layer: zero thickness).
    """
    folded = np.sort(np.mod(np.asarray(projections, dtype=float), height))
    if folded.size == 1:
        return float(folded[0]), float(folded[0])
    interior = np.diff(folded)
    wrap_gap = folded[0] + height - folded[-1]
    k = int(np.argmax(np.append(interior, wrap_gap)))
    if k < folded.size - 1:
        return float(folded[k + 1]), float(folded[k]) + height
    return float(folded[0]), float(folded[-1])


def _in_plane_basis(
    lattice: Lattice, normal: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-reduced basis ``(v1, v2)`` of lattice vectors perpendicular to ``normal``.

    Candidates are integer combinations ``m*a1 + n*a2 + p*a3`` with
    coefficients in ``[-r, r]`` (:data:`_IN_PLANE_SEARCH_RANGE`); the two
    shortest independent perpendicular vectors are Lagrange-reduced so the
    cell is compact (angle between 60 and 120 degrees).

    Raises:
        ValueError: fewer than two independent in-plane vectors exist in
            the search range (degenerate or pathological cell).
    """
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    r = _IN_PLANE_SEARCH_RANGE
    m = np.arange(-r, r + 1)
    combos = np.stack(
        np.meshgrid(m, m, m, indexing="ij"), axis=-1
    ).reshape(-1, 3)
    combos = combos[np.any(combos != 0, axis=1)]
    cart = combos @ np.asarray(lattice.matrix, dtype=float)
    lengths = np.linalg.norm(cart, axis=1)
    parallel = np.abs(cart @ n)
    perpendicular = (lengths > 0.0) & (parallel <= _PERPENDICULAR_TOL * lengths)

    candidates = sorted(
        (
            (float(lengths[i]), tuple(int(x) for x in combos[i]), cart[i])
            for i in range(len(combos))
            if perpendicular[i]
        ),
        key=lambda item: (item[0], item[1]),
    )
    if not candidates:
        raise ValueError(
            "no lattice vector perpendicular to the layer normal within "
            f"Miller-combination range +-{r}: cannot build an in-plane cell"
        )

    v1 = np.asarray(candidates[0][2], dtype=float)
    v2: Optional[np.ndarray] = None
    for _length, _combo, vector in candidates[1:]:
        if np.linalg.norm(np.cross(v1, vector)) > (
            _INDEPENDENCE_TOL * float(np.linalg.norm(v1)) * float(np.linalg.norm(vector))
        ):
            v2 = np.asarray(vector, dtype=float)
            break
    if v2 is None:
        raise ValueError(
            "found only one in-plane lattice direction perpendicular to "
            "the layer normal: cannot build a 2D cell"
        )
    return _gauss_reduce(v1, v2)


def _gauss_reduce(
    v1: np.ndarray, v2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Lagrange/Gauss reduction of a 2D lattice basis.

    Returns ``(b1, b2)`` with ``|b1| <= |b2|`` and
    ``|b1 . b2| <= |b1|^2 / 2`` (angle between 60 and 120 degrees).
    """
    a, b = np.array(v1, dtype=float), np.array(v2, dtype=float)
    for _step in range(_GAUSS_MAX_STEPS):
        if float(np.dot(b, b)) < float(np.dot(a, a)):
            a, b = b, a
        k = int(np.rint(np.dot(a, b) / np.dot(a, a)))
        if k == 0:
            break
        b = b - k * a
    return a, b


__all__ = [
    "LayerExtraction",
    "LayerInfo",
    "LayerStats",
    "extract_layers",
    "layer_stats",
]
