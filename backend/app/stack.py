"""Heterostructure stack assembly (task 16c).

Pure geometry: put already-matched 2D components (c axis along z, one
shared in-plane lattice) into a single vertical stack with explicit or
"auto" interfacial gaps, lateral shifts (named stacking presets or
explicit fractional shifts) and vacuum between the periodic images.

This module never mutates its inputs, never calls the network, and never
reads configuration or secrets.  Lattice matching and strain are task 16d
(``app.match`` / ``app.strain``); twisting (commensurate-angle search) is
rejected here until that lands.

Contract (tasks/task16c.verify.py)::

    assemble_stack(components, order, interfaces=None, vacuum_A=20.0) -> Structure

    components: dict id -> Structure (c axis along z). All components must
        already share the same in-plane lattice (within 1e-6); otherwise
        ValueError mentioning "lattice".
    order: ids from bottom to top (every component id exactly once).
    interfaces: optional list of dicts {"between": [lower_id, upper_id],
        "gap_A": float | "auto", "shift_frac": [x, y] | "AA" | "AB" | "BA",
        "twist_deg": 0}.  A missing interface defaults to gap 3.3 A, shift AA.
    gap_A is the plane-to-plane distance: lowest z of the upper component
        minus highest z of the lower one.
    "auto" gap: the smallest gap in steps of 0.05 A at which every
        cross-interface atom pair (minimum image in-plane) is at least
        0.85 x (sum of pymatgen van der Waals radii) apart.
    Stacking presets are shifts of the UPPER component in fractional
        in-plane coordinates (gamma = 120 convention):
        AA = [0, 0], AB = [1/3, 2/3], BA = [2/3, 1/3].
        Presets 2H, AA' and 3R are NOT implemented: ValueError naming the
        preset.  shift "search" raises ValueError listing the named
        stackings (there are no energies to search).  twist_deg != 0 raises
        ValueError mentioning "twist".
    vacuum_A is the TOTAL vacuum between periodic images:
        c = (zmax - zmin) + vacuum_A; the stack is centered so the vacuum
        splits evenly above and below.

The returned Structure carries site_properties["component"] = component id
per site (plus any site properties the components already had) and keeps
the common in-plane lattice exactly, with c along z.  Inputs are never
modified.

Failure modes (all ValueError, nothing is guessed silently):
    - unknown / duplicate / missing component ids in ``order``;
    - mismatched in-plane lattices, or a component whose c axis is not
      along z / in-plane vectors not in the xy plane;
    - degenerate in-plane lattice;
    - negative vacuum, negative or non-numeric gap, malformed shift;
    - interface whose "between" is not a consecutive pair in ``order``;
    - unsupported stacking preset, "search", or nonzero twist;
    - "auto" gap: an element without a van der Waals radius, or no gap
      up to 20 A satisfying the 0.85 x vdW criterion.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Mapping, Sequence

import numpy as np
from pymatgen.core import Element, Lattice, Structure

from app.geom.bonding import _COVALENT_RADII, CUTOFF_SCALE

__all__ = [
    "AUTO_GAP_MAX_A",
    "AUTO_GAP_STEP_A",
    "AUTO_GAP_VDW_FACTOR",
    "DEFAULT_GAP_A",
    "STACKING_PRESETS",
    "assemble_stack",
]

#: Default plane-to-plane interfacial gap (A), SPEC section 8.
DEFAULT_GAP_A = 3.3
#: "auto" gap search granularity (A).
AUTO_GAP_STEP_A = 0.05
#: "auto" gap search upper bound (A).
AUTO_GAP_MAX_A = 20.0
#: "auto" gap acceptance factor on the sum of van der Waals radii.
AUTO_GAP_VDW_FACTOR = 0.85
#: Tolerance for "components share the same in-plane lattice".
LATTICE_TOL = 1e-6
#: Tolerance for "the c axis is along z" on input components.
Z_TOL = 1e-6

#: Named stacking presets, as shifts of the UPPER component in fractional
#: in-plane coordinates (cell with gamma = 120).
STACKING_PRESETS: dict[str, tuple[float, float]] = {
    "AA": (0.0, 0.0),
    "AB": (1.0 / 3.0, 2.0 / 3.0),
    "BA": (2.0 / 3.0, 1.0 / 3.0),
}
_NAMED_STACKINGS = "AA, AB, BA"
_UNIMPLEMENTED_PRESETS = ("2H", "AA'", "3R")

# Integer offsets searched around the nearest lattice point for the
# in-plane minimum image (sufficient for any cell with in-plane angles
# between 60 and 120 degrees).
_OFFSETS = np.array([[i, j] for i in (-1.0, 0.0, 1.0) for j in (-1.0, 0.0, 1.0)])


@lru_cache(maxsize=256)
def _vdw_radius(symbol: str) -> float:
    """Van der Waals radius (A) of an element, from pymatgen."""
    radius = Element(symbol).van_der_waals_radius
    if radius is None:
        raise ValueError(
            f"gap 'auto' needs a van der Waals radius for element {symbol!r}, "
            "but pymatgen has none; set gap_A explicitly"
        )
    return float(radius)


def _species_vdw(sp: Any) -> float:
    """Van der Waals radius of a site's species (Element or Species)."""
    el = getattr(sp, "element", sp)
    symbol = getattr(el, "symbol", str(el))
    return _vdw_radius(symbol)


def _parse_gap(value: Any, lower: Any, upper: Any) -> float | str:
    """Parse an interface's gap_A: a non-negative float or the string "auto"."""
    if value is None:
        return DEFAULT_GAP_A
    if isinstance(value, str):
        if value.strip().lower() == "auto":
            return "auto"
        raise ValueError(
            f"gap_A for interface {lower!r}->{upper!r} must be a non-negative "
            f"number or 'auto', got {value!r}"
        )
    try:
        gap = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"gap_A for interface {lower!r}->{upper!r} must be a non-negative "
            f"number or 'auto', got {value!r}"
        ) from None
    if not np.isfinite(gap):
        raise ValueError(
            f"gap_A for interface {lower!r}->{upper!r} must be finite, got {value!r}"
        )
    if gap < 0.0:
        raise ValueError(
            f"gap_A for interface {lower!r}->{upper!r} must be non-negative, got {gap}"
        )
    return gap


def _parse_shift(value: Any, lower: Any, upper: Any) -> tuple[float, float]:
    """Parse an interface's shift_frac: a preset name or an [x, y] pair."""
    if value is None:
        return (0.0, 0.0)
    if isinstance(value, str):
        name = value.strip()
        if name.lower() == "search":
            raise ValueError(
                f"shift 'search' is not supported for interface {lower!r}->{upper!r}: "
                f"there are no energies to rank stackings; choose a named stacking: "
                f"{_NAMED_STACKINGS}"
            )
        preset = STACKING_PRESETS.get(name.upper())
        if preset is not None:
            return preset
        if name in _UNIMPLEMENTED_PRESETS or name.upper() in {
            p.upper() for p in _UNIMPLEMENTED_PRESETS
        }:
            raise ValueError(
                f"stacking preset {name!r} is not implemented in assemble_stack yet; "
                f"available presets: {_NAMED_STACKINGS}"
            )
        raise ValueError(
            f"unknown stacking preset {name!r} for interface {lower!r}->{upper!r}; "
            f"available presets: {_NAMED_STACKINGS}, or an explicit [x, y] "
            "fractional shift"
        )
    try:
        if len(value) != 2:
            raise TypeError
        shift = (float(value[0]), float(value[1]))
    except (TypeError, ValueError, IndexError):
        raise ValueError(
            f"shift_frac for interface {lower!r}->{upper!r} must be "
            f"{_NAMED_STACKINGS} or an [x, y] pair of floats, got {value!r}"
        ) from None
    if not (np.isfinite(shift[0]) and np.isfinite(shift[1])):
        raise ValueError(
            f"shift_frac for interface {lower!r}->{upper!r} must be finite, got {value!r}"
        )
    return shift


def _min_image_dxy(dfrac: np.ndarray, inplane: np.ndarray) -> np.ndarray:
    """In-plane minimum-image distance for fractional deltas.

    ``dfrac``: (..., 2) fractional coordinate differences.
    ``inplane``: 2x2 matrix whose ROWS are the in-plane lattice vectors
    (cartesian delta = frac_delta @ inplane).  Returns distances in A with
    shape (...).
    """
    base = np.round(dfrac)
    best = np.full(dfrac.shape[:-1], np.inf)
    for off in _OFFSETS:
        delta = dfrac - base - off
        cart = delta @ inplane
        best = np.minimum(best, np.einsum("...i,...i->...", cart, cart))
    return np.sqrt(best)


def _auto_gap_value(
    lower: tuple[np.ndarray, np.ndarray, list[Any]],
    upper: tuple[np.ndarray, np.ndarray, list[Any]],
    shift: tuple[float, float],
    inplane: np.ndarray,
    lower_id: Any,
    upper_id: Any,
    *,
    separate_sheets: bool = False,
) -> float:
    """Smallest 0.05 A plane-to-plane gap meeting the vdW criterion.

    ``lower`` is the already-placed lower component and ``upper`` the
    not-yet-placed upper one, each as (cartesian xy (n, 2), cartesian z
    (n,), species list).  Every cross-interface pair (minimum image
    in-plane) must be at least AUTO_GAP_VDW_FACTOR x (sum of van der
    Waals radii) apart.
    """
    lo_xy, lo_z, lo_sp = lower
    up_xy, up_z, up_sp = upper
    lo_max = float(np.max(lo_z))
    up_min = float(np.min(up_z))

    shift_cart = inplane.T @ np.asarray(shift, dtype=float)
    inv = np.linalg.inv(inplane)  # cart = frac @ inplane  =>  frac = cart @ inv
    lo_f = lo_xy @ inv
    up_f = (up_xy + shift_cart) @ inv

    dfrac = lo_f[:, None, :] - up_f[None, :, :]  # (nl, nu, 2)
    dxy = _min_image_dxy(dfrac, inplane).ravel()
    # Vertical separation at gap = 0; the real separation is dz0 + gap.
    dz0 = (
        (lo_max - lo_z)[:, None] + (up_z - up_min)[None, :]
    ).ravel()
    thr = AUTO_GAP_VDW_FACTOR * (
        np.array([_species_vdw(sp) for sp in lo_sp])[:, None]
        + np.array([_species_vdw(sp) for sp in up_sp])[None, :]
    ).ravel()

    if separate_sheets:
        # The vdW criterion alone can spuriously bond facing heavy atoms such
        # as Bi, merging two requested layers during bond-graph validation.
        # Use exactly the same radii and scale as the cutoff engine, with a
        # small margin because the engine includes sites on the boundary.
        lo_r = np.array([_COVALENT_RADII.get(sp.symbol, np.nan) for sp in lo_sp])
        up_r = np.array([_COVALENT_RADII.get(sp.symbol, np.nan) for sp in up_sp])
        cutoff = CUTOFF_SCALE * (lo_r[:, None] + up_r[None, :]).ravel()
        thr = np.fmax(thr, cutoff + 0.01)

    # Per pair, the gap needed so that sqrt(dxy^2 + (dz0+gap)^2) >= thr.
    deficit = np.sqrt(np.maximum(thr * thr - dxy * dxy, 0.0)) - dz0
    need = max(float(np.max(deficit)), 0.0) if deficit.size else 0.0

    n = int(np.ceil(need / AUTO_GAP_STEP_A - 1e-9))
    while True:
        gap = n * AUTO_GAP_STEP_A
        if gap > AUTO_GAP_MAX_A:
            raise ValueError(
                f"auto gap for interface {lower_id!r}->{upper_id!r}: no "
                f"plane-to-plane gap up to {AUTO_GAP_MAX_A} A keeps every "
                "cross-interface atom pair at least "
                f"{AUTO_GAP_VDW_FACTOR} x their van der Waals distance apart; "
                "set gap_A explicitly"
            )
        dist2 = dxy * dxy + (dz0 + gap) ** 2
        if np.all(dist2 >= np.maximum(thr - 1e-9, 0.0) ** 2):
            return gap
        n += 1


def assemble_stack(
    components: Mapping[Any, Structure],
    order: Sequence[Any],
    interfaces: Sequence[Mapping[str, Any]] | None = None,
    vacuum_A: float = 20.0,
    *,
    layer_ids: frozenset[str] = frozenset(),
) -> Structure:
    """Assemble matched 2D components into one vertical stack.

    See the module docstring for the full contract.  Returns a new
    Structure (inputs untouched) whose in-plane lattice is the components'
    common one, c = stack thickness + vacuum_A along z, and whose sites
    carry site_properties["component"]. For two adjacent members of
    layer_ids, automatic gaps also avoid inter-sheet cutoff bonds. An
    omitted interface keeps 3.3 Å as a lower bound. Numeric gaps are exact.
    """
    if not isinstance(components, Mapping):
        raise ValueError("components must be a mapping of id -> Structure")
    if not components:
        raise ValueError("components is empty: nothing to stack")
    ids = list(order)
    if not ids:
        raise ValueError("order is empty: give component ids from bottom to top")

    seen: set[Any] = set()
    for cid in ids:
        if cid not in components:
            raise ValueError(
                f"unknown component id {cid!r} in order; known ids: "
                f"{sorted(str(k) for k in components)}"
            )
        if cid in seen:
            raise ValueError(f"duplicate component id {cid!r} in order")
        seen.add(cid)
    not_ordered = [cid for cid in components if cid not in seen]
    if not_ordered:
        raise ValueError(f"components not listed in order: {not_ordered}")
    for cid in ids:
        struct = components[cid]
        if not isinstance(struct, Structure) or len(struct) == 0:
            raise ValueError(
                f"component {cid!r} must be a non-empty pymatgen Structure"
            )

    # One shared in-plane lattice; c axis along z for every component.
    base = np.array(components[ids[0]].lattice.matrix, dtype=float)
    for cid in ids:
        matrix = np.array(components[cid].lattice.matrix, dtype=float)
        if (
            abs(matrix[0, 2]) > Z_TOL
            or abs(matrix[1, 2]) > Z_TOL
            or abs(matrix[2, 0]) > Z_TOL
            or abs(matrix[2, 1]) > Z_TOL
        ):
            raise ValueError(
                f"component {cid!r}: in-plane lattice vectors must lie in the "
                "xy plane and the c axis must point along z"
            )
        if not np.allclose(
            matrix[:2, :2], base[:2, :2], atol=LATTICE_TOL, rtol=0.0
        ):
            raise ValueError(
                f"in-plane lattice mismatch: component {cid!r} has "
                f"{matrix[:2, :2].tolist()} but component {ids[0]!r} has "
                f"{base[:2, :2].tolist()}; match the lattices first "
                "(app.match, task 16d)"
            )
    inplane = base[:2, :2]
    if abs(float(np.linalg.det(inplane))) < 1e-9:
        raise ValueError("the common in-plane lattice is degenerate")

    try:
        vacuum = float(vacuum_A)
    except (TypeError, ValueError):
        raise ValueError(f"vacuum_A must be a number, got {vacuum_A!r}") from None
    if not np.isfinite(vacuum) or vacuum < 0.0:
        raise ValueError(
            f"vacuum_A must be a non-negative finite number, got {vacuum_A!r}"
        )

    # Interfaces: keyed by the consecutive pair (lower, upper) in order.
    consecutive = list(zip(ids[:-1], ids[1:]))
    specs: dict[tuple[Any, Any], Mapping[str, Any]] = {}
    if interfaces is not None:
        for raw in interfaces:
            if not isinstance(raw, Mapping):
                raise ValueError(f"each interface must be a dict, got {raw!r}")
            between = raw.get("between")
            if not isinstance(between, (list, tuple)) or len(between) != 2:
                raise ValueError(
                    f"interface 'between' must be [lower_id, upper_id], got "
                    f"{between!r}"
                )
            key = (between[0], between[1])
            if key not in consecutive:
                raise ValueError(
                    f"interface between {list(between)} does not match any "
                    f"consecutive component pair in order {ids}"
                )
            specs[key] = raw

    resolved: dict[tuple[Any, Any], tuple[float | str, tuple[float, float]]] = {}
    for key in consecutive:
        raw = specs.get(key)
        gap = _parse_gap(raw.get("gap_A") if raw is not None else None, *key)
        shift = _parse_shift(raw.get("shift_frac") if raw is not None else None, *key)
        twist = raw.get("twist_deg", 0) if raw is not None else 0
        if twist is None:
            twist = 0
        try:
            twist_value = float(twist)
        except (TypeError, ValueError):
            raise ValueError(
                f"twist_deg for interface {key[0]!r}->{key[1]!r} must be a "
                f"number, got {twist!r}"
            ) from None
        if abs(twist_value) > 1e-9:
            raise ValueError(
                f"twist_deg = {twist_value} on interface {key[0]!r}->{key[1]!r} "
                "is not supported by assemble_stack yet (the commensurate-angle "
                "search is task 16d); set twist_deg to 0 or omit it"
            )
        resolved[key] = (gap, shift)

    # Place bottom to top.  Fractional shifts act on the UPPER component;
    # gaps are plane to plane (min z of upper minus max z of lower).
    species: list[Any] = []
    prop_rows: list[dict[str, Any]] = []
    placed_xy: list[np.ndarray] = []
    placed_z: list[np.ndarray] = []

    previous_top: float | None = None
    lower_pack: tuple[np.ndarray, np.ndarray, list[Any]] | None = None
    for index, cid in enumerate(ids):
        struct = components[cid]
        cart = np.array(struct.cart_coords, dtype=float)
        if index == 0:
            cart[:, 2] += vacuum / 2.0 - float(np.min(cart[:, 2]))
        else:
            key = (ids[index - 1], cid)
            gap, shift = resolved[key]
            separate_sheets = all(cid in layer_ids for cid in key)
            default_gap = separate_sheets and specs.get(key, {}).get("gap_A") is None
            if gap == "auto" or default_gap:
                assert lower_pack is not None  # index > 0 implies placed lower
                gap = _auto_gap_value(
                    lower_pack,
                    (cart[:, :2].copy(), cart[:, 2].copy(), list(struct.species)),
                    shift,
                    inplane,
                    *key,
                    separate_sheets=separate_sheets,
                )
                if default_gap:
                    gap = max(gap, DEFAULT_GAP_A)
            shift_cart = inplane.T @ np.asarray(shift, dtype=float)
            cart[:, :2] += shift_cart
            cart[:, 2] += (previous_top + gap) - float(np.min(cart[:, 2]))
        previous_top = float(np.max(cart[:, 2]))
        lower_pack = (cart[:, :2].copy(), cart[:, 2].copy(), list(struct.species))

        placed_xy.append(cart[:, :2])
        placed_z.append(cart[:, 2])
        species.extend(struct.species)
        for site in struct:
            row = dict(site.properties or {})
            row["component"] = cid
            prop_rows.append(row)

    all_xy = np.vstack(placed_xy)
    all_z = np.concatenate(placed_z)
    thickness = float(np.max(all_z) - np.min(all_z))
    c = thickness + vacuum

    matrix = base.copy()
    matrix[2] = [0.0, 0.0, c]
    lattice = Lattice(matrix)
    cart = np.column_stack([all_xy, all_z])
    frac = np.array(lattice.get_fractional_coords(cart), dtype=float)
    # Wrap in-plane so direct (non-minimum-image) distances in the final
    # cell are the true periodic distances; z already lies in [0, c).
    frac[:, :2] = np.mod(frac[:, :2], 1.0)

    keys: list[str] = []
    for row in prop_rows:
        for prop_key in row:
            if prop_key not in keys:
                keys.append(prop_key)
    site_properties = {
        prop_key: [row.get(prop_key) for row in prop_rows] for prop_key in keys
    }

    return Structure(lattice, species, frac, site_properties=site_properties)
