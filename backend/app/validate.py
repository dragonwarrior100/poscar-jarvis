"""Structure validation, physicality checks and POSCAR output.

Two layers (task 12, tasks/task12_design.md + SPEC_STRUCTURES_V2 §6):

* :func:`run_checks` — the v2 physicality checker. It *never raises* for
  anything it measures on the structure: every finding — blocking or
  advisory — comes back as a :class:`Check` in a deterministic order, so
  the UI can show the full report and the narration can read it. New
  codes E002..E004 are only computed when the builder supplies the
  matching context (``periodic`` flags, ``intended_layers``,
  ``expected_counts``); without context they are skipped, never guessed.
* :func:`validate_structure` — the legacy v1 gate, kept byte-compatible:
  a thin wrapper that raises ``ValueError`` with today's message text for
  the first error check and returns the warning strings exactly as
  before. Every existing caller and test keeps working unchanged.

Check codes (SPEC §6 table, plus the legacy advisory series W9xx/I900
that carries today's warning texts through the new machinery):

* E001 — atoms overlap: closest contact below the 0.7 Å hard floor or
  below 0.6x the sum of covalent radii. Advisory shades of the same
  measurement: W901 (below 0.8x, suspected too-short bond) and W902
  (above 1.5x, unusually sparse contact — advisory only, a lone atom in
  a big box fires it legitimately).
* E002 — insufficient separation along a non-periodic direction. Two
  forms: the explicit legacy form (requested slab vacuum not reached,
  measured along ``c*`` or the ``normal`` override, same message as
  v1) and the generic form (smallest atom-to-periodic-image distance
  across non-periodic lattice shifts below 10 Å — 15 Å when the
  W103 polar/asymmetric detector applies, 12 Å for molecule guest
  boxes). Skipped when no ``periodic`` flags are supplied.
* E003 — the measured bonded-2D layer count differs from the requested
  ``intended_layers`` (or the bond graph is not 2D at all). Layers are
  found by *bonding* (:func:`app.geom.layers.layer_stats`), never by
  clustering atom heights.
* E004 — full per-element atom counts differ from the builder-computed
  ``expected_counts`` (never the reduced formula).
* E005 — empty structure, non-positive volume, a lattice vector below
  1 Å, or the site count above ``max_atoms``; W900 is the soft
  above-``warn_above`` advisory.
* E006 / W101 — strain: every strain-report component above 2% emits
  W101 (advisory); any component above ``max_strain_pct`` without
  ``strain_authorized`` emits the blocking E006.
* W102 — skewed cell: a lattice angle (alpha/beta/gamma) outside
  30..150 degrees.
* W103 — polar or asymmetric surface (task 12b): the top and bottom
  outer planes (atoms within 0.5 Å of the min/max projection along the
  normal) differ in species, or the |charge|-weighted band centre sits
  more than 10% of the slab band away from the band's geometric mean
  along the normal. Suggests DIPOL/LDIPOL/IDIPOL = 3 via
  :func:`_w103_dipol_c`, plus the skewed-cell caveat when alpha/beta
  depart from 90° by more than 1°. Evaluated *before* the generic E002
  because it raises that limit to 15 Å.
* W104 — interlayer distance (measured by :func:`app.geom.layers.
  layer_stats` gaps) below 0.75x or above 1.4x the van der Waals radii
  sum of the nearest cross-layer contact. Fallback for a single bonded
  2D component (two sheets that bonded together at a too-small gap
  measure as one layer): a sheet at least 6 Å thick is split at the
  internal gap (below half the cell height) whose two groups are each
  at most 5 Å thick — monolayer-like, i.e. a genuine merged
  van-der-Waals stack; a dense covalent slab leaves a thicker group at
  every gap and never fires. Genuine monolayers (~3 Å) stay below the
  entry gate and are never split.
* W105 — molecule bond length changed by more than 2% against
  ``molecule_reference``.
* W106 — geometry was estimated (``geometry_estimated``), unrelaxed.
* W107 — magnetic hint: molecular O2 (triplet) or commonly magnetic
  3d transition metals (V, Cr, Mn, Fe, Co, Ni).
* I201 — DFT hints (info): a single k-point along every non-periodic
  direction, the W103 dipole advice, and ISPIN = 2 / MAGMOM when W107
  applies. Emitted only when at least one hint exists, after I900.
* I900 — the info-only oxidation-state charge-neutrality guess
  (pymatgen ``oxi_state_guesses``), always the last check.

Output helpers (unchanged):

* :func:`write_poscar` — ``pymatgen.io.vasp.Poscar`` with species sorted and
  grouped (a VASP requirement pymatgen does *not* enforce itself), oxidation
  states stripped so VASP never sees a ``Na+`` symbol, direct or cartesian
  coordinates, and optional selective dynamics carried through the grouping;
* :func:`round_trip` / :func:`assert_round_trip` — parse a written POSCAR
  back and verify the composition survived;
* :func:`selective_dynamics_array` — the ``(n, 3)`` True/False (free/fixed)
  matrix for the intent's ``selective_dynamics`` mode.

Purity contract: nothing here mutates the structure it is handed.

Failure modes
-------------
* ``TypeError`` for anything that is not a pymatgen ``Structure`` (both
  ``run_checks`` and ``validate_structure``).
* ``ValueError`` from ``validate_structure`` for every blocking finding,
  each message naming the offending quantity (distance, ratio, count,
  volume, lattice vector, vacuum gap) so the API layer can surface it
  verbatim — the exact legacy texts, preserved as ``Check.message``.
* ``run_checks`` never raises for anything it *measures*: a corrupted
  structure produces error Checks, not exceptions. It does raise
  ``ValueError`` for malformed keyword arguments (``periodic`` without
  three flags, ``intended_layers`` below 1, non-integer
  ``expected_counts``, a ``strain_report`` entry without a numeric
  ``max_abs_pct``, a ``molecule_reference`` key that is not
  ``"A-B"`` element symbols or a non-positive length) — those are
  caller bugs and must fail fast, not be silently skipped.
* Geometry-dependent checks (E001, both E002 forms, E003, W102, W103,
  W104, W105, W107) are skipped when the cell is degenerate or the
  structure exceeds ``max_atoms``: distance math on a broken lattice or
  an over-limit O(n²) matrix is garbage or a memory bomb, exactly the
  cases the legacy path raised before reaching. E004 (composition)
  and I900 need no geometry. A ``layer_stats`` failure skips E003/W104
  with a log note (measurement, never fatal).
* A structure with zero sites yields a single E005 error check — an
  empty cell cannot produce a POSCAR.
* The covalent-radii ratio is skipped (not faked) for atoms whose nearest
  neighbor involves an element without a tabulated covalent radius; the
  0.7 Å hard floor still applies to them.
* Oxidation-state guessing never raises: compositions with no charge-neutral
  solution (or elements pymatgen cannot guess) get an explicit "no guess"
  info string instead of a crash.
* The slab vacuum comparison carries a 1e-6 Å tolerance so a slab built with
  *exactly* the requested vacuum does not fail on float noise. The vacuum is
  the largest periodic gap along ``c*`` (wrap-around included), measured by
  the geom package — for a slab centred in its cell this equals the classic
  ``c - extent``, but it is also correct for non-orthogonal slab cells and
  can never report more than the cell height along the normal.
* The sparse-contact (``ratio > 1.5``) warning fires for legitimately sparse
  cells too (a lone atom in a big box, a stretched layer); it is advisory
  only, never blocking.
* The W104 single-layer fallback tries every internal gap of the
  sheet's projected band (below half the cell height) and splits only
  at a gap whose two groups are each at most 5 Å thick — monolayer-like
  groups, the signature of a merged van-der-Waals stack. This picks
  the genuine inter-layer gap even when an intra-layer gap is nearly
  as large (a MoS2 bilayer at a 1.5 Å gap: the inter-layer split
  leaves two ~3.1 Å monolayers, the intra-layer splits leave a >5 Å
  group), and a dense covalent slab (an oxide or perovskite surface
  cut) leaves a thick group at every gap, so it never fires there.
  Known limit, advisory only: a dense slab thin enough (~≤10 Å) that a
  mid-slab split leaves two ≤5 Å halves is geometrically
  indistinguishable from a merged bilayer by this gate and may still
  fire; the named pair is then an ordinary covalent contact scored
  against van der Waals radii.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Mapping as _AbcMapping
from copy import copy
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from pymatgen.core import Composition, Element, Structure
from pymatgen.io.vasp import Poscar

from app.geom.bonding import bonded_components
from app.geom.layers import LayerStats, layer_stats
from app.geom.vacuum import (
    c_star_normal,
    image_distances,
    measure_vacuum,
    period_along_normal,
)

try:  # optional at import time so /healthz stays alive without it
    from pymatgen.core.molecule_structure_comparator import CovalentRadius

    #: Element symbol -> covalent radius in Å. pymatgen 2026.x exposes this
    #: via ``molecule_structure_comparator`` (the old
    #: ``pymatgen.core.periodic_table.CovalentRadius`` import is gone).
    _COVALENT_RADII: dict[str, float] = dict(CovalentRadius.radius)
except ImportError:  # pragma: no cover - depends on the pymatgen build
    _COVALENT_RADII = {}

log = logging.getLogger(__name__)

#: Hard floor for the minimum interatomic distance (Å) — AGENTS.md §7.
MIN_DIST_ANG = 0.7

#: Nearest-neighbor ratio thresholds against the sum of covalent radii:
#: ``ratio = d_nn / (r_cov_i + r_cov_j)``. Below ``_RATIO_ERROR`` the atoms
#: overlap (hard error); below ``_RATIO_WARN_LOW`` or above
#: ``_RATIO_WARN_HIGH`` the contact is suspicious (warning).
_RATIO_ERROR = 0.6
_RATIO_WARN_LOW = 0.8
_RATIO_WARN_HIGH = 1.5

#: Hard floor for any lattice vector length (Å) — AGENTS.md §7.
MIN_LATTICE_VECTOR_ANG = 1.0

#: Float tolerance (Å) for the slab-vacuum comparison.
_VACUUM_TOL_ANG = 1e-6

#: E002 generic form — smallest atom-to-periodic-image distance across a
#: NON-periodic direction must reach this (Å). 15 Å when the W103
#: polar/asymmetric detector applies, 12 Å for molecule guest boxes
#: (tasks/task12_design.md, "Codes").
_E002_MIN_IMAGE_ANG = 10.0
_E002_MIN_IMAGE_POLAR_ANG = 15.0
_E002_MIN_IMAGE_MOLECULE_ANG = 12.0

#: W101 — per-component strain advisory threshold (percent). Every
#: strain-report component above this emits a W101 warning.
_W101_PER_COMPONENT_PCT = 2.0

#: Cap on the reduced atom count for which oxidation-state guessing is
#: attempted. The guesser is combinatorial in the reduced coefficients;
#: large coprime supercells can take tens of seconds. Info-only, so
#: compositions above this cap report "no guess" instead.
_OXI_GUESS_MAX_REDUCED_ATOMS = 50.0

#: W102 — a lattice angle (alpha/beta/gamma) outside this range makes a
#: skewed cell.
_W102_MIN_ANGLE_DEG = 30.0
_W102_MAX_ANGLE_DEG = 150.0

#: W103 — atoms within this distance (Å) of the min/max projection along
#: the normal form the "outer planes" whose species are compared.
_W103_PLANE_TOL_ANG = 0.5

#: W103 — the |charge|-weighted band centre must sit within this
#: fraction of the slab band (measured along the normal) of the band's
#: geometric mean, or the surface is called polar/asymmetric.
_W103_CENTER_OFFSET_FRAC = 0.1

#: W103 — the skewed-cell caveat is appended when alpha or beta departs
#: from 90 degrees by more than this (the LDIPOL/IDIPOL = 3 correction
#: assumes the surface normal is the third lattice vector).
_W103_SKEW_TOL_DEG = 1.0

#: W104 — interlayer distance bounds against the van der Waals radii
#: sum of the nearest cross-layer contact: below 0.75x the layers
#: overlap, above 1.4x they look detached.
_W104_LOW_FRAC = 0.75
_W104_HIGH_FRAC = 1.4

#: W104 fallback — a single bonded 2D component at least this thick (Å)
#: is a *candidate* merged multi-layer sheet (e.g. a bilayer whose
#: layers bonded at a too-small gap). A genuine monolayer (~3 Å) stays
#: below the gate and is never split. Passing the gate alone is not
#: enough: the sheet is only treated as merged when some internal gap
#: splits it into two monolayer-like groups (both at most
#: :data:`_W104_MONOLAYER_GROUP_MAX_THICKNESS_A` thick) — see below.
_W104_MERGED_MIN_THICKNESS_A = 6.0

#: W104 fallback — after splitting the candidate sheet at an internal
#: gap, BOTH groups must be at most this thick (Å) for the split to
#: count as a genuine merged van-der-Waals stack of monolayer-like
#: sheets (each vdW monolayer is ~3 Å). A dense covalent slab (a
#: perovskite or oxide surface cut) leaves at least one group thicker
#: than this at every internal gap, so it is never split and never
#: produces a spurious W104. Among qualifying gaps the split that
#: makes both groups as thick as possible (the most monolayer-like,
#: most balanced split) is chosen, so the scored contact is the true
#: inter-layer one even when intra-layer gaps are nearly as large
#: (MoS2: the intra-layer S-Mo projected gap 1.57 Å vs a 1.5 Å merged
#: inter-layer gap).
_W104_MONOLAYER_GROUP_MAX_THICKNESS_A = 5.0

#: W105 — molecule bond-length tolerance, as a fraction of the
#: reference length.
_W105_TOL_FRAC = 0.02

#: W107 — the commonly magnetic 3d metals. This is deliberately NOT
#: the full d-block: only V, Cr, Mn, Fe, Co, Ni (the elements routinely
#: treated as magnetic in DFT, e.g. V in VSe2) are listed, so that other
#: transition metals such as Ti, Mo or W in e.g. TiO2 or MoS2 are
#: intentionally excluded and do not produce spurious magnetic hints.
#: Molecular O2 (a triplet in its ground state) is handled separately
#: by the bonded-component scan below.
_COMMONLY_MAGNETIC_3D_METALS: frozenset[str] = frozenset(
    ("V", "Cr", "Mn", "Fe", "Co", "Ni")
)

#: The three severities a :class:`Check` may carry (SPEC §6).
_SEVERITIES: tuple[str, ...] = ("error", "warning", "info")

#: Valid coordinate systems for the POSCAR body.
_COORDS: tuple[str, ...] = ("direct", "cartesian")

#: Valid selective-dynamics modes (mirrors the ``Output`` literal in
#: :mod:`app.intent`).
_SD_MODES: tuple[str, ...] = ("none", "fix_bottom_fraction")


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------


def _require_structure(obj: Any) -> Structure:
    """Raise ``TypeError`` unless ``obj`` is a pymatgen ``Structure``."""
    if not isinstance(obj, Structure):
        raise TypeError(
            f"expected a pymatgen Structure, got {type(obj).__name__}"
        )
    return obj


@dataclass(frozen=True)
class _Neighbors:
    closest: tuple[float, int, int] | None
    contacts: tuple[tuple[int, float], ...]


@dataclass
class CheckCache:
    """One campaign's most recent geometry and composition measurements.

    Only immutable inputs and results cross checks. Never retain a Structure,
    its quadratic distance matrix, atom-specific radii or a validation verdict.
    """

    _neighbors: tuple[tuple[bytes, tuple[bool, ...], bytes], _Neighbors] | None = None
    _charges: (
        tuple[tuple[tuple[str, float], ...], tuple[tuple[str, float], ...]] | None
    ) = None


def _nearest_neighbors(
    structure: Structure,
    cache: CheckCache | None,
    distances: np.ndarray | None,
) -> _Neighbors:
    """One minimum-image calculation for both E001 checks and W901/W902."""
    n = structure.num_sites
    if n < 2:
        return _Neighbors(None, ())
    key = None
    if cache is not None:
        # Include site order and exact float64 bits. Substituting species
        # leaves the distances unchanged but requires fresh radius checks.
        key = (
            structure.lattice.matrix.tobytes(),
            tuple(structure.lattice.pbc),
            np.asarray(structure.frac_coords, dtype=np.float64).tobytes(),
        )
        previous = cache._neighbors
        if previous is not None and previous[0] == key:
            return previous[1]
    dist = structure.distance_matrix if distances is None else distances
    np.fill_diagonal(dist, np.inf)
    nn_j = np.argmin(dist, axis=1)
    nn_d = dist[np.arange(n), nn_j]
    # First tied row, then first tied column, as for a flat argmin.
    i = int(np.argmin(nn_d))
    d = float(nn_d[i])
    pair = (d, i, int(nn_j[i])) if math.isfinite(d) else None
    result = _Neighbors(pair, tuple(zip(nn_j.tolist(), nn_d.tolist(), strict=True)))
    if cache is not None and key is not None:
        cache._neighbors = key, result
    return result


def _nearest_neighbor_ratio_report(
    structure: Structure,
    neighbors: _Neighbors,
) -> tuple[
    Optional[tuple[float, int, int, float]],
    Optional[tuple[float, int, int, float]],
    int,
]:
    """Per-atom nearest-neighbor covalent-radii report.

    For every atom the closest neighbor (minimum image) is found and the
    contact scored as ``ratio = d / (r_cov_i + r_cov_j)``. Returns
    ``(worst_short, worst_long, skipped)``:

    * ``worst_short`` — the contact with the *smallest* ratio, or ``None``
      when every atom was skipped / has no neighbor;
    * ``worst_long`` — the contact with the *largest* ratio, likewise;
    * ``skipped`` — how many atoms were not scored because a tabulated
      covalent radius is missing for the pair.

    Each contact is ``(ratio, site_i, site_j, distance)``. The distance
    matrix is minimum-image aware (``Structure.distance_matrix``), matching
    the hard-floor check above.
    """
    if not neighbors.contacts:
        return None, None, 0
    radii = [_COVALENT_RADII.get(site.specie.symbol) for site in structure]
    worst_short: Optional[tuple[float, int, int, float]] = None
    worst_long: Optional[tuple[float, int, int, float]] = None
    skipped = 0
    for i, (j, d) in enumerate(neighbors.contacts):
        if not math.isfinite(d):  # pragma: no cover - n >= 2 guarantees a pair
            continue
        r_i, r_j = radii[i], radii[j]
        if r_i is None or r_j is None:
            skipped += 1
            continue
        radius_sum = r_i + r_j
        ratio = d / radius_sum
        contact: tuple[float, int, int, float] = (ratio, i, j, d)
        if worst_short is None or ratio < worst_short[0]:
            worst_short = contact
        if worst_long is None or ratio > worst_long[0]:
            worst_long = contact
    return worst_short, worst_long, skipped


def _ratio_contact_description(
    structure: Structure, contact: tuple[float, int, int, float]
) -> str:
    """Human-readable ``"Si-Si (sites 3 and 7) at 2.100 Å"`` for a contact."""
    ratio, i, j, d = contact
    sym_i = structure[i].specie.symbol
    sym_j = structure[j].specie.symbol
    radius_sum = _COVALENT_RADII[sym_i] + _COVALENT_RADII[sym_j]
    return (
        f"{sym_i}-{sym_j} (sites {i} and {j}) at {d:.3f} Å is "
        f"{ratio:.2f}x the sum of covalent radii ({radius_sum:.3f} Å)"
    )


def _oxi_state_guess_info(structure: Structure) -> str:
    """Info-only string with pymatgen's charge-neutrality guess.

    Never raises: an empty guess list (e.g. NaCl2 has no charge-neutral
    assignment) or an internal pymatgen error both produce an explicit
    "no guess" note.
    """
    return _format_oxidation(_oxi_state_charges(structure))


def _format_oxidation(guess: dict[str, float] | None) -> str:
    if not guess:
        return "oxidation states: no charge-neutral guess found (info only)"
    pretty = " ".join(f"{el}({val:+g})" for el, val in sorted(guess.items()))
    return f"oxidation-state guess (info only): {pretty}"


def _format_counts(counts: Mapping[str, int]) -> str:
    """``"Mo1 S2"`` style element-count list, sorted by symbol (E004)."""
    if not counts:
        return "(no atoms)"
    return " ".join(f"{el}{counts[el]}" for el in sorted(counts))


def _vdw_radius(symbol: str) -> Optional[float]:
    """Van der Waals radius (Å) of ``symbol``, or ``None`` if untabulated.

    Mirrors the covalent-radii policy: a missing radius skips the W104
    comparison for that contact (no faked warning), it never crashes.
    """
    try:
        value = Element(symbol).van_der_waals_radius
    except Exception:  # noqa: BLE001 - untabulated element, info only
        return None
    if value is None or value <= 0.0:
        return None
    return float(value)


def _is_element_symbol(token: Any) -> bool:
    """``True`` when ``token`` is a valid bare element symbol."""
    if not isinstance(token, str):
        return False
    try:
        Element(token)
    except Exception:  # noqa: BLE001 - pymatgen raises for unknown symbols
        return False
    return True


def _oxi_state_charges(structure: Structure) -> Optional[dict[str, float]]:
    """First pymatgen oxidation-state guess as ``{symbol: charge}``.

    ``None`` when there is no charge-neutral guess (or guessing raised
    internally) — callers must then fall back to geometry only, never
    fake charges.
    """
    return _charges_for_amounts(structure.composition.get_el_amt_dict(), None)


def _charges_for_amounts(
    amounts: dict[str, float], cache: CheckCache | None
) -> dict[str, float] | None:
    # Keep pymatgen's element ordering to preserve ties between guesses.
    key = tuple(amounts.items())
    if cache is not None:
        previous = cache._charges
        if previous is not None and previous[0] == key:
            return dict(previous[1]) or None
    comp = Composition(amounts).reduced_composition
    # Oxidation-state guessing is combinatorial in the reduced coefficients:
    # large coprime supercells (e.g. a 309-atom heterostructure) can take
    # tens of seconds. It is info-only, so skip it for compositions whose
    # reduced atom count exceeds the cap and report "no guess" instead.
    try:
        result = (
            _guess_charges(comp)
            if comp.num_atoms <= _OXI_GUESS_MAX_REDUCED_ATOMS
            else None
        )
    except Exception as exc:  # noqa: BLE001 - transient failures are never cached
        log.debug("oxi_state_guesses failed for %s: %s", comp, exc)
        return None
    if cache is not None:
        cache._charges = key, tuple(result.items()) if result else ()
    return result


def _guess_charges(comp: Composition) -> dict[str, float] | None:
    # pymatgen treats a single element as neutral. For a mixture its
    # default candidates are ICSD states, falling back to common ones.
    # If every possible site charge has the same strict sign, no sum
    # can be zero. This avoids enumerating e.g. all valences of every
    # site in a metal alloy. Leave mixed signs and zeros to pymatgen.
    if len(comp) > 1:
        states = [el.icsd_oxidation_states or el.common_oxidation_states for el in comp]
        if all(states) and (
            all(min(v) > 0 for v in states) or all(max(v) < 0 for v in states)
        ):
            return None
    guesses = comp.oxi_state_guesses()
    if not guesses:
        return None
    return {str(el): float(val) for el, val in guesses[0].items()}


def _w103_band(
    structure: Structure, normal: Sequence[float]
) -> Optional[tuple[np.ndarray, float, float]]:
    """Wrap-aware occupied band along ``normal``.

    Returns ``(band, height, start)`` where ``band`` holds each site's
    projection onto the unit normal, shifted so the occupied band
    starts at 0 (the largest periodic gap was rotated to the end — a
    slab straddling the cell boundary is therefore measured correctly),
    ``height`` is the cell period along the normal and ``start`` the
    absolute (folded) position the band starts at. ``None`` when the
    normal has no rational period (no meaningful band exists).
    """
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    try:
        height = period_along_normal(structure.lattice, n)
    except ValueError:
        return None
    proj = structure.cart_coords @ n
    folded = np.mod(proj, height)
    if folded.size == 1:
        start = float(folded[0])
    else:
        fs = np.sort(folded)
        interior = np.diff(fs)
        wrap_gap = fs[0] + height - fs[-1]
        k = int(np.argmax(np.append(interior, wrap_gap)))
        start = float(fs[k + 1]) if k < fs.size - 1 else float(fs[0])
    band = np.mod(folded - start, height)
    return band, height, start


def _w103_dipol_c(
    structure: Structure,
    normal: Sequence[float],
    charges: dict[str, float] | None,
) -> float | None:
    """Asymmetric / polar-surface detector (tasks/task12_design.md, "W103").

    Fires when either test trips:

    * the top and bottom outer planes differ in *species* — the species
      of atoms within :data:`_W103_PLANE_TOL_ANG` of the min and max
      projection along ``normal`` (Janus MoSSe fires, plain MoS2 does
      not; a one-sided H-passivated slab fires; a stack whose two outer
      faces differ fires);
    * the |charge|-weighted centre of the occupied band sits more than
      :data:`_W103_CENTER_OFFSET_FRAC` of the band extent away from the
      band's geometric centre (:func:`numpy.ndarray.mean`) along
      ``normal`` — a polar slab whose two faces happen to show the same
      species. Charges are weighted by *magnitude* (never signed): a
      signed sum cancels for every centrosymmetric ionic layer (Mo+4
      between two S-2 planes in plain MoS2 sums to zero) and would
      false-fire on symmetric cells.

    The band is measured wrap-aware (:func:`_w103_band`), so a slab
    straddling the cell boundary along the normal is still judged
    correctly. Structures with no oxidation-state guess (or an
    all-zero guess, e.g. molecular O2) fall back to the species test
    only — charges are never faked.

    Args:
        structure: the structure being checked (never mutated).
        normal: unit Cartesian normal of the outer planes (the same
            direction the caller measures vacuum along).

        charges: oxidation states already measured for I900.

    Returns:
        The fractional DIPOL centre if W103 applies, otherwise None.
    """
    packed = _w103_band(structure, normal)
    if packed is None:
        return None
    band, height, start = packed
    extent = float(band.max())
    symbols = [site.specie.symbol for site in structure]
    bottom = {
        sym for sym, b in zip(symbols, band, strict=True) if b <= _W103_PLANE_TOL_ANG
    }
    top = {
        sym
        for sym, b in zip(symbols, band, strict=True)
        if b >= extent - _W103_PLANE_TOL_ANG
    }
    geometric_centre = float(band.mean())
    centre = geometric_centre
    if charges:
        q = np.asarray([abs(charges.get(sym, 0.0)) for sym in symbols], dtype=float)
        weight = float(q.sum())
        if weight > 0.0:
            centre = float(np.dot(q, band) / weight)
    if bottom == top and not (
        extent > 0.0
        and abs(centre - geometric_centre) > _W103_CENTER_OFFSET_FRAC * extent
    ):
        return None
    return float(np.mod(start + centre, height) / height)


# --------------------------------------------------------------------------------------
# The v2 check record
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Check:
    """One physicality finding (SPEC_STRUCTURES_V2 §6).

    Attributes:
        code: stable identifier from the SPEC §6 table (E001..E006,
            W101..W107, I201) or the legacy advisory series (W900/W901/
            W902, I900) that carries the v1 warning texts.
        severity: ``"error"`` (blocks the build), ``"warning"`` or
            ``"info"`` (travel with the result).
        message: human-readable text; for legacy checks this is the exact
            v1 wording so ``validate_structure`` can re-raise it verbatim.
        measured: the measured quantity (Å, a ratio, a count, a volume),
            or ``None`` when the check is qualitative.
        threshold: the limit ``measured`` was compared against, or
            ``None``.
        atoms: site indices the check is about, or ``None``. Stored as a
            list of ints; :meth:`as_dict` passes it through as a plain
            list (or ``None``).

    One name per field, no aliases: consumers use attribute access, never
    dict-style indexing.
    """

    code: str
    severity: str
    message: str
    measured: Optional[float] = None
    threshold: Optional[float] = None
    atoms: Optional[list[int]] = None

    def __post_init__(self) -> None:
        """Reject malformed records at construction time (caller bugs)."""
        if not isinstance(self.code, str) or not self.code:
            raise ValueError("Check.code must be a non-empty string")
        if self.severity not in _SEVERITIES:
            raise ValueError(
                f"Check.severity must be one of {_SEVERITIES}, "
                f"got {self.severity!r}"
            )
        if not isinstance(self.message, str):
            raise ValueError("Check.message must be a string")

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready plain dict (``atoms`` becomes a list or ``None``)."""
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "measured": self.measured,
            "threshold": self.threshold,
            "atoms": list(self.atoms) if self.atoms is not None else None,
        }


def _w104_merged_layer_check(
    structure: Structure, stats: LayerStats
) -> Optional[Check]:
    """W104 fallback for a single bonded 2D sheet that looks merged.

    Two van der Waals sheets pushed so close together that they bond
    (a MoS2 bilayer at a 1.5 Å gap) measure as ONE 2D component, so the
    consecutive-layer W104 comparison has no layer pair to score. A
    candidate is a single sheet at least
    :data:`_W104_MERGED_MIN_THICKNESS_A` thick (a genuine monolayer
    ~3 Å never reaches the gate). The candidate is then split at every
    internal gap of its projected band along the layer normal (each
    gap must stay below half the cell height, so the vacuum is never
    picked), but it only counts as a *genuine merged van-der-Waals
    stack* when some gap yields two groups that are each at most
    :data:`_W104_MONOLAYER_GROUP_MAX_THICKNESS_A` thick — monolayer-like
    sheets, not the thick halves a dense covalent slab (a perovskite or
    oxide surface cut) would leave at every gap. Among qualifying gaps
    the most balanced split (both groups as thick as possible) is
    chosen, so the scored contact is the true inter-layer one even when
    an intra-layer gap is nearly as large as the merged gap. The
    minimum-image distance between the two groups is then scored with
    the same W104 van der Waals thresholds
    (:data:`_W104_LOW_FRAC` / :data:`_W104_HIGH_FRAC`), using the
    radii of the nearest cross-group pair.

    Args:
        structure: the structure being checked (never mutated).
        stats: its measured :class:`LayerStats` (callers pass the
            ``n_layers == 1`` case; anything else is a caller bug).

    Returns:
        The fired :class:`Check`, or ``None`` when the sheet is a
        genuine monolayer (below the thickness gate), has no internal
        gap whose split leaves two monolayer-like groups (a dense
        covalent slab — no spurious W104), or the nearest cross-group
        pair has no tabulated van der Waals radius — a missing radius
        skips the comparison, never fakes a warning.
    """
    layer = stats.layers[0]
    if (
        stats.normal is None
        or stats.cell_height_A is None
        or len(layer.site_ids) < 2
        or layer.thickness_A < _W104_MERGED_MIN_THICKNESS_A
    ):
        return None
    normal = np.asarray(stats.normal, dtype=float)
    normal = normal / np.linalg.norm(normal)
    height = float(stats.cell_height_A)
    ids = list(layer.site_ids)
    folded = np.mod(structure.cart_coords[ids] @ normal, height)
    # Unwrap the sheet's band so the largest periodic gap (the vacuum)
    # becomes the wrap gap: q then runs over [start, start + height)
    # with the vacuum outside it — the same convention layer_stats
    # measures thickness with, so a sheet straddling the cell boundary
    # along the normal is still split correctly.
    fs = np.sort(folded)
    interior = np.diff(fs)
    wrap_gap = fs[0] + height - fs[-1]
    gaps = np.append(interior, wrap_gap)
    vacuum = int(np.argmax(gaps))
    start = float(fs[vacuum + 1]) if vacuum < fs.size - 1 else float(fs[0])
    q = folded + np.where(folded < start, height, 0.0)
    # Try every internal gap, capped below half the cell height so a
    # small vacuum can never be mistaken for an internal gap. A gap
    # qualifies only when BOTH split groups are monolayer-like (at most
    # _W104_MONOLAYER_GROUP_MAX_THICKNESS_A thick): that is what
    # separates a merged van-der-Waals stack (a bilayer of ~3 Å sheets)
    # from a dense covalent slab, whose halves are thicker than any
    # single vdW monolayer at every gap. Among qualifying gaps the most
    # balanced split wins (largest thinner-group thickness, then the
    # larger gap, then the earliest index — all deterministic), so the
    # scored contact is the genuine inter-layer one even when an
    # intra-layer gap is nearly as large as the merged gap.
    order = np.argsort(q, kind="stable")
    qs = q[order]
    internal = np.diff(qs)
    band_lo = float(qs[0])
    band_hi = float(qs[-1])
    best: Optional[tuple[tuple[float, float, float], int]] = None
    for m in range(internal.size):
        gap = float(internal[m])
        if gap >= 0.5 * height:
            continue
        t_below = float(qs[m] - band_lo)
        t_above = float(band_hi - qs[m + 1])
        if (
            t_below > _W104_MONOLAYER_GROUP_MAX_THICKNESS_A
            or t_above > _W104_MONOLAYER_GROUP_MAX_THICKNESS_A
        ):
            continue
        key = (min(t_below, t_above), gap, -float(m))
        if best is None or key > best[0]:
            best = (key, m)
    if best is None:
        return None
    m = best[1]
    cut = float(qs[m])
    below = [ids[k] for k in range(len(ids)) if q[k] <= cut]
    above = [ids[k] for k in range(len(ids)) if q[k] > cut]
    frac = structure.frac_coords
    dist = structure.lattice.get_all_distances(frac[below], frac[above])
    flat = int(np.argmin(dist))
    a, b = divmod(flat, dist.shape[1])
    d = float(dist[a, b])
    site_i = below[a]
    site_j = above[b]
    sym_i = structure[site_i].specie.symbol
    sym_j = structure[site_j].specie.symbol
    r_i = _vdw_radius(sym_i)
    r_j = _vdw_radius(sym_j)
    if r_i is None or r_j is None:
        log.debug(
            "W104 fallback skipped: no tabulated van der Waals radius "
            "for the nearest cross-group pair %s-%s",
            sym_i,
            sym_j,
        )
        return None
    vdw_sum = r_i + r_j
    note = (
        " (measured across the internal gap that splits a single bonded "
        "sheet into two monolayer-like groups)"
    )
    if d < _W104_LOW_FRAC * vdw_sum:
        return Check(
            code="W104",
            severity="warning",
            message=(
                f"interlayer distance {d:.3f} Å "
                f"({sym_i}-{sym_j}, sites {site_i} and {site_j}) is "
                f"below {_W104_LOW_FRAC:g}x the van der Waals radii "
                f"sum ({vdw_sum:.2f} Å): the layers overlap" + note
            ),
            measured=d,
            threshold=_W104_LOW_FRAC * vdw_sum,
            atoms=[site_i, site_j],
        )
    if d > _W104_HIGH_FRAC * vdw_sum:
        return Check(
            code="W104",
            severity="warning",
            message=(
                f"interlayer distance {d:.3f} Å "
                f"({sym_i}-{sym_j}, sites {site_i} and {site_j}) is "
                f"above {_W104_HIGH_FRAC:g}x the van der Waals radii "
                f"sum ({vdw_sum:.2f} Å): the layers look detached" + note
            ),
            measured=d,
            threshold=_W104_HIGH_FRAC * vdw_sum,
            atoms=[site_i, site_j],
        )
    return None


# --------------------------------------------------------------------------------------
# Physicality checks (v2) and the legacy validate gate
# --------------------------------------------------------------------------------------


def run_checks(
    structure: Structure,
    *,
    max_atoms: int = 2000,
    warn_above: int = 500,
    slab_vacuum_ang: Optional[float] = None,
    periodic: Optional[Sequence[bool]] = None,
    intended_layers: Optional[int] = None,
    expected_counts: Optional[Mapping[str, int]] = None,
    strain_report: Optional[Sequence[Mapping[str, Any]]] = None,
    max_strain_pct: float = 5.0,
    strain_authorized: bool = False,
    molecule_reference: Optional[Mapping[str, float]] = None,
    geometry_estimated: bool = False,
    normal: Optional[Sequence[float]] = None,
    cache: CheckCache | None = None,
) -> list[Check]:
    """Run every physicality check; return findings, never raise on them.

    This is the v2 checker (SPEC §6 / task 12): the builder calls it,
    stores the result, raises when an *error* check fires and derives
    its warning strings from the non-error checks. Check order is the
    error priority: E005 (empty / degenerate cell / atom limit) first,
    then E001 (overlap), then the E002 separation forms, E003 (layers),
    E004 (composition); advisories sit next to their measurement,
    I900 (oxidation-state guess) closes the measurements and I201
    (DFT hints, only when at least one hint exists) is the final check.

    Args:
        structure: the pymatgen ``Structure`` to check (not mutated).
        max_atoms: hard upper bound on the site count (default 2000).
        warn_above: soft threshold above which W900 fires (default 500).
        slab_vacuum_ang: when given, the vacuum gap along the normal
            must reach this many Å (E002, explicit form, legacy message;
            1e-6 Å tolerance).
        periodic: three flags ``[a1, a2, a3]`` marking PERIODIC crystal
            directions (3D crystal ``[T,T,T]``; slab or monolayer
            ``[T,T,F]``; ribbon ``[T,F,F]``; molecule or cluster in a
            box ``[F,F,F]``). Drives the generic E002 image-distance
            check; absent means the caller has no periodicity context
            and E002 (generic form) is skipped, never guessed.
        intended_layers: layer count the request intends (monolayer 1,
            bilayer 2, N-layer N). Drives E003 against the MEASURED
            bonded-2D component count. Slabs cut from 3D crystals pass
            ``None``.
        expected_counts: full per-element atom counts the operations
            should produce (parent counts x supercell, minus vacancies,
            plus substitutions and interstitials). E004 compares element
            counts, never the reduced formula. Absent skips E004.
        strain_report: per-component strain dicts, each carrying
            ``max_abs_pct`` (and optionally a identifying key such as
            ``component`` / ``id`` / ``axis`` / ``label``). Every
            component above 2% emits W101; a component above
            ``max_strain_pct`` without ``strain_authorized`` emits the
            blocking E006.
        max_strain_pct: strain limit for E006 (default 5).
        strain_authorized: whether the builder was allowed to apply the
            strain — suppresses E006, never W101.
        molecule_reference: reference bond lengths of the molecule
            (``{"C-C": 1.54}``). Its presence marks the build as a
            molecule guest box (generic E002 limit 12 Å) and drives W105:
            each reference bond is measured in the structure and a
            change beyond 2% is reported.
        geometry_estimated: whether the lattice/gaps were estimated —
            emits W106 (unrelaxed geometry advisory) when true.
        normal: direction to measure the slab vacuum along, overriding
            the default ``geom.c_star_normal`` (non-orthogonal slab
            cells pass their own normal).
        cache: optional campaign-local reuse of identical geometric or
            chemical measurements. Every candidate still runs every check.

    Returns:
        The list of :class:`Check` findings in evaluation order.

    Raises:
        TypeError: ``structure`` is not a pymatgen ``Structure``.
        ValueError: malformed keyword arguments (``periodic`` without
            exactly three flags, ``intended_layers`` below 1, an
            ``expected_counts`` entry that is not a non-negative
            integer) — caller bugs fail fast. Never raised for anything
            measured on the structure itself.
    """
    _require_structure(structure)

    # --- keyword validation: caller bugs fail fast, before any measuring ---
    periodic_flags: Optional[list[bool]] = None
    if periodic is not None:
        flags = [bool(p) for p in periodic]
        if len(flags) != 3:
            raise ValueError(
                "periodic must hold three flags (a1, a2, a3), "
                f"got {len(flags)}"
            )
        periodic_flags = flags
    if intended_layers is not None and (
        isinstance(intended_layers, bool)
        or not isinstance(intended_layers, int)
        or intended_layers < 1
    ):
        raise ValueError(
            f"intended_layers must be a positive integer or None, "
            f"got {intended_layers!r}"
        )
    expected: Optional[dict[str, int]] = None
    if expected_counts is not None:
        expected = {}
        for element, count in expected_counts.items():
            if (
                not isinstance(element, str)
                or isinstance(count, bool)
                or not isinstance(count, int)
                or count < 0
            ):
                raise ValueError(
                    "expected_counts must map element symbols to "
                    f"non-negative integers, got {element!r}: {count!r}"
                )
            expected[element] = count
    bond_references: list[tuple[str, str, str, float]] = []
    if molecule_reference is not None:
        for key, reference in molecule_reference.items():
            parts = re.split(r"[-=]", key) if isinstance(key, str) else []
            if len(parts) != 2 or not all(
                _is_element_symbol(part) for part in parts
            ):
                raise ValueError(
                    "molecule_reference keys must look like 'A-B' (or "
                    f"'A=B') with element symbols, got {key!r}"
                )
            if isinstance(reference, bool) or not isinstance(
                reference, (int, float)
            ):
                raise ValueError(
                    "molecule_reference values must be reference bond "
                    f"lengths in Å, got {key!r}: {reference!r}"
                )
            ref = float(reference)
            if not ref > 0.0:
                raise ValueError(
                    "molecule_reference values must be positive, got "
                    f"{key!r}: {ref:g}"
                )
            bond_references.append((str(key), parts[0], parts[1], ref))

    checks: list[Check] = []
    n = structure.num_sites

    # --- E005: empty structure (nothing else is measurable) ---
    if n == 0:
        checks.append(
            Check(
                code="E005",
                severity="error",
                message=(
                    "structure has no sites; refusing to build a POSCAR"
                ),
                measured=0.0,
            )
        )
        return checks

    # --- E005: degenerate cell, then atom limit (legacy evaluation order) ---
    volume = float(structure.lattice.volume)
    if volume <= 0.0:
        checks.append(
            Check(
                code="E005",
                severity="error",
                message=f"cell volume must be positive, got {volume:g} Å³",
                measured=volume,
                threshold=0.0,
            )
        )
    short_vectors = [
        (name, float(length))
        for name, length in zip("abc", structure.lattice.abc, strict=True)
        if length < MIN_LATTICE_VECTOR_ANG
    ]
    if short_vectors:
        listed = ", ".join(
            f"{name}={length:.3f} Å" for name, length in short_vectors
        )
        checks.append(
            Check(
                code="E005",
                severity="error",
                message=(
                    "lattice vector(s) below "
                    f"{MIN_LATTICE_VECTOR_ANG:g} Å: {listed}"
                ),
                measured=min(length for _n, length in short_vectors),
                threshold=float(MIN_LATTICE_VECTOR_ANG),
            )
        )
    cell_ok = volume > 0.0 and not short_vectors

    if n > max_atoms:
        checks.append(
            Check(
                code="E005",
                severity="error",
                message=(
                    f"{n} atoms exceeds the maximum of {max_atoms}; "
                    "reduce the supercell size or defect counts"
                ),
                measured=float(n),
                threshold=float(max_atoms),
            )
        )
    elif n > warn_above:
        checks.append(
            Check(
                code="W900",
                severity="warning",
                message=(
                    f"{n} atoms is above the {warn_above}-atom warning "
                    f"threshold (hard maximum {max_atoms})"
                ),
                measured=float(n),
                threshold=float(warn_above),
            )
        )

    # --- W101 / E006: strain report, per component ---
    # Caller-supplied data, no geometry needed. W101 is the advisory
    # (any component above 2%); E006 blocks when a component exceeds
    # max_strain_pct and the strain was not authorized.
    if strain_report:
        strain_components: list[tuple[float, str]] = []
        for index, entry in enumerate(strain_report):
            if not isinstance(entry, _AbcMapping):
                raise ValueError(
                    "strain_report entries must be mappings with "
                    f"'max_abs_pct', got {entry!r}"
                )
            raw = entry.get("max_abs_pct", 0.0)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(
                    "strain_report 'max_abs_pct' must be a number, got "
                    f"{raw!r}"
                )
            pct = float(raw)
            label = (
                entry.get("component")
                or entry.get("id")
                or entry.get("axis")
                or entry.get("label")
                or f"component {index + 1}"
            )
            strain_components.append((pct, str(label)))
        max_pct = max((pct for pct, _ in strain_components), default=0.0)
        for pct, label in strain_components:
            if pct > _W101_PER_COMPONENT_PCT:
                checks.append(
                    Check(
                        code="W101",
                        severity="warning",
                        message=(
                            f"strain of {pct:.1f}% on {label} is above "
                            f"the {_W101_PER_COMPONENT_PCT:g}% "
                            "per-component advisory"
                        ),
                        measured=pct,
                        threshold=float(_W101_PER_COMPONENT_PCT),
                    )
                )
        if (
            not strain_authorized
            and max_pct > max_strain_pct
        ):
            checks.append(
                Check(
                    code="E006",
                    severity="error",
                    message=(
                        f"strain of {max_pct:.1f}% exceeds the "
                        f"{max_strain_pct:g}% limit and was not "
                        "authorized"
                    ),
                    measured=max_pct,
                    threshold=float(max_strain_pct),
                )
            )

    # --- W106: estimated, unrelaxed geometry ---
    if geometry_estimated:
        checks.append(
            Check(
                code="W106",
                severity="warning",
                message=(
                    "geometry was estimated (lattice, gap or cell "
                    "parameters not taken from a measured reference): "
                    "treat the cell as a starting point for relaxation"
                ),
            )
        )

    # --- E004: full element counts vs the builder's expectation ---
    # Composition only: safe to measure even on a degenerate cell.
    composition = structure.composition
    amounts = composition.get_el_amt_dict()
    if expected is not None:
        actual = {element: int(round(amount)) for element, amount in amounts.items()}
        elements = sorted(set(expected) | set(actual))
        wanted = {element: expected.get(element, 0) for element in elements}
        got = {element: actual.get(element, 0) for element in elements}
        if wanted != got:
            checks.append(
                Check(
                    code="E004",
                    severity="error",
                    message=(
                        "element counts differ from the request: expected "
                        f"{_format_counts(wanted)}, measured "
                        f"{_format_counts(got)}"
                    ),
                )
            )

    # --- geometry-dependent checks ---
    # Skipped when the cell is degenerate or the structure is over the
    # atom limit: distance math on a broken lattice is garbage and the
    # O(n^2) matrix on an over-limit cell is a memory bomb — exactly the
    # two cases the legacy path raised before reaching (so the wrapper
    # raises the identical error first either way).
    measurable = cell_ok and n <= max_atoms
    # Flags shared with the I201 hints (evaluated only when measurable).
    w103_fired = False
    w103_dipol: Optional[float] = None
    w107_fired = False
    charges = _charges_for_amounts(amounts, cache) if cell_ok else None
    if measurable:
        # --- E001: minimum interatomic distance (hard floor) ---
        # Only molecule references also need arbitrary pair distances.
        distances = structure.distance_matrix if bond_references and n >= 2 else None
        neighbors = _nearest_neighbors(structure, cache, distances)
        pair = neighbors.closest
        if pair is not None:
            d, i, j = pair
            sym_i = structure[i].specie.symbol
            sym_j = structure[j].specie.symbol
            if d < MIN_DIST_ANG:
                checks.append(
                    Check(
                        code="E001",
                        severity="error",
                        message=(
                            f"minimum interatomic distance {d:.3f} Å "
                            f"({sym_i}-{sym_j}, sites {i} and {j}) is "
                            f"below the {MIN_DIST_ANG:g} Å hard floor"
                        ),
                        measured=d,
                        threshold=float(MIN_DIST_ANG),
                        atoms=[i, j],
                    )
                )

        # --- E001 / W901 / W902: per-atom nearest-neighbor ratio ---
        # ratio = d / (r_cov_i + r_cov_j); needs tabulated radii and
        # silently skips atoms whose pair has none (no faked warning).
        worst_short, worst_long, skipped = _nearest_neighbor_ratio_report(
            structure, neighbors
        )
        if skipped:
            log.debug(
                "covalent-radii ratio check skipped for %d atom(s) with "
                "no tabulated covalent radius", skipped,
            )
        if worst_short is not None:
            ratio, i, j, _d = worst_short
            if ratio < _RATIO_ERROR:
                checks.append(
                    Check(
                        code="E001",
                        severity="error",
                        message=(
                            "overlapping atoms: closest contact "
                            f"{_ratio_contact_description(structure, worst_short)} "
                            f"— below the {_RATIO_ERROR:g}x hard floor"
                        ),
                        measured=float(ratio),
                        threshold=float(_RATIO_ERROR),
                        atoms=[i, j],
                    )
                )
            elif ratio < _RATIO_WARN_LOW:
                checks.append(
                    Check(
                        code="W901",
                        severity="warning",
                        message=(
                            "suspected too-short bond: "
                            f"{_ratio_contact_description(structure, worst_short)} "
                            f"— below {_RATIO_WARN_LOW:g}x"
                        ),
                        measured=float(ratio),
                        threshold=float(_RATIO_WARN_LOW),
                        atoms=[i, j],
                    )
                )
        if worst_long is not None and worst_long[0] > _RATIO_WARN_HIGH:
            ratio, i, j, _d = worst_long
            checks.append(
                Check(
                    code="W902",
                    severity="warning",
                    message=(
                        "unusually sparse contact: "
                        f"{_ratio_contact_description(structure, worst_long)} "
                        f"— above {_RATIO_WARN_HIGH:g}x (advisory only)"
                    ),
                    measured=float(ratio),
                    threshold=float(_RATIO_WARN_HIGH),
                    atoms=[i, j],
                )
            )

        # --- W102: skewed cell (lattice angle outside 30..150 degrees) ---
        bad_angles = [
            (name, float(angle))
            for name, angle in zip(
                ("alpha", "beta", "gamma"), structure.lattice.angles
            )
            if angle < _W102_MIN_ANGLE_DEG or angle > _W102_MAX_ANGLE_DEG
        ]
        if bad_angles:
            listed = ", ".join(
                f"{name}={angle:.1f}°" for name, angle in bad_angles
            )
            worst_angle = max(
                bad_angles,
                key=lambda item: max(
                    _W102_MIN_ANGLE_DEG - item[1],
                    item[1] - _W102_MAX_ANGLE_DEG,
                    0.0,
                ),
            )
            checks.append(
                Check(
                    code="W102",
                    severity="warning",
                    message=(
                        "skewed cell: lattice angle(s) outside the "
                        f"{_W102_MIN_ANGLE_DEG:g}-{_W102_MAX_ANGLE_DEG:g}° "
                        f"range: {listed}"
                    ),
                    measured=worst_angle[1],
                )
            )

        # --- E002, explicit form: requested slab vacuum (legacy message) ---
        # Measured as the largest periodic gap along the normal
        # (c* by default, wrap-around included, never larger than the
        # cell height along the normal).
        if slab_vacuum_ang is not None:
            measure_direction = (
                normal if normal is not None
                else c_star_normal(structure.lattice)
            )
            gap = measure_vacuum(structure, measure_direction)
            if gap + _VACUUM_TOL_ANG < slab_vacuum_ang:
                checks.append(
                    Check(
                        code="E002",
                        severity="error",
                        message=(
                            f"slab vacuum along c is {gap:.3f} Å, below "
                            f"the requested {slab_vacuum_ang:g} Å"
                        ),
                        measured=gap,
                        threshold=float(slab_vacuum_ang),
                    )
                )

        # --- W103: asymmetric / polar surface detector ---
        # Evaluated BEFORE the generic E002 because it raises that
        # limit to 15 Å (design: "Order of evaluation: W103 first").
        # Only a structure with a non-periodic direction has outer
        # faces; a molecule guest box (molecule_reference) is not a
        # slab and is excluded.
        if (
            periodic_flags is not None
            and not all(periodic_flags)
            and molecule_reference is None
        ):
            measure_direction = (
                normal if normal is not None
                else c_star_normal(structure.lattice)
            )
            w103_dipol = _w103_dipol_c(structure, measure_direction, charges)
            if w103_dipol is not None:
                w103_fired = True
                message = (
                    "polar or asymmetric slab: the two outer faces "
                    "differ; a dipole correction is advised — "
                    "LDIPOL = .TRUE., IDIPOL = 3, DIPOL near the centre "
                    f"of charge (about 0.5 0.5 {w103_dipol:.3f} "
                    "fractional; an estimate from oxidation-state "
                    "guesses, geometric centre when no guess exists)"
                )
                if (
                    abs(float(structure.lattice.alpha) - 90.0)
                    > _W103_SKEW_TOL_DEG
                    or abs(float(structure.lattice.beta) - 90.0)
                    > _W103_SKEW_TOL_DEG
                ):
                    message += (
                        " caveat: the dipole correction assumes the "
                        "surface normal is along the third lattice "
                        "vector; use a cell with c perpendicular to the "
                        "surface (see the VASP wiki on LDIPOL/IDIPOL)"
                    )
                checks.append(
                    Check(
                        code="W103",
                        severity="warning",
                        message=message,
                    )
                )

        # --- E002, generic form: atom-to-image separation ---
        # The smallest atom-to-periodic-image distance for lattice shifts
        # with a component along a NON-periodic direction. W103 raises
        # the limit to 15 Å; molecule guest boxes use 12 Å.
        if periodic_flags is not None:
            measure_direction = (
                normal if normal is not None
                else c_star_normal(structure.lattice)
            )
            if molecule_reference is not None:
                limit = _E002_MIN_IMAGE_MOLECULE_ANG
            elif w103_fired:
                limit = _E002_MIN_IMAGE_POLAR_ANG
            else:
                limit = _E002_MIN_IMAGE_ANG
            image_min = image_distances(structure, periodic_flags)
            if math.isfinite(image_min) and image_min < limit - 1e-6:
                checks.append(
                    Check(
                        code="E002",
                        severity="error",
                        message=(
                            "smallest atom-to-image distance across "
                            f"non-periodic directions is {image_min:.3f} Å, "
                            f"below the {limit:g} Å minimum; increase the "
                            "vacuum or separation along the non-periodic "
                            "axis"
                        ),
                        measured=float(image_min),
                        threshold=float(limit),
                    )
                )

        # --- shared layer measurement (E003, W104) ---
        # Measuring must never crash a build: a layer_stats failure (an
        # off-lattice normal, a pathological cell) skips the layer
        # checks with a log note instead of raising.
        layer_measurement: Optional[LayerStats] = None
        try:
            layer_measurement = layer_stats(structure)
        except Exception as exc:  # noqa: BLE001 - measurement, never fatal
            log.warning(
                "layer_stats failed for %s: %s",
                structure.composition.reduced_formula,
                exc,
            )

        # --- E003: measured bonded-2D layer count vs the request ---
        # Layers are 2D connected components of the periodic bond graph
        # (geom.layer_stats) — never a clustering of atom heights. A
        # fractured "layer" shows up as extra components, so it fails
        # the count comparison; a bulk/molecule build reports 0 layers.
        if intended_layers is not None and layer_measurement is not None:
            stats = layer_measurement
            if stats.n_layers != intended_layers:
                if stats.n_layers == 0:
                    message = (
                        "no bonded 2D layer found (the bond graph is not "
                        "two-dimensional); the request intended "
                        f"{intended_layers} layer(s)"
                    )
                else:
                    message = (
                        f"measured {stats.n_layers} bonded 2D layer(s); "
                        f"the request intended {intended_layers}"
                    )
                checks.append(
                    Check(
                        code="E003",
                        severity="error",
                        message=message,
                        measured=float(stats.n_layers),
                        threshold=float(intended_layers),
                    )
                )

        # --- W104: interlayer distance vs the van der Waals contact ---
        # Measured from the bonded layer gaps (never atom-height
        # clustering): the nearest cross-layer atom pair of every
        # consecutive layer pair is compared against its van der Waals
        # radii sum. Below 0.75x the layers overlap; above 1.4x they
        # look detached. Pairs without tabulated radii are skipped.
        # Fallback (n_layers == 1): two sheets that bonded together at a
        # too-small gap measure as ONE layer, so a single sheet at least
        # _W104_MERGED_MIN_THICKNESS_A thick is split at the internal
        # gap whose groups are each at most
        # _W104_MONOLAYER_GROUP_MAX_THICKNESS_A thick (monolayer-like —
        # a genuine merged van-der-Waals stack) and the two groups
        # scored with the same thresholds
        # (_w104_merged_layer_check). Genuine monolayers (~3 Å) stay
        # below the entry gate; dense covalent slabs have no
        # monolayer-like split and never fire.
        if layer_measurement is not None and layer_measurement.n_layers >= 2:
            stats = layer_measurement
            frac = structure.frac_coords
            for index in range(stats.n_layers):
                j = (index + 1) % stats.n_layers
                ids_i = list(stats.layers[index].site_ids)
                ids_j = list(stats.layers[j].site_ids)
                pair_dist = structure.lattice.get_all_distances(
                    frac[ids_i], frac[ids_j]
                )
                flat = int(np.argmin(pair_dist))
                a, b = divmod(flat, pair_dist.shape[1])
                d = float(pair_dist[a, b])
                site_i = ids_i[a]
                site_j = ids_j[b]
                sym_i = structure[site_i].specie.symbol
                sym_j = structure[site_j].specie.symbol
                r_i = _vdw_radius(sym_i)
                r_j = _vdw_radius(sym_j)
                if r_i is None or r_j is None:
                    log.debug(
                        "W104 skipped for layer pair %d-%d: no tabulated "
                        "van der Waals radius for %s-%s",
                        index, j, sym_i, sym_j,
                    )
                    continue
                vdw_sum = r_i + r_j
                if d < _W104_LOW_FRAC * vdw_sum:
                    checks.append(
                        Check(
                            code="W104",
                            severity="warning",
                            message=(
                                f"interlayer distance {d:.3f} Å "
                                f"({sym_i}-{sym_j}, sites {site_i} and "
                                f"{site_j}) is below "
                                f"{_W104_LOW_FRAC:g}x the van der Waals "
                                f"radii sum ({vdw_sum:.2f} Å): the "
                                "layers overlap"
                            ),
                            measured=d,
                            threshold=_W104_LOW_FRAC * vdw_sum,
                            atoms=[site_i, site_j],
                        )
                    )
                elif d > _W104_HIGH_FRAC * vdw_sum:
                    checks.append(
                        Check(
                            code="W104",
                            severity="warning",
                            message=(
                                f"interlayer distance {d:.3f} Å "
                                f"({sym_i}-{sym_j}, sites {site_i} and "
                                f"{site_j}) is above "
                                f"{_W104_HIGH_FRAC:g}x the van der Waals "
                                f"radii sum ({vdw_sum:.2f} Å): the "
                                "layers look detached"
                            ),
                            measured=d,
                            threshold=_W104_HIGH_FRAC * vdw_sum,
                            atoms=[site_i, site_j],
                        )
                    )
        elif (
            layer_measurement is not None
            and layer_measurement.n_layers == 1
        ):
            merged = _w104_merged_layer_check(structure, layer_measurement)
            if merged is not None:
                checks.append(merged)

        # --- W105: molecule bond lengths vs the reference ---
        # Each reference bond "A-B" is measured as the shortest A-B
        # distance in the structure (minimum image) and compared with
        # the reference length; a change beyond 2% is reported. Bonds
        # whose elements are absent are skipped, never faked.
        if bond_references and distances is not None:
            np.fill_diagonal(distances, np.inf)
            for key, sym_a, sym_b, reference in bond_references:
                sites_a = [
                    i
                    for i, site in enumerate(structure)
                    if site.specie.symbol == sym_a
                ]
                if sym_a == sym_b:
                    sites_b = sites_a
                else:
                    sites_b = [
                        i
                        for i, site in enumerate(structure)
                        if site.specie.symbol == sym_b
                    ]
                if not sites_a or not sites_b or (
                    sym_a == sym_b and len(sites_a) < 2
                ):
                    log.debug(
                        "W105 skipped for %s: no %s-%s pair to measure",
                        key, sym_a, sym_b,
                    )
                    continue
                d_min = float(distances[np.ix_(sites_a, sites_b)].min())
                if not math.isfinite(d_min):
                    continue
                deviation = abs(d_min - reference) / reference
                if deviation > _W105_TOL_FRAC:
                    checks.append(
                        Check(
                            code="W105",
                            severity="warning",
                            message=(
                                f"molecule bond {key} measured "
                                f"{d_min:.3f} Å against the reference "
                                f"{reference:.3f} Å — changed by "
                                f"{100.0 * deviation:.1f}% (tolerance "
                                f"{100.0 * _W105_TOL_FRAC:g}%)"
                            ),
                            measured=d_min,
                            threshold=float(reference),
                        )
                    )

        # --- W107: magnetic hints (molecular O2, magnetic 3d metals) ---
        element_symbols = set(amounts)
        o2_atoms: list[int] = []
        if "O" in element_symbols:
            try:
                for component in bonded_components(structure):
                    ids = [int(i) for i in component.site_ids]
                    if (
                        component.dimensionality == 0
                        and len(ids) == 2
                        and all(
                            structure[i].specie.symbol == "O" for i in ids
                        )
                    ):
                        o2_atoms = ids
                        break
            except Exception as exc:  # noqa: BLE001 - hint, never fatal
                log.debug("O2 detection failed: %s", exc)
        magnetic_metals = sorted(
            element_symbols & _COMMONLY_MAGNETIC_3D_METALS
        )
        if o2_atoms or magnetic_metals:
            w107_fired = True
            reasons: list[str] = []
            if o2_atoms:
                reasons.append(
                    "molecular O2 present (a triplet in its ground state)"
                )
            if magnetic_metals:
                reasons.append(
                    "magnetic metal(s) present: "
                    + ", ".join(magnetic_metals)
                )
            checks.append(
                Check(
                    code="W107",
                    severity="warning",
                    message=(
                        "magnetic hint: "
                        + "; ".join(reasons)
                        + " — consider a spin-polarized calculation "
                        "(ISPIN = 2) with an appropriate MAGMOM"
                    ),
                    atoms=o2_atoms or None,
                )
            )

    # --- I900: oxidation-state guess (info only) ---
    # Emitted only for a healthy cell: the legacy gate raised before it
    # whenever the cell was broken, and a build blocked by E005 never
    # shows an oxidation note.
    if cell_ok:
        checks.append(
            Check(
                code="I900",
                severity="info",
                message=_format_oxidation(charges),
            )
        )

        # --- I201: DFT hints (info, only when at least one exists) ---
        hints: list[str] = []
        if periodic_flags is not None and not all(periodic_flags):
            hints.append(
                "use a single k-point (a 1x1 mesh) along every "
                "non-periodic (vacuum) direction"
            )
        if w103_fired and w103_dipol is not None:
            hints.append(
                "dipole correction: LDIPOL = .TRUE., IDIPOL = 3, DIPOL "
                f"near the centre of charge (about 0.5 0.5 {w103_dipol:.3f} "
                "fractional; an estimate)"
            )
        if w107_fired:
            hints.append(
                "spin polarization suggested: ISPIN = 2 with an "
                "element-appropriate MAGMOM"
            )
        if hints:
            checks.append(
                Check(
                    code="I201",
                    severity="info",
                    message="DFT hints: " + "; ".join(hints),
                )
            )

    if log.isEnabledFor(logging.INFO):
        log.info(
            "checked %s: %d sites, volume %.1f Å³, %d error(s), %d warning(s)",
            composition.reduced_formula,
            n,
            volume,
            sum(1 for c in checks if c.severity == "error"),
            sum(1 for c in checks if c.severity == "warning"),
        )
    return checks


def validate_structure(
    structure: Structure,
    *,
    max_atoms: int = 2000,
    warn_above: int = 500,
    slab_vacuum_ang: Optional[float] = None,
) -> list[str]:
    """Validate a built structure; return warnings, raise on blocking errors.

    Thin v1-compatibility wrapper over :func:`run_checks` (task 12): the
    first error check becomes a ``ValueError`` carrying the exact legacy
    message, and the non-error checks' messages are returned as the
    warning strings, in the same order as before.

    Args:
        structure: the pymatgen ``Structure`` to check (not mutated).
        max_atoms: hard upper bound on the site count (AGENTS.md §7 says
            2000, configurable).
        warn_above: soft threshold above which a warning is emitted
            (default 500 per AGENTS.md §7).
        slab_vacuum_ang: when given, the vacuum gap along c must be at least
            this many Å (checked with a 1e-6 Å tolerance).

    Returns:
        Warning / info strings (possibly empty; the oxidation-state guess is
        info-only and always present unless guessing found nothing, in which
        case an explicit note is present).

    Raises:
        TypeError: ``structure`` is not a pymatgen ``Structure``.
        ValueError: empty structure, non-positive volume, a lattice vector
            below 1 Å, more than ``max_atoms`` sites, closest pair below
            0.7 Å, a nearest-neighbor contact below 0.6x the covalent-radii
            sum (overlapping atoms), or (when requested) insufficient slab
            vacuum.
    """
    checks = run_checks(
        structure,
        max_atoms=max_atoms,
        warn_above=warn_above,
        slab_vacuum_ang=slab_vacuum_ang,
    )
    for check in checks:
        if check.severity == "error":
            raise ValueError(check.message)
    return [check.message for check in checks if check.severity != "error"]


# --------------------------------------------------------------------------------------
# Selective dynamics
# --------------------------------------------------------------------------------------


def selective_dynamics_array(
    structure: Structure,
    mode: str,
    fix_fraction: Optional[float] = None,
) -> Optional[np.ndarray]:
    """Build the ``(n_sites, 3)`` selective-dynamics matrix for ``mode``.

    Conventions follow the POSCAR format: ``True`` means the coordinate is
    free to relax (``T``), ``False`` means fixed (``F``).

    * ``mode="none"`` — ``None``: no selective-dynamics block at all.
    * ``mode="fix_bottom_fraction"`` — the ``fix_fraction`` fraction of sites
      with the *lowest Cartesian z* get ``F F F``; everything else ``T T T``.
      The number of fixed sites is ``ceil(fix_fraction * n)`` (with a tiny
      epsilon against float noise), clamped to ``[0, n]``, so at least the
      requested fraction is always fixed — safer for slab relaxations than
      fixing slightly too little. Ties in z keep the original site order
      (stable sort).

    Returns:
        ``None`` for ``"none"``, otherwise a bool array of shape
        ``(n_sites, 3)``.

    Raises:
        TypeError: ``structure`` is not a pymatgen ``Structure``.
        ValueError: unknown ``mode``, missing or out-of-range
            ``fix_fraction``.
    """
    _require_structure(structure)
    if mode == "none":
        return None
    if mode not in _SD_MODES:
        raise ValueError(
            f"selective_dynamics mode must be one of {_SD_MODES}, got {mode!r}"
        )
    if mode == "fix_bottom_fraction":
        if fix_fraction is None:
            raise ValueError(
                "fix_fraction is required when mode='fix_bottom_fraction'"
            )
        if not 0.0 <= fix_fraction <= 1.0:
            raise ValueError(
                f"fix_fraction must be within 0..1, got {fix_fraction:g}"
            )
        n = structure.num_sites
        sd = np.ones((n, 3), dtype=bool)
        n_fix = min(int(math.ceil(fix_fraction * n - 1e-9)), n)
        if n_fix > 0:
            z = structure.cart_coords[:, 2]
            order = np.argsort(z, kind="stable")
            sd[order[:n_fix]] = False
        return sd
    raise ValueError(f"unknown selective_dynamics mode {mode!r}")  # pragma: no cover


# --------------------------------------------------------------------------------------
# POSCAR output
# --------------------------------------------------------------------------------------


def _grouped_for_poscar(
    structure: Structure, selective_dynamics: Optional[np.ndarray]
) -> tuple[Structure, Optional[np.ndarray]]:
    """Return ``(structure, sd)`` with species sorted and grouped.

    VASP requires all sites of one species to be contiguous in the POSCAR;
    pymatgen 2026.x writes sites in the order they appear, so the grouping is
    done here with a *stable* sort by element symbol (the original order is
    preserved within each species, keeping output reproducible from the build
    seed). A selective-dynamics array handed in in the input site order is
    permuted with the same sort so flags stay attached to their atoms.

    Oxidation states are stripped from the copy: pymatgen happily writes
    ``Na+`` on the species line, which VASP cannot parse.
    """
    # Poscar already copies sites on construction. Only make a working
    # copy here if we need to mutate it before the stable grouping.
    work = structure
    if any(getattr(sp, "oxi_state", 0) for sp in work.species):
        work = structure.copy()
        work.remove_oxidation_states()

    symbols = [site.specie.symbol for site in work]
    order = sorted(range(work.num_sites), key=symbols.__getitem__)

    sd: Optional[np.ndarray] = None
    if selective_dynamics is not None:
        sd = np.asarray(selective_dynamics)
        if sd.shape != (work.num_sites, 3):
            raise ValueError(
                "selective_dynamics must have shape "
                f"({work.num_sites}, 3), got {sd.shape}"
            )
        sd = sd[order].astype(bool)

    if order == list(range(work.num_sites)):
        return work, sd

    if type(work) is Structure and not work.properties and not work.site_properties:
        # Only the order changes. The sites are read-only here and Poscar
        # immediately builds its own structure from them.
        grouped = copy(work)
        grouped.sites = [work[i] for i in order]
        return grouped, sd

    grouped = Structure(
        work.lattice,
        [work[i].specie for i in order],
        work.frac_coords[order],
        site_properties={
            key: [values[i] for i in order]
            for key, values in work.site_properties.items()
        },
    )
    return grouped, sd


def write_poscar(
    structure: Structure,
    *,
    coords: str = "direct",
    comment: str = "",
    selective_dynamics: Optional[np.ndarray] = None,
) -> str:
    """Serialize ``structure`` to POSCAR text via ``pymatgen.io.vasp.Poscar``.

    Species are sorted and grouped (VASP requirement), oxidation states are
    stripped, and the first line is ``comment``. ``selective_dynamics`` is an
    ``(n, 3)`` bool array in the *input* site order (True = free), typically
    from :func:`selective_dynamics_array`; it is permuted along with the
    grouping so each atom keeps its flags.

    Args:
        structure: the structure to write (not mutated).
        coords: ``"direct"`` (default) or ``"cartesian"`` for the coordinate
            block.
        comment: POSCAR line 1 (empty by default).
        selective_dynamics: optional flags, see above.

    Returns:
        The POSCAR as a string (no trailing newline is added beyond
        pymatgen's own formatting).

    Raises:
        TypeError: ``structure`` is not a pymatgen ``Structure``.
        ValueError: bad ``coords`` value or a ``selective_dynamics`` array
            whose shape does not match the site count.
    """
    _require_structure(structure)
    if coords not in _COORDS:
        raise ValueError(f"coords must be one of {_COORDS}, got {coords!r}")
    grouped, sd = _grouped_for_poscar(structure, selective_dynamics)
    poscar = Poscar(grouped, comment=comment, selective_dynamics=sd)
    return poscar.get_str(direct=(coords == "direct"))


@dataclass(frozen=True)
class VerifiedPoscar:
    """Keep the exact text and its round-trip parse together during staging."""

    text: str
    parsed: Poscar


def _parse_poscar(poscar_text: str) -> Poscar:
    """Parse POSCAR text back into a pymatgen ``Poscar``.

    Raises:
        ValueError: the text is not a parseable POSCAR (pymatgen's parse
            error is chained and surfaced verbatim).
    """
    try:
        return Poscar.from_str(poscar_text)
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001 - normalise pymatgen parse errors
        raise ValueError(f"could not parse POSCAR text: {exc}") from exc


def round_trip(poscar_text: str) -> Structure:
    """Parse the written text back into a structure."""
    return _parse_poscar(poscar_text).structure


def assert_round_trip(structure: Structure, poscar_text: str) -> VerifiedPoscar:
    """Assert the POSCAR text reproduces ``structure``'s composition.

    Both the per-element amounts and the reduced formula must match; the
    comparison ignores oxidation states (they are stripped on write). This is
    the §7 "round-trip" gate every written POSCAR must pass.

    Raises:
        ValueError: the parsed composition differs from the input.
    """
    _require_structure(structure)
    parsed = _parse_poscar(poscar_text)
    original = Composition(
        dict(structure.composition.get_el_amt_dict())
    )
    got = Composition(dict(parsed.structure.composition.get_el_amt_dict()))
    if original != got or (
        original.reduced_formula != got.reduced_formula
    ):
        raise ValueError(
            f"POSCAR round-trip composition mismatch: wrote "
            f"{original.reduced_formula} ({original.formula}), parsed back "
            f"{got.reduced_formula} ({got.formula})"
        )
    return VerifiedPoscar(poscar_text, parsed)


__all__ = [
    "Check",
    "VerifiedPoscar",
    "MIN_DIST_ANG",
    "MIN_LATTICE_VECTOR_ANG",
    "assert_round_trip",
    "round_trip",
    "run_checks",
    "selective_dynamics_array",
    "validate_structure",
    "write_poscar",
]
