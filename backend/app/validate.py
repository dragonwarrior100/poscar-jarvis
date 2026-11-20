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
* E006 / W101..W107 / I201 — strain, skewed cells, polar slabs,
  interlayer gaps, molecule bonds, estimated geometry, magnetic hints
  and DFT hints: reserved for later tasks (the kwargs are already
  accepted; :func:`_w103_applies` is a documented stub returning
  ``False`` until its task lands).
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
  ``expected_counts``) — those are caller bugs and must fail fast, not
  be silently skipped.
* Geometry-dependent checks (E001, both E002 forms, E003) are skipped
  when the cell is degenerate or the structure exceeds ``max_atoms``:
  distance math on a broken lattice or an over-limit O(n²) matrix is
  garbage or a memory bomb, exactly the cases the legacy path raised
  before reaching. E004 (composition) and I900 need no geometry.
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
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from pymatgen.core import Composition, Structure
from pymatgen.io.vasp import Poscar

from app.geom.layers import layer_stats
from app.geom.vacuum import c_star_normal, image_distances, measure_vacuum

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


def _closest_pair(
    structure: Structure,
) -> Optional[tuple[float, int, int]]:
    """Shortest periodic pair distance and its site indices, or ``None``.

    Uses the full distance matrix (minimum-image aware through
    ``Lattice.get_all_distances``), which is fine for the ≤ 2000-atom
    structures this app allows. Structures with fewer than two sites have no
    pairs and return ``None``.
    """
    if structure.num_sites < 2:
        return None
    dist = structure.distance_matrix
    np.fill_diagonal(dist, np.inf)
    flat = int(np.argmin(dist))
    i, j = divmod(flat, dist.shape[1])
    d = float(dist[i, j])
    if not math.isfinite(d):  # pragma: no cover - only for n < 2, handled above
        return None
    return d, i, j


def _nearest_neighbor_ratio_report(
    structure: Structure,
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
    n = structure.num_sites
    if n < 2:
        return None, None, 0
    dist = structure.distance_matrix
    np.fill_diagonal(dist, np.inf)
    nn_j = np.argmin(dist, axis=1)
    nn_d = dist[np.arange(n), nn_j]
    worst_short: Optional[tuple[float, int, int, float]] = None
    worst_long: Optional[tuple[float, int, int, float]] = None
    skipped = 0
    for i in range(n):
        j = int(nn_j[i])
        d = float(nn_d[i])
        if not math.isfinite(d):  # pragma: no cover - n >= 2 guarantees a pair
            continue
        sym_i = structure[i].specie.symbol
        sym_j = structure[j].specie.symbol
        r_i = _COVALENT_RADII.get(sym_i)
        r_j = _COVALENT_RADII.get(sym_j)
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
    # Plain element amounts so an oxidized input structure (Na+/Cl-) does not
    # confuse the guesser.
    comp = Composition(dict(structure.composition.get_el_amt_dict()))
    try:
        guesses = comp.oxi_state_guesses()
    except Exception as exc:  # noqa: BLE001 - info only, never fatal
        log.debug("oxi_state_guesses failed for %s: %s", comp, exc)
        guesses = []
    if not guesses:
        return "oxidation states: no charge-neutral guess found (info only)"
    guess = guesses[0]
    pretty = " ".join(f"{el}({val:+g})" for el, val in sorted(guess.items()))
    return f"oxidation-state guess (info only): {pretty}"


def _format_counts(counts: Mapping[str, int]) -> str:
    """``"Mo1 S2"`` style element-count list, sorted by symbol (E004)."""
    if not counts:
        return "(no atoms)"
    return " ".join(f"{el}{counts[el]}" for el in sorted(counts))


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


# --------------------------------------------------------------------------------------
# Physicality checks (v2) and the legacy validate gate
# --------------------------------------------------------------------------------------


def _w103_applies(
    structure: Structure, normal: Sequence[float]
) -> bool:
    """PLACEHOLDER for the asymmetric / polar-slab detector (later task).

    The full contract (tasks/task12_design.md, "W103"), to be implemented
    when its task lands — until then this stub always returns ``False``
    so no W103 check fires and E002 keeps its plain 10/12 Å limits:

    * fire when the top and bottom outer planes differ in species
      (species of atoms within 0.5 Å of the min and max projection along
      ``normal``), or when the oxidation-state charge centre sits away
      from the geometric centre along ``normal``;
    * also fire for stacks and heterostructures whose two outer faces
      differ (Janus MoSSe fires, plain MoS2 does not; a one-sided
      H-passivated slab fires);
    * the emitted W103 check must suggest DIPOL (charge-centre
      estimate), ``LDIPOL = .TRUE.``, ``IDIPOL = 3``, and add the
      skewed-cell caveat when alpha/beta differ from 90° by more than
      1°.

    Args:
        structure: the structure being checked (never mutated).
        normal: unit Cartesian normal of the outer planes (the same
            direction the caller measures vacuum along).

    Returns:
        ``False`` — always, until the real detector lands.
    """
    del structure, normal  # measured in the W103 task, not yet
    return False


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
) -> list[Check]:
    """Run every physicality check; return findings, never raise on them.

    This is the v2 checker (SPEC §6 / task 12): the builder calls it,
    stores the result, raises when an *error* check fires and derives
    its warning strings from the non-error checks. Check order is the
    error priority: E005 (empty / degenerate cell / atom limit) first,
    then E001 (overlap), then the E002 separation forms, E003 (layers),
    E004 (composition); advisories sit next to their measurement and
    I900 (oxidation-state guess) is always last.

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
        strain_report: per-component strain dicts (``max_abs_pct``) —
            reserved for task 16 (E006 / W101); accepted, not used yet.
        max_strain_pct: strain limit for E006/W101 (default 5) —
            reserved for task 16; accepted, not used yet.
        strain_authorized: whether the builder was allowed to apply the
            strain — reserved for task 16; accepted, not used yet.
        molecule_reference: reference bond lengths of the molecule —
            reserved for task 18 (W105). Until then its presence only
            marks the build as a molecule guest box, which raises the
            generic E002 limit to 12 Å.
        geometry_estimated: whether the lattice/gaps were estimated —
            reserved for W106; accepted, not used yet.
        normal: direction to measure the slab vacuum along, overriding
            the default ``geom.c_star_normal`` (non-orthogonal slab
            cells pass their own normal).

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
    # Reserved for later tasks (16 / 18): the signature is complete now
    # so those tasks implement bodies, not signature churn.
    del strain_report, max_strain_pct, strain_authorized, geometry_estimated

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

    # --- E004: full element counts vs the builder's expectation ---
    # Composition only: safe to measure even on a degenerate cell.
    if expected is not None:
        actual = {
            element: int(round(amount))
            for element, amount in structure.composition.get_el_amt_dict().items()
        }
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
    if measurable:
        # --- E001: minimum interatomic distance (hard floor) ---
        pair = _closest_pair(structure)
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
            structure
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

        # --- E002, generic form: atom-to-image separation ---
        # The smallest atom-to-periodic-image distance for lattice shifts
        # with a component along a NON-periodic direction. W103 is
        # evaluated first because it raises the limit to 15 Å (design:
        # "Order of evaluation: W103 first"); molecule guest boxes use
        # 12 Å.
        if periodic_flags is not None:
            measure_direction = (
                normal if normal is not None
                else c_star_normal(structure.lattice)
            )
            if molecule_reference is not None:
                limit = _E002_MIN_IMAGE_MOLECULE_ANG
            elif _w103_applies(structure, measure_direction):
                limit = _E002_MIN_IMAGE_POLAR_ANG
            else:
                limit = _E002_MIN_IMAGE_ANG
            image_min = image_distances(structure, periodic_flags)
            if math.isfinite(image_min) and image_min < limit:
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

        # --- E003: measured bonded-2D layer count vs the request ---
        # Layers are 2D connected components of the periodic bond graph
        # (geom.layer_stats) — never a clustering of atom heights. A
        # fractured "layer" shows up as extra components, so it fails
        # the count comparison; a bulk/molecule build reports 0 layers.
        if intended_layers is not None:
            stats = layer_stats(structure)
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

    # --- I900: oxidation-state guess (info only, always last) ---
    # Emitted only for a healthy cell: the legacy gate raised before it
    # whenever the cell was broken, and a build blocked by E005 never
    # shows an oxidation note.
    if cell_ok:
        checks.append(
            Check(
                code="I900",
                severity="info",
                message=_oxi_state_guess_info(structure),
            )
        )

    n_errors = sum(1 for c in checks if c.severity == "error")
    n_warnings = sum(1 for c in checks if c.severity == "warning")
    log.info(
        "checked %s: %d sites, volume %.1f Å³, %d error(s), %d warning(s)",
        structure.composition.reduced_formula,
        n,
        volume,
        n_errors,
        n_warnings,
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
    work = structure.copy()
    if any(getattr(sp, "oxi_state", 0) for sp in work.species):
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


def round_trip(poscar_text: str) -> Structure:
    """Parse POSCAR text back into a pymatgen ``Structure``.

    Raises:
        ValueError: the text is not a parseable POSCAR (pymatgen's parse
            error is chained and surfaced verbatim).
    """
    try:
        return Poscar.from_str(poscar_text).structure
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001 - normalise pymatgen parse errors
        raise ValueError(f"could not parse POSCAR text: {exc}") from exc


def assert_round_trip(structure: Structure, poscar_text: str) -> None:
    """Assert the POSCAR text reproduces ``structure``'s composition.

    Both the per-element amounts and the reduced formula must match; the
    comparison ignores oxidation states (they are stripped on write). This is
    the §7 "round-trip" gate every written POSCAR must pass.

    Raises:
        ValueError: the parsed composition differs from the input.
    """
    _require_structure(structure)
    parsed = round_trip(poscar_text)
    original = Composition(
        dict(structure.composition.get_el_amt_dict())
    )
    got = Composition(dict(parsed.composition.get_el_amt_dict()))
    if original != got or (
        original.reduced_formula != got.reduced_formula
    ):
        raise ValueError(
            f"POSCAR round-trip composition mismatch: wrote "
            f"{original.reduced_formula} ({original.formula}), parsed back "
            f"{got.reduced_formula} ({got.formula})"
        )


__all__ = [
    "Check",
    "MIN_DIST_ANG",
    "MIN_LATTICE_VECTOR_ANG",
    "assert_round_trip",
    "round_trip",
    "run_checks",
    "selective_dynamics_array",
    "validate_structure",
    "write_poscar",
]
