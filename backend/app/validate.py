"""Structure validation and POSCAR output (AGENTS.md §7, §11 Phase 2 task e).

Every structure the builder produces passes through :func:`validate_structure`
before it is shown to the user. Blocking problems raise :class:`ValueError`;
advisory findings come back as a list of human-readable warning/info strings
that flow straight into ``BuildResult.warnings``.

Checks (AGENTS.md §7):

* minimum interatomic distance — hard error below ``MIN_DIST_ANG`` (0.7 Å);
* nearest-neighbor ratio — for every atom the distance to its closest
  neighbor (minimum image) is compared with the sum of the pair's covalent
  radii: ``ratio = d / (r_i + r_j)``. ``ratio < 0.6`` is a hard error
  (overlapping atoms), ``ratio < 0.8`` or ``ratio > 1.5`` a warning
  (suspected too-short bond / unusually sparse contact). Atoms whose neighbor
  has no tabulated covalent radius keep only the 0.7 Å hard floor;
* atom count — hard error above ``max_atoms`` (default 2000, configurable),
  warning above ``warn_above`` (default 500);
* cell — non-positive volume and any lattice vector shorter than
  ``MIN_LATTICE_VECTOR_ANG`` (1 Å) are hard errors;
* slabs — the vacuum gap along the slab normal (the ``c*`` direction for
  the slabs this app builds) is measured as the largest *periodic* gap
  (:func:`app.geom.measure_vacuum`, wrap-around included), and must reach
  the requested value;
* oxidation states — the pymatgen charge-neutrality guess is appended as
  an *info-only* string, never an error.

Output helpers:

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
* ``TypeError`` for anything that is not a pymatgen ``Structure``.
* ``ValueError`` for every blocking validation failure, each message naming
  the offending quantity (distance, ratio, count, volume, lattice vector,
  vacuum gap) so the API layer can surface it verbatim.
* A structure with zero sites is rejected — an empty cell cannot produce a
  POSCAR.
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
from typing import Any, Optional

import numpy as np
from pymatgen.core import Composition, Structure
from pymatgen.io.vasp import Poscar

from app.geom.vacuum import c_star_normal, measure_vacuum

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


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------


def validate_structure(
    structure: Structure,
    *,
    max_atoms: int = 2000,
    warn_above: int = 500,
    slab_vacuum_ang: Optional[float] = None,
) -> list[str]:
    """Validate a built structure; return warnings, raise on blocking errors.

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
    _require_structure(structure)
    warnings: list[str] = []

    if structure.num_sites == 0:
        raise ValueError("structure has no sites; refusing to build a POSCAR")

    # --- cell checks first: never run distance math on a degenerate lattice ---
    volume = float(structure.lattice.volume)
    if volume <= 0.0:
        raise ValueError(f"cell volume must be positive, got {volume:g} Å³")
    short = [
        f"{name}={length:.3f} Å"
        for name, length in zip("abc", structure.lattice.abc, strict=True)
        if length < MIN_LATTICE_VECTOR_ANG
    ]
    if short:
        raise ValueError(
            "lattice vector(s) below "
            f"{MIN_LATTICE_VECTOR_ANG:g} Å: {', '.join(short)}"
        )

    # --- atom count ---
    n = structure.num_sites
    if n > max_atoms:
        raise ValueError(
            f"{n} atoms exceeds the maximum of {max_atoms}; reduce the "
            "supercell size or defect counts"
        )
    if n > warn_above:
        warnings.append(
            f"{n} atoms is above the {warn_above}-atom warning threshold "
            f"(hard maximum {max_atoms})"
        )

    # --- minimum interatomic distance ---
    pair = _closest_pair(structure)
    if pair is not None:
        d, i, j = pair
        sym_i = structure[i].specie.symbol
        sym_j = structure[j].specie.symbol
        if d < MIN_DIST_ANG:
            raise ValueError(
                f"minimum interatomic distance {d:.3f} Å ({sym_i}-{sym_j}, "
                f"sites {i} and {j}) is below the {MIN_DIST_ANG:g} Å hard floor"
            )

    # --- per-atom nearest-neighbor covalent-radii ratio (§7) ---
    # Every atom's closest neighbor (minimum image) is scored as
    # ratio = d / (r_cov_i + r_cov_j). The hard floor above is radius-
    # independent and already ran; this check needs tabulated radii and
    # silently skips atoms whose pair has none (no faked warning).
    worst_short, worst_long, skipped = _nearest_neighbor_ratio_report(structure)
    if skipped:
        log.debug(
            "covalent-radii ratio check skipped for %d atom(s) with no "
            "tabulated covalent radius", skipped,
        )
    if worst_short is not None:
        if worst_short[0] < _RATIO_ERROR:
            raise ValueError(
                "overlapping atoms: closest contact "
                f"{_ratio_contact_description(structure, worst_short)} "
                f"— below the {_RATIO_ERROR:g}x hard floor"
            )
        if worst_short[0] < _RATIO_WARN_LOW:
            warnings.append(
                "suspected too-short bond: "
                f"{_ratio_contact_description(structure, worst_short)} "
                f"— below {_RATIO_WARN_LOW:g}x"
            )
    if worst_long is not None and worst_long[0] > _RATIO_WARN_HIGH:
        warnings.append(
            "unusually sparse contact: "
            f"{_ratio_contact_description(structure, worst_long)} "
            f"— above {_RATIO_WARN_HIGH:g}x (advisory only)"
        )

    # --- slab vacuum ---
    # Measured as the largest periodic gap along c* (the slab normal for
    # every slab this app cuts): wrap-around included, never larger than
    # the cell height along the normal (task 10 replaced the old
    # Cartesian-z extent with this).
    if slab_vacuum_ang is not None:
        gap = measure_vacuum(structure, c_star_normal(structure.lattice))
        if gap + _VACUUM_TOL_ANG < slab_vacuum_ang:
            raise ValueError(
                f"slab vacuum along c is {gap:.3f} Å, below the requested "
                f"{slab_vacuum_ang:g} Å"
            )

    # --- oxidation-state guess (info only) ---
    warnings.append(_oxi_state_guess_info(structure))
    log.info(
        "validated %s: %d sites, volume %.1f Å³, %d warnings",
        structure.composition.reduced_formula,
        n,
        volume,
        len(warnings),
    )
    return warnings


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
    "MIN_DIST_ANG",
    "MIN_LATTICE_VECTOR_ANG",
    "assert_round_trip",
    "round_trip",
    "selective_dynamics_array",
    "validate_structure",
    "write_poscar",
]
