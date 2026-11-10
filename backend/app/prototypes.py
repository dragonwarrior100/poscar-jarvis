"""Prototype / molecule / 2D builders (AGENTS.md §5.7, §5.8, §5.9).

When Materials Project has no entry, these pure functions construct common
crystal prototypes from nothing but a validated :class:`app.intent.Source`:

* ``fcc, bcc, hcp, diamond, rocksalt, zincblende, wurtzite, cscl`` — built with
  :func:`ase.build.bulk` and converted to pymatgen manually (species, cartesian
  positions, cell) so nothing depends on an ASE<->pymatgen bridge package.
* ``perovskite, rutile, fluorite, spinel`` — built with
  :meth:`pymatgen.core.Structure.from_spacegroup`.
* isolated molecules (``build_molecule``) via :func:`ase.build.molecule`,
  centered in a cubic box with padding on every side.
* 2D materials (``build_2d``: graphene, MoS2, hBN) with vacuum enforced along c.

The LLM never calls this module directly: it fills
``source.elements_for_prototype`` (roles like ``{"A": "Na", "B": "Cl"}``),
``source.value`` (the prototype name, normalised by :mod:`app.intent`) and
optionally ``source.lattice_constant_ang``; deterministic code below does the
rest. No network access anywhere in this module.

Lattice constants
-----------------
When the intent does not provide ``lattice_constant_ang`` the constant is
*estimated from tabulated data* — there are no arbitrary defaults:

* elemental prototypes take ASE ``reference_states`` ground-state values
  (Si diamond -> 5.43 Å, Cu fcc -> 3.61 Å, Mg hcp -> 3.21 Å with its c/a),
  falling back to a covalent-radius estimate when the element's reference
  symmetry does not match the requested prototype;
* ionic prototypes (rocksalt, cscl, fluorite, perovskite, rutile, spinel) use
  Shannon ionic radii of the bonded pair at charge-neutral oxidation states;
* covalent prototypes (zincblende, wurtzite) use covalent radii of the A-B
  pair;
* the nearest-neighbor distance is converted to a lattice constant through a
  geometry factor *measured* from the prototype built with ``a = 1``
  (:func:`_nn_distance_factor`), so the conversion is exact per geometry
  rather than hand-derived.

Any estimate is just an unrelaxed starting guess — :func:`app.builder.resolve_source`
records it as an assumption for the user.

Role conventions
----------------
* one-element prototypes (fcc, bcc, hcp, diamond): ``A``
* binary prototypes (rocksalt, zincblende, wurtzite, cscl): ``A`` (cation /
  first species, sits at the origin) and ``B``
* AX2 prototypes (rutile, fluorite): ``A`` (cation) and ``X`` (anion)
* perovskite ABX3 and spinel AB2X4: ``A``, ``B`` and ``X``

Failure modes
-------------
* Wrong or missing roles raise ``ValueError`` naming the required roles.
* ``A == B`` (or any repeated element) in a multi-element prototype raises
  ``ValueError``; the stoichiometry sanity check below assumes distinct
  species.
* Unknown prototype names cannot reach this module (the ``Source`` validator
  rejects them), but ``build_prototype`` re-checks defensively.
* Unknown molecules / 2D names raise ``ValueError`` with suggestions.
* A degenerate ASE cell (non-positive volume) raises ``ValueError``.
* When no tabulated radius exists for an element (and no ASE reference
  matches), the lattice constant cannot be estimated: ``ValueError`` asks
  the user to pass ``source.lattice_constant_ang`` instead of guessing.
"""

from __future__ import annotations

import itertools
import logging
from typing import Any, Optional, Union

import numpy as np
from ase import Atoms
from ase.build import bulk as ase_bulk
from ase.build import graphene as ase_graphene
from ase.build import molecule as ase_molecule
from ase.build import mx2 as ase_mx2
from ase.data import reference_states as _ASE_REFERENCE_STATES
from pymatgen.core import Element, Lattice, Structure
from pymatgen.core.periodic_table import Species

try:  # optional at import time so /healthz stays alive without it
    from pymatgen.core.molecule_structure_comparator import CovalentRadius

    #: Element symbol -> covalent radius in Å (same table app.validate uses).
    _COVALENT_RADII: dict[str, float] = dict(CovalentRadius.radius)
except ImportError:  # pragma: no cover - depends on the pymatgen build
    _COVALENT_RADII = {}

from app.intent import KNOWN_PROTOTYPES, Source

log = logging.getLogger(__name__)

#: Default vacuum gap along c for 2D materials (AGENTS.md §5.9).
VACUUM_2D_ANG = 15.0
#: Default box padding around an isolated molecule (AGENTS.md §5.8).
MOLECULE_PADDING_ANG = 10.0

# --------------------------------------------------------------------------------------
# Per-prototype tables
# --------------------------------------------------------------------------------------

#: Prototypes built from a single element (role ``A`` only).
_ELEMENTAL_PROTOTYPES: frozenset[str] = frozenset({"fcc", "bcc", "hcp", "diamond"})

#: elemental prototype -> the ``symmetry`` value in ASE's ``reference_states``
#: that matches it (ASE spells the diamond structure "diamond").
_ASE_REFERENCE_SYMMETRY: dict[str, str] = {
    "fcc": "fcc",
    "bcc": "bcc",
    "hcp": "hcp",
    "diamond": "diamond",
}

#: Ionic prototypes (AGENTS.md §5.7): estimate ``a`` from *ionic* radii.
#: Maps prototype -> ``(bonded roles, charge coefficients in role order,
#: cation roles)``. The charge coefficients express the prototype's
#: stoichiometry (rocksalt AB: 1·q_A + 1·q_B = 0; rutile AX2:
#: 1·q_A + 2·q_X = 0; perovskite ABX3; spinel AB2X4) and drive the
#: charge-neutral oxidation-state search below.
_IONIC_SPEC: dict[str, tuple[tuple[str, str], tuple[int, ...], frozenset[str]]] = {
    "rocksalt": (("A", "B"), (1, 1), frozenset({"A"})),
    "cscl": (("A", "B"), (1, 1), frozenset({"A"})),
    "rutile": (("A", "X"), (1, 2), frozenset({"A"})),
    "fluorite": (("A", "X"), (1, 2), frozenset({"A"})),
    # The octahedral B-X bond sets the cell in perovskites (a = 2 d_BX).
    "perovskite": (("B", "X"), (1, 1, 3), frozenset({"A", "B"})),
    # Ditto for spinel: the B-X octahedra fix the oxygen framework better
    # than the tetrahedral A-X bond (MgAl2O4 estimates 8.15 vs 8.08 real
    # through B-X, but 8.86 through A-X).
    "spinel": (("B", "X"), (1, 2, 4), frozenset({"A", "B"})),
}

#: Covalent prototypes: estimate ``a`` from *covalent* radii of the bonded
#: A-B pair.
_COVALENT_SPEC: dict[str, tuple[str, str]] = {
    "zincblende": ("A", "B"),
    "wurtzite": ("A", "B"),
}

#: c/a ratios used for non-cubic prototypes: to scale ``c`` when the user
#: provides ``a`` (task contract: hcp/wurtzite 1.633, rutile 0.644), and as
#: the probe c/a when measuring the geometry factor for an estimate.
_C_OVER_A: dict[str, float] = {
    "hcp": 1.633,
    "wurtzite": 1.633,
    "rutile": 0.644,
}

#: Cache: prototype name -> min-image bonded-pair distance when built with
#: a=1 (the pure-geometry factor that converts a nearest-neighbor distance
#: into a lattice constant). Depends only on the prototype geometry, never
#: on the elements, so one float per prototype suffices.
_NN_FACTOR_CACHE: dict[str, float] = {}

#: Elements each prototype needs, in role order (A first, X last).
_REQUIRED_ROLES: dict[str, tuple[str, ...]] = {
    "fcc": ("A",),
    "bcc": ("A",),
    "hcp": ("A",),
    "diamond": ("A",),
    "rocksalt": ("A", "B"),
    "zincblende": ("A", "B"),
    "wurtzite": ("A", "B"),
    "cscl": ("A", "B"),
    "perovskite": ("A", "B", "X"),
    "rutile": ("A", "X"),
    "fluorite": ("A", "X"),
    "spinel": ("A", "B", "X"),
}

#: Expected element ratio in the built structure, in role order. Used as a
#: loud sanity check on whatever ASE / from_spacegroup produced.
_EXPECTED_RATIO: dict[str, tuple[float, ...]] = {
    "fcc": (1,),
    "bcc": (1,),
    "hcp": (1,),
    "diamond": (1,),
    "rocksalt": (1, 1),
    "zincblende": (1, 1),
    "wurtzite": (1, 1),
    "cscl": (1, 1),
    "perovskite": (1, 1, 3),
    "rutile": (1, 2),
    "fluorite": (1, 2),
    "spinel": (1, 2, 4),
}

#: prototype name -> ase.build.bulk crystalstructure keyword.
_ASE_CRYSTAL: dict[str, str] = {
    "fcc": "fcc",
    "bcc": "bcc",
    "hcp": "hcp",
    "diamond": "diamond",
    "rocksalt": "rocksalt",
    "zincblende": "zincblende",
    "wurtzite": "wurtzite",
    "cscl": "cesiumchloride",
}

#: Prototypes where ``cubic=True`` gives the conventional cell (so the
#: lattice constant ``a`` has its textbook meaning). hcp/wurtzite are already
#: conventional (hexagonal) in ASE.
_ASE_CONVENTIONAL: frozenset[str] = frozenset(
    {"fcc", "bcc", "diamond", "rocksalt", "zincblende", "cscl"}
)

#: Plain-English molecule names mapped to ASE g2 database keys.
MOLECULE_ALIASES: dict[str, str] = {
    "water": "H2O",
    "ammonia": "NH3",
    "methane": "CH4",
    "ethane": "C2H6",
    "ethene": "C2H4",
    "ethylene": "C2H4",
    "ethyne": "C2H2",
    "acetylene": "C2H2",
    "carbon dioxide": "CO2",
    "carbon monoxide": "CO",
    "hydrogen peroxide": "H2O2",
    "methanol": "CH3OH",
    "benzene": "C6H6",
}

#: Molecules named in the unknown-molecule error message (a helpful subset
#: of ASE's g2 database).
_MOLECULE_EXAMPLES: tuple[str, ...] = (
    "H2O",
    "CO2",
    "NH3",
    "CH4",
    "O2",
    "N2",
    "H2",
    "C6H6",
    "CH3OH",
)


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _coerce_source(source: Union[Source, dict[str, Any]]) -> Source:
    """Accept a validated ``Source`` or a raw dict (validated on the spot)."""
    if isinstance(source, Source):
        return source
    if isinstance(source, dict):
        return Source(**source)
    raise TypeError(
        f"source must be a Source model or dict, got {type(source).__name__}"
    )


def _ase_to_structure(atoms: Atoms) -> Structure:
    """Convert ASE ``Atoms`` to a pymatgen ``Structure`` manually.

    Species, cartesian positions and the full 3x3 cell are copied verbatim;
    a degenerate (zero-volume) cell is rejected loudly rather than producing
    an unusable structure downstream.
    """
    cell = np.asarray(atoms.cell, dtype=float)
    if cell.shape != (3, 3):
        raise ValueError("ASE Atoms has no complete 3x3 cell")
    lattice = Lattice(cell)
    if lattice.volume <= 0:
        raise ValueError(
            "ASE Atoms has a degenerate cell "
            f"(volume={lattice.volume:.3f} Å³); cannot build a Structure"
        )
    species = atoms.get_chemical_symbols()
    positions = atoms.get_positions()
    if not species:
        raise ValueError("ASE Atoms is empty; cannot build a Structure")
    return Structure(lattice, species, positions, coords_are_cartesian=True)


def _resolve_lattice(
    name: str, symbols: tuple[str, ...], a_user: Optional[float]
) -> tuple[float, Optional[float]]:
    """Return ``(a, c)`` in Å for a prototype given the user's lattice constant.

    ``c`` is ``None`` for cubic prototypes. When the user supplies ``a`` for a
    hexagonal/tetragonal prototype, ``c`` is scaled proportionally
    (hcp/wurtzite: ``c = 1.633 a``; rutile: ``c = 0.644 a``).

    When ``a`` is not supplied it is *estimated* from tabulated data — never
    defaulted to an arbitrary number:

    * elemental prototypes — ASE ``reference_states`` ground-state ``a``
      (Si diamond -> 5.43 Å, Cu fcc -> 3.61 Å, ...), falling back to a
      covalent-radius estimate when the element's ASE reference has a
      different symmetry;
    * ionic prototypes (rocksalt, cscl, fluorite, perovskite, rutile, spinel)
      — Shannon ionic radii of the bonded pair at charge-neutral oxidation
      states, converted to ``a`` through the prototype's geometry;
    * covalent prototypes (zincblende, wurtzite) — covalent radii of the A-B
      pair, likewise converted.

    The geometry conversion is measured, not assumed: the prototype is built
    once with ``a = 1`` and its bonded-pair min-image distance recorded, so
    ``a = d_target / d_probe`` by construction (:func:`_nn_distance_factor`).
    """
    if a_user is not None and a_user <= 0:
        raise ValueError(f"lattice_constant_ang must be positive, got {a_user}")
    if a_user is not None:
        a = a_user
        c = a * _C_OVER_A[name] if name in _C_OVER_A else None
        return a, c
    if name in _ELEMENTAL_PROTOTYPES:
        a, c = _estimate_elemental_lattice(name, symbols[0])
    else:
        a, c = _estimate_compound_lattice(name, symbols)
    if not np.isfinite(a) or a <= 0:
        raise ValueError(
            f"lattice-constant estimation for the {name} prototype produced a "
            f"non-physical a={a!r} Å"
        )
    if c is not None and (not np.isfinite(c) or c <= 0):
        raise ValueError(
            f"lattice-constant estimation for the {name} prototype produced a "
            f"non-physical c={c!r} Å"
        )
    return a, c


# --- lattice-constant estimation (tabulated radii / ASE reference data) -----------------


def _min_pair_distance(structure: Structure, sym1: str, sym2: str) -> float:
    """Min-image distance between the ``sym1`` and ``sym2`` sublattices.

    For ``sym1 == sym2`` the diagonal (an atom to itself) is excluded; at
    least two sites of that element must exist.
    """
    idx1 = [i for i, site in enumerate(structure) if site.specie.symbol == sym1]
    if sym1 == sym2:
        if len(idx1) < 2:
            raise ValueError(
                f"cannot measure the {sym1}-{sym2} distance: fewer than two "
                f"{sym1} sites in the probe structure"
            )
        dist = structure.distance_matrix[np.ix_(idx1, idx1)].copy()
        np.fill_diagonal(dist, np.inf)
        return float(dist.min())
    idx2 = [i for i, site in enumerate(structure) if site.specie.symbol == sym2]
    dist = structure.lattice.get_all_distances(
        structure.frac_coords[idx1], structure.frac_coords[idx2]
    )
    return float(dist.min())


def _bond_pair_symbols(name: str, symbols: tuple[str, ...]) -> tuple[str, str]:
    """The element symbols of the prototype's bonded pair, in role order."""
    if name in _ELEMENTAL_PROTOTYPES:
        return symbols[0], symbols[0]
    roles = _IONIC_SPEC[name][0] if name in _IONIC_SPEC else _COVALENT_SPEC[name]
    role_of = dict(zip(_REQUIRED_ROLES[name], symbols, strict=True))
    return role_of[roles[0]], role_of[roles[1]]


def _nn_distance_factor(name: str, symbols: tuple[str, ...]) -> float:
    """Bonded-pair min-image distance of the prototype built with ``a = 1``.

    This is the pure-geometry factor converting a nearest-neighbor distance
    into a lattice constant: building again with a real ``a`` scales every
    distance by ``a``, so ``a = d_target / d_probe``. Measuring it from the
    actual builder output keeps the conversion exact for every prototype —
    including the non-obvious ones (rutile 0.4240, wurtzite 0.6124,
    spinel B-X 0.2375). The value is cached per prototype: it depends only
    on the geometry, never on the elements.
    """
    cached = _NN_FACTOR_CACHE.get(name)
    if cached is not None:
        return cached
    probe_c = _C_OVER_A.get(name)
    if name in _ASE_CRYSTAL:
        probe = _build_ase_prototype(name, symbols, 1.0, probe_c)
    else:
        probe = _build_spacegroup_prototype(name, symbols, 1.0, probe_c)
    bond1, bond2 = _bond_pair_symbols(name, symbols)
    factor = _min_pair_distance(probe, bond1, bond2)
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError(
            f"could not measure the bonded-pair distance of the {name} "
            f"prototype built with a=1 (got {factor!r}); cannot estimate a "
            "lattice constant from radii"
        )
    _NN_FACTOR_CACHE[name] = factor
    return factor


def _ase_reference_lattice(
    name: str, symbol: str
) -> tuple[Optional[float], Optional[float]]:
    """``(a, c)`` from ASE's ``reference_states`` for an elemental prototype.

    The entry is only used when its reported ground-state symmetry matches the
    requested prototype (fcc carbon must not inherit the diamond reference).
    hcp entries report ``c/a`` rather than ``c``; both shapes are handled.
    Returns ``(None, None)`` when no matching reference exists.
    """
    entry = _ASE_REFERENCE_STATES[Element(symbol).Z]
    if not entry or entry.get("symmetry") != _ASE_REFERENCE_SYMMETRY[name]:
        return None, None
    a = entry.get("a")
    if not a:
        return None, None
    c = entry.get("c")
    if c is None and entry.get("c/a") is not None:
        c = a * entry["c/a"]
    return float(a), (float(c) if c is not None else None)


def _neutral_charge_assignment(
    name: str, symbols: tuple[str, ...]
) -> Optional[dict[str, int]]:
    """Charge-neutral oxidation states for an ionic prototype, or ``None``.

    Candidates per role are the tabulated ionic-radii oxidation states of the
    right sign (positive for cation roles, negative for anion roles); the
    search enumerates them in ascending order and returns the first
    combination satisfying the prototype's stoichiometry
    (e.g. rutile: ``q_A + 2 q_X = 0`` -> Ti(+4), O(-2)). ``None`` when any
    role lacks candidates of the right sign or no combination is neutral.
    """
    _bond_roles, coefficients, cation_roles = _IONIC_SPEC[name]
    roles = _REQUIRED_ROLES[name]
    candidates: dict[str, list[int]] = {}
    for role, symbol in zip(roles, symbols, strict=True):
        sign = 1 if role in cation_roles else -1
        states = sorted(
            state for state in Element(symbol).ionic_radii if state * sign > 0
        )
        if not states:
            return None
        candidates[role] = states
    for combo in itertools.product(*(candidates[role] for role in roles)):
        if (
            sum(
                coeff * state
                for coeff, state in zip(coefficients, combo, strict=True)
            )
            == 0
        ):
            return dict(zip(roles, combo, strict=True))
    return None


def _ionic_radius_for_sign(symbol: str, sign: int) -> Optional[float]:
    """Ionic radius at the smallest-magnitude oxidation state of the right
    sign, or ``None`` when the element has no such tabulated state."""
    states = sorted(
        (state for state in Element(symbol).ionic_radii if state * sign > 0),
        key=abs,
    )
    if not states:
        return None
    return float(Species(symbol, states[0]).ionic_radius)


def _bond_length_target(
    name: str, symbols: tuple[str, ...]
) -> tuple[float, str]:
    """Target bonded-pair distance (Å) from tabulated radii.

    Ionic prototypes first try Shannon radii at charge-neutral oxidation
    states (rocksalt NaCl -> 1.16 + 1.67 = 2.83 Å, giving a = 5.66 vs the
    5.64 Å experiment). When no neutral assignment exists the bonded pair
    falls back to sign-appropriate ionic radii, then to covalent radii.
    Covalent prototypes use covalent radii throughout. Returns
    ``(distance, human-readable source)``; the source is logged, and a
    missing table for every fallback raises ``ValueError`` asking for
    ``lattice_constant_ang`` instead of guessing.
    """
    roles = _REQUIRED_ROLES[name]
    role_of = dict(zip(roles, symbols, strict=True))
    if name in _IONIC_SPEC:
        bond_roles, _coefficients, cation_roles = _IONIC_SPEC[name]
        assignment = _neutral_charge_assignment(name, symbols)
        if assignment is not None:
            radii = {
                role: float(Species(role_of[role], state).ionic_radius)
                for role, state in assignment.items()
            }
            charges = ", ".join(
                f"{role_of[role]}{state:+d}"
                for role, state in sorted(assignment.items())
            )
            distance = radii[bond_roles[0]] + radii[bond_roles[1]]
            return distance, f"ionic radii ({charges})"
        log.warning(
            "no charge-neutral oxidation states found for the %s prototype "
            "of %s; falling back to sign-appropriate ionic/covalent radii",
            name,
            "-".join(symbols),
        )
        radii: list[float] = []
        complete = True
        for role in bond_roles:
            symbol = role_of[role]
            sign = 1 if role in cation_roles else -1
            radius = _ionic_radius_for_sign(symbol, sign)
            if radius is None and symbol in _COVALENT_RADII:
                radius = _COVALENT_RADII[symbol]
            if radius is None:
                complete = False
                break
            radii.append(radius)
        if complete:
            return sum(radii), "ionic/covalent radii (no neutral charge assignment)"
    # Covalent prototypes, and the last-resort fallback for ionic ones.
    bond_roles = (
        _COVALENT_SPEC[name] if name in _COVALENT_SPEC else _IONIC_SPEC[name][0]
    )
    radii = [_COVALENT_RADII.get(role_of[role]) for role in bond_roles]
    missing = [
        role_of[role]
        for role, radius in zip(bond_roles, radii, strict=True)
        if radius is None
    ]
    if missing:
        raise ValueError(
            f"cannot estimate a lattice constant for the {name} prototype of "
            f"{'-'.join(symbols)}: no tabulated (ionic or covalent) radius for "
            f"{missing}; pass source.lattice_constant_ang"
        )
    return sum(radii), "covalent radii"


def _estimate_elemental_lattice(
    name: str, symbol: str
) -> tuple[float, Optional[float]]:
    """Estimate ``(a, c)`` for an elemental prototype (role ``A`` only)."""
    a, c = _ase_reference_lattice(name, symbol)
    if a is not None:
        return a, c
    radius = _COVALENT_RADII.get(symbol)
    if radius is None:
        raise ValueError(
            f"cannot estimate a lattice constant for {symbol} ({name}): it has "
            "no ASE reference state of this symmetry and no tabulated "
            "covalent radius; pass source.lattice_constant_ang"
        )
    # Nearest-neighbour distance ~ 2 * covalent radius, converted per geometry.
    factor = _nn_distance_factor(name, (symbol,))
    a = (2.0 * radius) / factor
    c = a * _C_OVER_A[name] if name in _C_OVER_A else None
    log.info(
        "estimated %s %s a=%.3f Å from the covalent radius "
        "(no matching ASE reference state)",
        name,
        symbol,
        a,
    )
    return a, c


def _estimate_compound_lattice(
    name: str, symbols: tuple[str, ...]
) -> tuple[float, Optional[float]]:
    """Estimate ``(a, c)`` for a compound prototype from tabulated radii."""
    distance, source = _bond_length_target(name, symbols)
    factor = _nn_distance_factor(name, symbols)
    a = distance / factor
    c = a * _C_OVER_A[name] if name in _C_OVER_A else None
    log.info(
        "estimated %s %s a=%.3f Å%s from %s (bond length %.3f Å / geometry "
        "factor %.4f)",
        name,
        "-".join(symbols),
        a,
        f", c={c:.3f} Å" if c is not None else "",
        source,
        distance,
        factor,
    )
    return a, c


def _resolve_elements(name: str, elements: Optional[dict[str, str]]) -> tuple[str, ...]:
    """Return the element symbols in role order, validating the role set.

    Raises ``ValueError`` listing the required roles when the intent supplied
    the wrong ones, and when any two roles carry the same element.
    """
    required = _REQUIRED_ROLES[name]
    supplied = elements or {}
    missing = [r for r in required if r not in supplied]
    extra = [r for r in sorted(supplied) if r not in required]
    if missing or extra:
        raise ValueError(
            f"prototype {name!r} requires elements_for_prototype roles "
            f"{list(required)} (got {sorted(supplied)}); "
            + (f"missing {missing}; " if missing else "")
            + (f"unexpected {extra}" if extra else "")
        )
    symbols = tuple(supplied[r] for r in required)
    if len(set(symbols)) != len(symbols):
        raise ValueError(
            f"prototype {name!r} roles {list(required)} must map to distinct "
            f"elements (got {dict(zip(required, symbols))})"
        )
    return symbols


def _check_stoichiometry(name: str, structure: Structure, symbols: tuple[str, ...]) -> None:
    """Fail loudly if the built composition ratio is wrong for the prototype.

    Guard against surprises in ASE / ``from_spacegroup`` output: ratios are
    normalised by the rarest species and compared with :data:`_EXPECTED_RATIO`.
    """
    expected = _EXPECTED_RATIO[name]
    counts = [structure.composition[s] for s in symbols]
    if any(c == 0 for c in counts):
        raise ValueError(
            f"prototype {name!r} build is missing an element: "
            f"{structure.composition}"
        )
    rarest = min(counts)
    ratios = tuple(c / rarest for c in counts)
    if not all(abs(r - e) < 1e-6 for r, e in zip(ratios, expected)):
        raise ValueError(
            f"prototype {name!r} produced the wrong stoichiometry: "
            f"ratio {ratios} in role order {_REQUIRED_ROLES[name]}, "
            f"expected {expected}"
        )


# --------------------------------------------------------------------------------------
# Prototype builders
# --------------------------------------------------------------------------------------


def _build_ase_prototype(
    name: str, symbols: tuple[str, ...], a: float, c: Optional[float]
) -> Structure:
    """Build one of the eight ASE-backed prototypes.

    ``cubic=True`` is requested for the cubic prototypes so the conventional
    cell is returned (fcc: 4 atoms, bcc: 2, diamond: 8, rocksalt: 8,
    zincblende: 8, cscl: 2) and ``a`` keeps its textbook meaning. hcp (2
    atoms) and wurtzite (4 atoms) are already conventional hexagonal cells.

    Element assignment: ``ase.build.bulk`` assigns the parsed formula's
    symbols to the basis sites in order, so the first symbol (role ``A``)
    lands on the origin site. Concatenated canonical symbols are unambiguous
    (two-letter symbols always have a lowercase second letter, so ``"SN"``
    can only be S + N, never Sn), and the stoichiometry check below would
    catch any remaining surprise anyway.
    """
    kwargs: dict[str, Any] = {"a": a}
    if c is not None:
        kwargs["c"] = c
    if name in _ASE_CONVENTIONAL:
        kwargs["cubic"] = True
    atoms = ase_bulk("".join(symbols), _ASE_CRYSTAL[name], **kwargs)
    structure = _ase_to_structure(atoms)
    _check_stoichiometry(name, structure, symbols)
    return structure


def _build_spacegroup_prototype(
    name: str, symbols: tuple[str, ...], a: float, c: Optional[float]
) -> Structure:
    """Build perovskite / rutile / fluorite / spinel from spacegroups.

    Wyckoff positions (conventional cells):

    * perovskite — Pm-3m (221): A 1a (0,0,0), B 1b (½,½,½), X 3c (½,½,0)
    * rutile — P4_2/mnm (136): A 2a (0,0,0), X 4f (0.305, 0.305, 0)
    * fluorite — Fm-3m (225): A 4a (0,0,0), X 8c (¼,¼,¼)
    * spinel — Fd-3m (227), pymatgen's origin choice 1: A 8a (0,0,0),
      B 16d (⅝,⅝,⅝), X 32e (0.3882, 0.3882, 0.3882)
    """
    if name == "perovskite":
        site_a, site_b, site_x = symbols
        structure = Structure.from_spacegroup(
            "Pm-3m",
            Lattice.cubic(a),
            [site_a, site_b, site_x],
            [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, 0.5, 0.0]],
        )
    elif name == "rutile":
        site_a, site_x = symbols
        structure = Structure.from_spacegroup(
            "P4_2/mnm",
            Lattice.tetragonal(a, c if c is not None else a * _C_OVER_A["rutile"]),
            [site_a, site_x],
            [[0.0, 0.0, 0.0], [0.305, 0.305, 0.0]],
        )
    elif name == "fluorite":
        site_a, site_x = symbols
        structure = Structure.from_spacegroup(
            "Fm-3m",
            Lattice.cubic(a),
            [site_a, site_x],
            [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        )
    elif name == "spinel":
        site_a, site_b, site_x = symbols
        structure = Structure.from_spacegroup(
            "Fd-3m",
            Lattice.cubic(a),
            [site_a, site_b, site_x],
            [[0.0, 0.0, 0.0], [0.625, 0.625, 0.625], [0.3882, 0.3882, 0.3882]],
        )
    else:  # pragma: no cover - guarded by build_prototype
        raise ValueError(f"unknown spacegroup prototype {name!r}")
    _check_stoichiometry(name, structure, symbols)
    return structure


def build_prototype(source: Union[Source, dict[str, Any]]) -> Structure:
    """Build a crystal prototype described by a validated ``Source``.

    ``source`` may be a :class:`app.intent.Source` model or an equivalent
    dict (validated on the spot, which also normalises the prototype name in
    ``value`` and the element symbols in ``elements_for_prototype``).
    Returns a conventional-cell pymatgen ``Structure``; no network access.
    """
    src = _coerce_source(source)
    if src.kind != "prototype":
        raise ValueError(
            f"build_prototype needs source.kind='prototype', got {src.kind!r}"
        )
    name = src.value
    if name not in KNOWN_PROTOTYPES:
        raise ValueError(
            f"unknown prototype {name!r}; known prototypes are "
            f"{sorted(KNOWN_PROTOTYPES)}"
        )
    symbols = _resolve_elements(name, src.elements_for_prototype)
    a, c = _resolve_lattice(name, symbols, src.lattice_constant_ang)
    if name in _ASE_CRYSTAL:
        structure = _build_ase_prototype(name, symbols, a, c)
    else:
        structure = _build_spacegroup_prototype(name, symbols, a, c)
    if structure.volume <= 0 or structure.num_sites == 0:
        raise ValueError(
            f"prototype {name!r} produced a degenerate structure "
            f"({structure.num_sites} sites, volume {structure.volume:.3f} Å³)"
        )
    log.info(
        "built prototype %s (%s, a=%.3f%s): %s, %d sites",
        name,
        "-".join(symbols),
        a,
        f", c={c:.3f}" if c is not None else "",
        structure.composition.reduced_formula,
        structure.num_sites,
    )
    return structure


# --------------------------------------------------------------------------------------
# Molecules
# --------------------------------------------------------------------------------------


def _lookup_molecule(value: str) -> Atoms:
    """Return ASE ``Atoms`` for a molecule name or raise ``ValueError``.

    Tries the name as given, then known plain-English aliases, then the
    uppercased form (so ``"h2o"`` finds the g2 key ``"H2O"``).
    """
    name = value.strip()
    candidates: list[str] = []
    alias = MOLECULE_ALIASES.get(name.lower())
    if alias:
        candidates.append(alias)
    candidates.extend([name, name.upper()])
    for candidate in candidates:
        try:
            return ase_molecule(candidate)
        except KeyError:
            continue
    raise ValueError(
        f"unknown molecule {value!r}; ASE's molecule database has e.g. "
        f"{list(_MOLECULE_EXAMPLES)} (chemical formulas like 'H2O' work)"
    )


def build_molecule(
    value: str, padding_ang: float = MOLECULE_PADDING_ANG
) -> Structure:
    """Build an isolated molecule centered in a cubic box.

    The box edge is the molecule's largest spatial extent plus
    ``2 * padding_ang`` (default 10 Å on each side), so periodic images can
    never interact. ``value`` is a molecule name or formula (``"H2O"``).
    """
    if padding_ang <= 0:
        raise ValueError(f"padding_ang must be positive, got {padding_ang}")
    atoms = _lookup_molecule(value)
    positions = np.asarray(atoms.get_positions(), dtype=float)
    extent = positions.max(axis=0) - positions.min(axis=0)
    length = float(extent.max()) + 2.0 * padding_ang
    center = positions.min(axis=0) + extent / 2.0
    centered = positions - center + length / 2.0
    structure = Structure(
        Lattice.cubic(length),
        atoms.get_chemical_symbols(),
        centered,
        coords_are_cartesian=True,
    )
    if structure.num_sites == 0 or structure.volume <= 0:
        raise ValueError(f"molecule {value!r} produced a degenerate structure")
    log.info(
        "built molecule %s: %d atoms in a %.3f Å cubic box",
        value,
        structure.num_sites,
        length,
    )
    return structure


# --------------------------------------------------------------------------------------
# 2D materials
# --------------------------------------------------------------------------------------


def build_2d(name: str, vacuum_ang: float = VACUUM_2D_ANG) -> Structure:
    """Build a monolayer with at least ``vacuum_ang`` (default 15 Å) along c.

    Supported names (case/spacing insensitive): ``graphene``, ``MoS2``,
    ``hBN`` (also ``BN``). Graphene/hBN are built with :func:`ase.build.graphene`
    (a=2.46 / 2.504 Å), MoS2 with :func:`ase.build.mx2` (2H, a=3.18 Å,
    thickness 3.19 Å). The empty gap along c — cell height minus the layer
    thickness — is verified to be at least ``vacuum_ang`` before returning.
    """
    if vacuum_ang <= 0:
        raise ValueError(f"vacuum_ang must be positive, got {vacuum_ang}")
    key = "".join(name.lower().split()).replace("_", "").replace("-", "")
    # ASE's `vacuum` argument is the gap on *each* side along c.
    half_gap = vacuum_ang / 2.0
    if key == "graphene":
        atoms = ase_graphene(a=2.46, vacuum=half_gap)
    elif key == "mos2":
        atoms = ase_mx2(
            formula="MoS2", kind="2H", a=3.18, thickness=3.19, vacuum=half_gap
        )
    elif key in ("hbn", "bn", "hexagonalboronnitride"):
        atoms = ase_graphene(formula="BN", a=2.504, vacuum=half_gap)
    else:
        raise ValueError(
            f"unknown 2D material {name!r}; supported: graphene, MoS2, hBN"
        )
    structure = _ase_to_structure(atoms)
    # Verify the vacuum promise: empty gap along c >= vacuum_ang.
    z = np.asarray([site.coords[2] for site in structure], dtype=float)
    if z.size:
        thickness = float(z.max() - z.min())
        gap = structure.lattice.c - thickness
        if gap < vacuum_ang - 1e-6:
            raise ValueError(
                f"2D material {name!r} vacuum check failed: gap along c is "
                f"{gap:.3f} Å < requested {vacuum_ang:.3f} Å"
            )
    log.info(
        "built 2D %s: %s, %d sites, c=%.3f Å",
        name,
        structure.composition.reduced_formula,
        structure.num_sites,
        structure.lattice.c,
    )
    return structure


__all__ = [
    "MOLECULE_ALIASES",
    "MOLECULE_PADDING_ANG",
    "VACUUM_2D_ANG",
    "build_2d",
    "build_molecule",
    "build_prototype",
]
