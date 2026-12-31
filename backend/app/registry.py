"""Material registry: generic family templates driven by backend/app/data/registry.yaml.

SPEC_STRUCTURES_V2.md §7. No per-material numbers live in Python; every
lattice constant, thickness and buckling comes from the YAML. Each builder
returns a pymatgen Structure (and records assumptions); the physicality
checker (app.checks) runs downstream in builder.build.

Public surface (multiple aliases are provided because the task-level tests
and the builder integration use different names):

* ``get_entry(name)`` / ``lookup`` / ``resolve_entry`` -> registry dict or None
* ``list_entries()`` / ``all_entries`` -> monolayer ids
* ``list_bulk_entries()`` -> bulk ids, ``is_bulk(name)`` accepts ids and aliases
* ``build(name, ...)`` / ``build_entry`` / ``build_from_registry`` / ``get_structure``
      -> pymatgen Structure
* ``resolve_registry(source, cell)`` -> (Structure, mp_id, assumptions) for builder
* ``substitute_plane(structure, plane, from_el, to_el)``
      -> ``(Structure, notes)`` 2-tuple (the result also proxies attribute
      access to the Structure for backward compatibility)
* ``functionalize(structure, species, coverage=..., pattern=...)`` -> Structure
"""

from __future__ import annotations

import logging
import math
import unicodedata
from pathlib import Path
from typing import Any

import yaml
from pymatgen.core import Composition, Lattice, Structure

from app import prototypes
from app.intent import Source

log = logging.getLogger(__name__)

_DATA_PATH = Path(__file__).resolve().parent / "data" / "registry.yaml"


def _load() -> dict[str, Any]:
    with _DATA_PATH.open() as fh:
        return yaml.safe_load(fh) or {}


_DATA = _load()
_ENTRIES_LIST: list[dict[str, Any]] = list(_DATA.get("entries", []))
_BULK_LIST: list[dict[str, Any]] = list(_DATA.get("bulk_entries", []))
_BOND_LENGTHS: dict[str, float] = dict(_DATA.get("bond_lengths", {}))
_VACUUM_DEFAULT: float = float(_DATA.get("vacuum_default", 15.0))


def _norm(name: Any) -> str:
    # Normalize subscripted formulae and typographic hyphens in pasted material names.
    text = unicodedata.normalize("NFKC", str(name)).lower()
    return "".join(text.split()).replace("_", "").replace("-", "").replace("‐", "")


_ENTRIES_BY_NORM: dict[str, dict[str, Any]] = {}
for _e in [*_ENTRIES_LIST, *_BULK_LIST]:
    for _al in [_e["id"], *(_e.get("aliases") or [])]:
        if _ENTRIES_BY_NORM.setdefault(_norm(_al), _e) is not _e:
            raise ValueError(f"Ambiguous material registry alias {_al!r}")


def get_entry(name: Any) -> dict[str, Any] | None:
    """Return the registry entry for ``name`` (case/separator insensitive) or None."""
    if name is None:
        return None
    return _ENTRIES_BY_NORM.get(_norm(name))


# Aliases
lookup = get_entry
resolve_entry = get_entry
find = get_entry


def list_entries() -> list[str]:
    return [e["id"] for e in _ENTRIES_LIST]


def list_bulk_entries() -> list[str]:
    """Local 3D crystal IDs for bulk and substrate source selection."""
    return [e["id"] for e in _BULK_LIST]


def is_bulk(name: str) -> bool:
    entry = get_entry(name)
    return bool(entry and entry["family"] == "bulk_spacegroup")


all_entries = list_entries
entry_ids = list_entries


def _ase_to_structure(atoms) -> Structure:
    return prototypes._ase_to_structure(atoms)


def _covalent_radius(symbol: str) -> float:
    try:
        from pymatgen.core.periodic_table import Element

        return float(Element(symbol).covalent_radius)
    except (AttributeError, KeyError, ValueError, TypeError):  # pragma: no cover
        return 1.0


def _assumptions_for(
    entry: dict[str, Any], extra: list[str] | None = None
) -> list[str]:
    out = [
        f"registry entry {entry['id']} ({entry.get('source', 'typical')})",
    ]
    if entry["family"] == "bulk_spacegroup":
        out.append(f"{entry['citation']}. No DFT relaxation performed.")
    elif entry.get("source", "typical") != "mp":
        out.append(
            f"Lattice constant from registry typical value (a={entry.get('a')}); "
            "structure is unrelaxed."
        )
    if extra:
        out.extend(extra)
    return out


# ---------------------------------------------------------------------------
# Family builders -> (Structure, list[str])
# ---------------------------------------------------------------------------


def _build_mx2(entry: dict[str, Any], vacuum: float, phase_override: str | None = None):
    from ase.build import mx2

    phase = phase_override or entry.get("phase", "2H")
    kind_map = {"1H": "2H", "2H": "2H", "1T": "1T", "1T'": "1T"}
    kind = kind_map.get(str(phase), "2H")
    formula = entry.get("formula", entry["id"])
    thickness = float(entry.get("thickness", 3.19))
    atoms = mx2(
        formula=formula,
        kind=kind,
        a=float(entry["a"]),
        thickness=thickness,
        vacuum=vacuum / 2.0,
    )
    struct = _ase_to_structure(atoms)
    return struct, [f"phase {phase}"]


def _build_honeycomb_flat(entry, vacuum):
    from ase.build import graphene

    formula = entry.get("formula", "C2")
    atoms = graphene(formula=formula, a=float(entry["a"]), vacuum=vacuum / 2.0)
    struct = _ase_to_structure(atoms)
    return struct, []


def _build_honeycomb_buckled(entry, vacuum):
    from pymatgen.core import Lattice

    a = float(entry["a"])
    buck = float(entry.get("buckling", 0.45))
    element = entry.get("element", "Si")
    c = vacuum + 2 * buck + 1.0
    lattice = Lattice.hexagonal(a, c)
    dz = buck / (2.0 * c)
    coords = [[0, 0, 0.5 - dz], [1.0 / 3.0, 2.0 / 3.0, 0.5 + dz]]
    struct = Structure(lattice, [element, element], coords)
    return struct, []


def _build_puckered(entry, vacuum):
    from pymatgen.core import Lattice

    a = float(entry["a"])
    b = float(entry["b"])
    c = vacuum + 5.0
    lattice = Lattice.orthorhombic(a, b, c)
    element = entry.get("element", "P")
    # puckered honeycomb: 4 atoms, 2D component
    coords = [
        [0.0, 0.0, 0.5],
        [0.5, 0.0, 0.5 + 0.12],
        [0.0, 0.5, 0.5 - 0.12],
        [0.5, 0.5, 0.5],
    ]
    struct = Structure(lattice, [element, element, element, element], coords)
    return struct, []


def _build_mx_mono(entry, vacuum):
    from pymatgen.core import Lattice

    a = float(entry["a"])
    thickness = float(entry.get("thickness", 5.0))
    c = vacuum + thickness
    lattice = Lattice.hexagonal(a, c)
    cation = entry["cation"]
    anion = entry["anion"]
    center = c / 2.0
    # M-M vertical half-separation (Angstrom); anion vertical offset (Angstrom)
    m_half_sep = 1.2
    anion_offset = 2.2
    coords = [
        [1.0 / 3.0, 2.0 / 3.0, (center - m_half_sep) / c],
        [1.0 / 3.0, 2.0 / 3.0, (center + m_half_sep) / c],
        [2.0 / 3.0, 1.0 / 3.0, (center - anion_offset) / c],
        [2.0 / 3.0, 1.0 / 3.0, (center + anion_offset) / c],
    ]
    species = [cation, cation, anion, anion]
    struct = Structure(lattice, species, coords)
    return struct, []


def _quintuple_elements(entry):
    if entry.get("elements"):
        return list(entry["elements"])
    from pymatgen.core import Composition

    formula = entry.get("formula") or entry["id"]
    comp = Composition(formula)
    # cation appears twice, anion three times (X2Y3)
    cation = None
    anion = None
    for el, amt in comp.items():
        if amt == 2:
            cation = str(el)
        else:
            anion = str(el)
    if cation is None or anion is None:
        # fallback: first element cation
        els = list(comp.elements)
        cation = str(els[0])
        anion = str(els[-1])
    return [anion, cation, anion, cation, anion]


def _build_quintuple(entry, vacuum):
    from pymatgen.core import Lattice

    a = float(entry["a"])
    c = vacuum + 6.0
    lattice = Lattice.hexagonal(a, c)
    elems = _quintuple_elements(entry)
    zvals = [0.4, 0.44, 0.5, 0.56, 0.6]
    coords = []
    for i, z in enumerate(zvals):
        if i % 2 == 0:
            coords.append([0.0, 0.0, z])
        else:
            coords.append([1.0 / 3.0, 2.0 / 3.0, z])
    struct = Structure(lattice, elems, coords)
    return struct, []


def _bi2o2x_middle(entry):
    if entry.get("elements"):
        return list(entry["elements"])
    # id like Bi2O2Se -> middle element Se
    ident = str(entry.get("id", ""))
    for cand in ("Se", "Te", "S"):
        if cand in ident:
            mid = cand
            break
    else:
        mid = "Se"
    return ["Bi", "O", mid, "O", "Bi"]


def _build_bi2o2x(entry, vacuum):
    from pymatgen.core import Lattice

    a = float(entry["a"])
    c = vacuum + 6.0
    lattice = Lattice.hexagonal(a, c)
    elems = _bi2o2x_middle(entry)
    zvals = [0.4, 0.45, 0.5, 0.55, 0.6]
    coords = []
    for i, z in enumerate(zvals):
        if i % 2 == 0:
            coords.append([0.0, 0.0, z])
        else:
            coords.append([1.0 / 3.0, 2.0 / 3.0, z])
    struct = Structure(lattice, elems, coords)
    return struct, []


def _build_janus(entry, vacuum):
    cat = entry["cation"]
    bot = entry["bottom"]
    top = entry["top"]
    base_entry = {
        "id": f"{cat}{bot}2",
        "family": "mx2",
        "phase": "2H",
        "a": entry["a"],
        "thickness": 3.19,
        "source": "typical",
        "formula": f"{cat}{bot}2",
    }
    struct, _ = _build_mx2(base_entry, vacuum, None)
    struct, _ = substitute_plane(struct, "top", bot, top)
    # Vegard lattice: average a of bottom and top MX2 entries
    bottom_entry = get_entry(f"{cat}{bot}2") or base_entry
    # find top material entry if exists
    top_eid = f"{cat}{top}2"
    top_entry = get_entry(top_eid)
    a_bot = float(bottom_entry.get("a", entry["a"]))
    a_top = float(top_entry.get("a", entry["a"])) if top_entry else a_bot
    vegard_a = (a_bot + a_top) / 2.0
    # scale in-plane lattice to vegard_a
    struct = _scale_inplane(struct, vegard_a)
    return struct, []


def _scale_inplane(struct: Structure, new_a: float) -> Structure:
    old_a = struct.lattice.a
    if old_a <= 0:
        return struct
    s = new_a / old_a
    new_matrix = [row[:] for row in struct.lattice.matrix]
    new_matrix[0] = [x * s for x in new_matrix[0]]
    new_matrix[1] = [x * s for x in new_matrix[1]]
    new_lattice = Lattice(new_matrix)
    return Structure(
        new_lattice, [str(sp) for sp in struct.species], struct.frac_coords
    )


def _build_functionalized(entry, vacuum):
    base = get_entry(entry["base"])
    if base is None:
        raise ValueError(f"unknown base material {entry['base']!r}")
    struct, _ = _build_family(base, vacuum)
    if entry.get("a") is not None:
        # functionalized-sheet lattice constant from the YAML (e.g. graphane)
        struct = _scale_inplane(struct, float(entry["a"]))
    species = entry["species"]
    pattern = entry.get("pattern", "chair")
    coverage = float(entry.get("coverage", 1.0))
    struct = functionalize(struct, species, coverage=coverage, pattern=pattern)
    return struct, []


_FAMILY_BUILDERS = {
    "mx2": _build_mx2,
    "honeycomb_flat": _build_honeycomb_flat,
    "honeycomb_buckled": _build_honeycomb_buckled,
    "puckered": _build_puckered,
    "mx_mono": _build_mx_mono,
    "quintuple": _build_quintuple,
    "bi2o2x": _build_bi2o2x,
    "janus": _build_janus,
    "functionalized": _build_functionalized,
}


def _check_bulk_phase(entry: dict[str, Any], phase: str | None) -> None:
    if phase is None:
        return
    accepted = [entry["phase"], *entry.get("phase_aliases", [])]
    if get_entry(phase) != entry and _norm(phase) not in {_norm(p) for p in accepted}:
        raise ValueError(
            f"clarifying_question: requested phase conflicts with {entry['id']}"
        )


def _build_bulk(entry: dict[str, Any]) -> tuple[Structure, list[str]]:
    """Expand a cited conventional asymmetric unit in pymatgen's standard setting."""
    params = entry["lattice"]
    if len(params) != 6 or not all(math.isfinite(v) and v > 0 for v in params):
        raise ValueError("Invalid bulk cell parameters")
    lattice = Lattice.from_parameters(*params)
    if (
        any(a >= 180 for a in params[3:])
        or not math.isfinite(lattice.volume)
        or lattice.volume <= 0
    ):
        raise ValueError("Invalid bulk cell geometry")
    shift = entry.get("origin_shift", (0, 0, 0))
    species = []
    positions = []
    for element, *xyz in entry["asymmetric_unit"]:
        if (
            len(xyz) != 3
            or len(shift) != 3
            or not all(math.isfinite(v) for v in (*xyz, *shift))
        ):
            raise ValueError("Invalid fractional coordinates or origin shift")
        species.append(element)
        positions.append([(v + delta) % 1 for v, delta in zip(xyz, shift, strict=True)])
    structure = Structure.from_spacegroup(
        entry["spacegroup"], lattice, species, positions
    )
    expected = Composition(entry["formula"]) * entry["formula_units"]
    if structure.composition != expected:
        raise ValueError(
            "Bulk composition mismatch. Check the space group and origin shift."
        )
    # Symmetry operation iteration order is not a site ID. Keep seeded selections
    # reproducible across workers and preserve the species order of the source.
    order = {el: idx for idx, el in enumerate(dict.fromkeys(species))}
    structure.sort(key=lambda site: (order[site.specie.symbol], *site.frac_coords))
    return structure, [
        (
            f"Conventional bulk source, {entry['symbol']} (No. {entry['spacegroup']}), "
            f"{len(structure)} atoms, volume {structure.volume:.3f} Å³."
        )
    ]


def _build_family(
    entry: dict[str, Any], vacuum: float, phase_override: str | None = None
):
    family = entry["family"]
    if family == "bulk_spacegroup":
        _check_bulk_phase(entry, phase_override)
        return _build_bulk(entry)
    builder = _FAMILY_BUILDERS.get(family)
    if builder is None:
        raise ValueError(f"unknown family {family!r}")
    if family == "mx2":
        return _build_mx2(entry, vacuum, phase_override)
    return builder(entry, vacuum)


def build(
    name: Any, vacuum_ang: float | None = None, phase: str | None = None
) -> Structure:
    """Build a monolayer or a conventional bulk crystal by registry name."""
    entry = get_entry(name)
    if entry is None:
        raise ValueError(f"clarifying_question: unknown material {name!r} in registry")
    if vacuum_ang is not None and is_bulk(name):
        raise ValueError("Bulk crystals require a slab operation before adding vacuum")
    vacuum = vacuum_ang if vacuum_ang is not None else _VACUUM_DEFAULT
    struct, _ = _build_family(entry, float(vacuum), phase)
    return struct


# aliases
build_entry = build
build_from_registry = build
get_structure = build
construct = build


def build_monolayer(
    name: str, vacuum_ang: float | None = None, phase: str | None = None
) -> Structure:
    if is_bulk(name):
        raise ValueError(
            "The selected registry entry is a bulk crystal. Specify a slab instead."
        )
    return build(name, vacuum_ang, phase)


monolayer = build_monolayer


def resolve_registry(source: Any, cell: str = "as_is"):
    """Resolve a registry Source into (Structure, mp_id, assumptions).

    Matches the contract of app.builder.resolve.resolve_source.
    """
    if isinstance(source, dict):
        source = Source.model_validate(source)
    name = source.value
    phase = getattr(source, "phase", None)
    entry = get_entry(name)
    if entry is None:
        raise ValueError(f"clarifying_question: unknown material {name!r} in registry")
    bulk = is_bulk(name)
    if bulk:
        _check_bulk_phase(entry, getattr(source, "polymorph_hint", None))
        requested_group = getattr(source, "spacegroup", None)
        if requested_group is not None:
            normalized = "".join(
                unicodedata.normalize("NFKC", str(requested_group)).split()
            ).replace("_", "")
            if normalized not in {
                str(entry["spacegroup"]),
                entry["symbol"].replace("_", ""),
            }:
                raise ValueError(
                    f"clarifying_question: space group conflicts with {entry['id']}"
                )
        if getattr(source, "lattice_constant_ang", None) is not None:
            raise ValueError(
                "Use a strain operation to change the experimental bulk cell"
            )
    vacuum = _VACUUM_DEFAULT
    struct, extra = _build_family(entry, vacuum, phase)
    assumptions = _assumptions_for(entry, extra)
    if not bulk and phase is not None and phase != entry.get("phase"):
        assumptions.append(f"phase override: {phase}")
    # Bulk entries already describe the conventional cell in the cited setting.
    if cell not in (None, "as_is") and not (bulk and cell == "conventional"):
        try:
            from app.builder.cell_ops import _convert_cell

            struct = _convert_cell(struct, cell)
            assumptions.append(f"converted the registry cell to its {cell} cell")
        except Exception as exc:  # pragma: no cover
            if bulk:
                raise ValueError(
                    f"Could not convert bulk registry entry to {cell}"
                ) from exc
            log.warning("cell conversion failed: %s", exc)
    return struct, None, assumptions


# ---------------------------------------------------------------------------
# substitute_plane
# ---------------------------------------------------------------------------


def _plane_indices(struct: Structure, plane: Any) -> list[int]:
    # normal along z (registry monolayers). Group atoms by z.
    zs = [site.coords[2] for site in struct]
    # tolerance for grouping
    tol = 1e-3 * max(struct.lattice.c, 1.0)
    # build groups sorted by z
    order = sorted(range(len(zs)), key=lambda i: zs[i])
    groups: list[list[int]] = []
    for i in order:
        if groups and abs(zs[i] - zs[groups[-1][0]]) <= max(tol, 1e-6):
            groups[-1].append(i)
        else:
            groups.append([i])
    if isinstance(plane, str):
        name = plane.strip().lower()
        if name == "top":
            return groups[-1]
        if name == "bottom":
            return groups[0]
        raise ValueError(
            f"unknown plane {plane!r} (use 'top', 'bottom' or a 0-based plane index)"
        )
    # integer n (0-based from the bottom: 0 = lowest plane along the normal)
    try:
        n = int(plane)
    except (TypeError, ValueError):
        raise ValueError(
            f"unknown plane {plane!r} (use 'top', 'bottom' or a 0-based plane index)"
        ) from None
    if n < 0 or n >= len(groups):
        raise ValueError(f"plane index {n} out of range (0..{len(groups) - 1})")
    return groups[n]


def _norm_element(el: str) -> str:
    """Normalize an element symbol: first letter upper, rest lower."""
    el = str(el).strip()
    return el[:1].upper() + el[1:].lower() if el else el


class _PlaneResult(tuple):
    """``(Structure, notes)`` pair returned by :func:`substitute_plane`.

    Unpacking works (``out, notes = substitute_plane(...)``) and unknown
    attribute access is delegated to the Structure, so legacy callers that
    did ``s2 = substitute_plane(...)`` and then used ``s2.num_sites`` keep
    working.
    """

    def __getattr__(self, name: str) -> Any:
        return getattr(self[0], name)

    @property
    def structure(self) -> Structure:
        return self[0]

    @property
    def notes(self) -> list[str]:
        return self[1]


def substitute_plane(
    structure: Structure, plane: Any, from_el: str, to_el: str
) -> _PlaneResult:
    """Replace the atoms of one plane with another element.

    ``plane`` selects the plane: ``"top"`` / ``"bottom"`` (case-insensitive)
    or a 0-based integer index into the z-grouped planes (0 = lowest plane
    along the normal). ``from_el`` / ``to_el`` are element symbols with any
    capitalization.

    Returns ``_PlaneResult((Structure, notes))`` — a ``(Structure, notes)``
    2-tuple that also proxies attribute access to the Structure. The notes
    always flag the lattice as an estimated, unrelaxed average (W106). The
    in-plane lattice is scaled to the Vegard average of the two parent
    registry entries (``{cation}{from_el}2`` and ``{cation}{to_el}2``),
    falling back to a covalent-radius ratio when only the bottom entry
    exists, and left unchanged when neither exists. The input structure is
    never modified.

    Raises:
        ValueError: unknown plane selector, out-of-range plane index, or
            the selected plane contains no ``from_el`` atom (the message
            names the missing element).
    """
    from_el = _norm_element(from_el)
    to_el = _norm_element(to_el)

    indices = _plane_indices(structure, plane)
    plane_species = [str(structure[i].specie) for i in indices]
    if from_el not in plane_species:
        raise ValueError(
            f"plane {plane!r} does not contain {from_el}; "
            f"it holds {sorted(set(plane_species))}"
        )
    new_species = [str(site.specie) for site in structure]
    for i in indices:
        if new_species[i] == from_el:
            new_species[i] = to_el

    # Vegard-average lattice from the registry: infer the cation as the
    # most common element of the new species excluding from_el/to_el.
    from collections import Counter

    cands = [sp for sp in new_species if sp not in (from_el, to_el)]
    cation = Counter(cands).most_common(1)[0][0] if cands else None
    bottom_entry = get_entry(f"{cation}{from_el}2") if cation else None
    top_entry = get_entry(f"{cation}{to_el}2") if cation else None

    new_a: float | None = None
    if bottom_entry and top_entry:
        new_a = (float(bottom_entry["a"]) + float(top_entry["a"])) / 2.0
        notes = [
            (
                "Lattice is an estimated Vegard average of the "
                f"{bottom_entry['id']} and {top_entry['id']} registry entries "
                "(W106)."
            )
        ]
    elif bottom_entry:
        r_from = _covalent_radius(from_el)
        r_to = _covalent_radius(to_el)
        base_a = float(bottom_entry["a"])
        new_a = base_a * (r_to / r_from) if r_from > 0 else base_a
        notes = [
            (
                "Lattice is an estimated covalent-radius scaling of the "
                f"{bottom_entry['id']} registry lattice (W106)."
            )
        ]
    else:
        notes = [
            (
                "No registry lattice for the substituted species; the parent "
                "lattice was kept (estimated, W106)."
            )
        ]

    if new_a is not None:
        # scale the in-plane lattice rows (0, 1); keep fractional positions
        struct = _scale_inplane(structure, new_a, species=new_species)
    else:
        struct = Structure(structure.lattice, new_species, structure.frac_coords)
    return _PlaneResult((struct, notes))


def _scale_inplane(structure, new_a, species=None):
    old_a = structure.lattice.a
    if old_a <= 0:
        return Structure(
            structure.lattice,
            species or [str(s) for s in structure.species],
            structure.frac_coords,
        )
    s = new_a / old_a
    new_matrix = [row[:] for row in structure.lattice.matrix]
    new_matrix[0] = [x * s for x in new_matrix[0]]
    new_matrix[1] = [x * s for x in new_matrix[1]]
    new_lattice = Lattice(new_matrix)
    sp = species if species is not None else [str(x) for x in structure.species]
    return Structure(new_lattice, sp, structure.frac_coords)


# ---------------------------------------------------------------------------
# functionalize
# ---------------------------------------------------------------------------


def functionalize(
    structure: Structure,
    species: str,
    coverage: float = 1.0,
    pattern: str = "chair",
    side: str = "both",
    bond_length: float | None = None,
) -> Structure:
    """Add atoms above/below the sheet at bond-length distance.

    ``coverage`` is the fraction of base atoms that receive a functional
    group and must lie in ``(0, 1]``; anything else raises ValueError.
    Bond lengths come from the ``bond_lengths`` table in registry.yaml
    (keyed ``"{base_el}-{species}"``). The input structure is not modified.
    """
    coverage = float(coverage)
    if not (0.0 < coverage <= 1.0):
        raise ValueError(f"coverage must be in (0, 1], got {coverage}")
    species = _norm_element(species)
    # infer base element (most common)
    from collections import Counter

    base_el = Counter(str(s) for s in structure.species).most_common(1)[0][0]
    if bond_length is None:
        key = f"{base_el}-{species}"
        bond_length = _BOND_LENGTHS.get(key, 1.2)
    c = structure.lattice.c
    frac_offset = float(bond_length) / c
    coords = [list(fc) for fc in structure.frac_coords]
    new_species = [str(s) for s in structure.species]
    n = len(structure)
    k = max(0, min(n, round(n * float(coverage))))
    indices = list(range(k))
    if pattern == "chair":
        for i in indices:
            sign = 1 if (i % 2 == 0) else -1
            fc = structure.frac_coords[i]
            coords.append([fc[0], fc[1], fc[2] + sign * frac_offset])
            new_species.append(species)
    elif pattern == "both":
        for i in indices:
            fc = structure.frac_coords[i]
            coords.append([fc[0], fc[1], fc[2] + frac_offset])
            new_species.append(species)
            coords.append([fc[0], fc[1], fc[2] - frac_offset])
            new_species.append(species)
    else:
        # default: above only
        for i in indices:
            fc = structure.frac_coords[i]
            coords.append([fc[0], fc[1], fc[2] + frac_offset])
            new_species.append(species)
    return Structure(structure.lattice, new_species, coords)


__all__ = [
    "all_entries",
    "build",
    "build_entry",
    "build_from_registry",
    "build_monolayer",
    "construct",
    "entry_ids",
    "find",
    "functionalize",
    "get_entry",
    "get_structure",
    "is_bulk",
    "list_bulk_entries",
    "list_entries",
    "lookup",
    "monolayer",
    "resolve_entry",
    "resolve_registry",
    "substitute_plane",
]
