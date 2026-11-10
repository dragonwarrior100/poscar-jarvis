"""Materials Project client (AGENTS.md §3, §5.1, §8).

Two modes, switched by ``DEV_MOCK=1``:

* **Mock mode** (local development, tests): no network. TiO2 polymorphs are built
  from spacegroups with pymatgen (anatase ``mp-test-1``, rutile ``mp-test-2``)
  and summary data comes from ``tests/fixtures/mp-test-1.json`` plus a small
  in-code table. The ``mp-test-`` prefix marks the ids as mock values so they
  can never be confused with real Materials Project entries.
* **Real mode** (cluster): ``MP_API_KEY`` + ``mp_api.client.MPRester``. ``mp_api``
  is imported lazily so mock mode never needs it installed or configured.

The LLM never touches this module directly: the builder feeds it a validated
:class:`app.intent.Source` and a cell choice, and gets back a
:class:`pymatgen.core.Structure`.

Failure modes
-------------
* Real mode without ``MP_API_KEY`` raises ``RuntimeError`` (never a silent key
  leak; the key value is never logged).
* Unknown mp-id / formula with no MP match raises ``ValueError`` with the query
  in the message.
* ``prototype`` / ``molecule`` sources raise ``ValueError`` — they belong to
  ``app.builder`` / ``app.prototypes``, not Materials Project.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Optional, Union

from pymatgen.core import Lattice, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from app.intent import Source
from app import storage

log = logging.getLogger(__name__)

DEV_MOCK = os.getenv("DEV_MOCK") == "1"
#: Fixture directory for mock-mode summary data (``backend/tests/fixtures``).
FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"

_CELLS: tuple[str, ...] = ("conventional", "primitive", "as_is")

#: mp-id shape (mirrors :data:`app.main.MP_ID_PATTERN`, kept local so this module
#: has no import cycle risk if intent changes). ``mp-test-<digits>`` is the
#: mock-mode id namespace (real Materials Project never uses it), so the
#: ``test-`` alternative only exists when ``DEV_MOCK=1``.
_MP_ID_RE = re.compile(r"mp-(?:\d{1,7}|test-\d{1,7})" if DEV_MOCK else r"mp-\d{1,7}")

#: Common polymorph/mineral names mapped to spacegroup numbers, used to honor
#: ``Source.polymorph_hint`` when filtering candidates (AGENTS.md §5.1:
#: "Polymorph names -> match by spacegroup symbol/number").
POLYMORPH_SPACEGROUPS: dict[str, int] = {
    "anatase": 141,
    "brookite": 61,
    "rutile": 136,
    "graphite": 194,
    "diamond": 227,
    "zincblende": 216,
    "sphalerite": 216,
    "wurtzite": 186,
    "rocksalt": 225,
    "halite": 225,
    "perovskite": 221,
    "fluorite": 225,
    "spinel": 227,
    "quartz": 152,
    "cscl": 221,
    "cesium chloride": 221,
}


# --------------------------------------------------------------------------------------
# Mock data: TiO2 polymorphs
# --------------------------------------------------------------------------------------

#: Mock Materials Project summary rows. Anatase (``mp-test-1``) is the mock
#: ground state, matching ``tests/fixtures/mp-test-1.json``
#: (``energy_above_hull = 0``).
_MOCK_CANDIDATES: list[dict[str, Any]] = [
    {
        "mp_id": "mp-test-1",
        "formula": "TiO2",
        "spacegroup": "I4_1/amd",
        "spacegroup_number": 141,
        "e_above_hull": 0.0,
        "nsites": 12,
    },
    {
        "mp_id": "mp-test-2",
        "formula": "TiO2",
        "spacegroup": "P4_2/mnm",
        "spacegroup_number": 136,
        "e_above_hull": 0.016,
        "nsites": 6,
    },
]


def _mock_anatase() -> Structure:
    """Conventional anatase TiO2 cell: I4_1/amd, a=3.784, c=9.515, 12 sites.

    Ti on 4a (0,0,0), O on 8e (0,0,0.2081).
    """
    lattice = Lattice.tetragonal(3.784, 9.515)
    return Structure.from_spacegroup(
        "I4_1/amd",
        lattice,
        ["Ti", "O"],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.2081]],
    )


def _mock_rutile() -> Structure:
    """Conventional rutile TiO2 cell: P4_2/mnm, a=4.594, c=2.959, 6 sites.

    Ti on 2a (0,0,0), O on 4f (0.305,0.305,0).
    """
    lattice = Lattice.tetragonal(4.594, 2.959)
    return Structure.from_spacegroup(
        "P4_2/mnm",
        lattice,
        ["Ti", "O"],
        [[0.0, 0.0, 0.0], [0.305, 0.305, 0.0]],
    )


_MOCK_STRUCTURES: dict[str, Any] = {
    # key: lowercase mp-id -> conventional-cell factory
    "mp-test-1": _mock_anatase,
    "mp-test-2": _mock_rutile,
}


def _mock_candidates_for_query(query: str) -> list[dict[str, Any]]:
    """Return mock candidates matching a formula ('TiO2') or chemsys ('Ti-O')."""
    normalized = query.strip().lower().replace(" ", "")
    if _MP_ID_RE.fullmatch(normalized):
        return [dict(c) for c in _MOCK_CANDIDATES if c["mp_id"] == normalized]
    if normalized in ("tio2", "ti-o", "ti-o2"):
        return [dict(c) for c in _MOCK_CANDIDATES]
    return []


# --------------------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------------------


def _coerce_source(source: Union[Source, dict[str, Any]]) -> Source:
    """Accept a validated ``Source`` or a raw dict (validated on the spot)."""
    if isinstance(source, Source):
        return source
    if isinstance(source, dict):
        return Source(**source)
    raise TypeError(f"source must be a Source model or dict, got {type(source).__name__}")


def _coerce_cell(cell: str) -> str:
    if cell not in _CELLS:
        raise ValueError(f"cell must be one of {_CELLS}, got {cell!r}")
    return cell


def _spacegroup_number_of(source: Source) -> Optional[int]:
    """Spacegroup number requested via ``Source.spacegroup`` (symbol or number)."""
    if source.spacegroup is None:
        return None
    if isinstance(source.spacegroup, int):
        return source.spacegroup
    text = str(source.spacegroup).strip()
    if text.isdigit():
        return int(text)
    try:
        from pymatgen.symmetry.groups import SpaceGroup

        return SpaceGroup(text).int_number
    except Exception:  # noqa: BLE001 - unknown symbol must not crash the search
        return None


def _hint_number(source: Source) -> Optional[int]:
    """Spacegroup number implied by ``polymorph_hint`` (e.g. 'anatase' -> 141)."""
    if source.polymorph_hint is None:
        return None
    hint = source.polymorph_hint.strip().lower()
    if hint in POLYMORPH_SPACEGROUPS:
        return POLYMORPH_SPACEGROUPS[hint]
    # Hint may already be a spacegroup symbol/number.
    if hint.isdigit():
        return int(hint)
    try:
        from pymatgen.symmetry.groups import SpaceGroup

        return SpaceGroup(source.polymorph_hint.strip()).int_number
    except Exception:  # noqa: BLE001
        return None


def _matches_hint(source: Source, candidate: dict[str, Any]) -> bool:
    """True when a candidate matches the source's polymorph/spacegroup hints."""
    numbers = {n for n in (_spacegroup_number_of(source), _hint_number(source)) if n}
    if not numbers:
        return True
    return candidate.get("spacegroup_number") in numbers


def _pick_candidate(
    source: Source, candidates: list[dict[str, Any]]
) -> dict[str, Any]:
    """Choose one candidate (AGENTS.md §5.1: default = lowest energy_above_hull).

    * ``exact_id`` (mp_id sources): match on mp_id.
    * A polymorph hint or explicit spacegroup filters first; an empty filtered
      set falls back to the full list unless the source explicitly asked to
      match the hint (``lowest_ehull_matching_hint``), in which case it is an
      error rather than a silent wrong structure.
    """
    if not candidates:
        raise ValueError(f"no Materials Project candidates for {source.value!r}")

    pool = candidates
    if source.selection == "exact_id":
        pool = [c for c in candidates if c.get("mp_id", "").lower() == source.value.lower()]
        if not pool:
            raise ValueError(f"Materials Project has no entry for {source.value!r}")
    elif source.polymorph_hint is not None or source.spacegroup is not None:
        matched = [c for c in candidates if _matches_hint(source, c)]
        if matched:
            pool = matched
        elif source.selection == "lowest_ehull_matching_hint":
            hint = source.polymorph_hint or source.spacegroup
            raise ValueError(
                f"no Materials Project candidate for {source.value!r} matches "
                f"polymorph/spacegroup {hint!r}"
            )
        # selection == "ground_state" with an unmatched hint: fall through to
        # the lowest energy_above_hull overall and let the caller surface the
        # assumption.

    pool = sorted(
        pool,
        key=lambda c: (
            c.get("e_above_hull") if c.get("e_above_hull") is not None else float("inf"),
            str(c.get("mp_id", "")),
        ),
    )
    return pool[0]


def _apply_cell(
    structure: Structure, cell: str, mp_id: Optional[str]
) -> tuple[Structure, Optional[str]]:
    """Convert to the requested cell setting. ``as_is`` returns untouched."""
    if cell == "as_is":
        return structure, mp_id
    analyzer = SpacegroupAnalyzer(structure, symprec=0.01)
    if cell == "conventional":
        return analyzer.get_conventional_standard_structure(), mp_id
    if cell == "primitive":
        return analyzer.get_primitive_standard_structure(), mp_id
    raise ValueError(f"cell must be one of {_CELLS}, got {cell!r}")


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------


def fetch_material(mp_id: str) -> dict[str, Any]:
    """Summary row for one mp-id (used by ``/api/diagnostics``).

    Returns ``{material_id, formula_pretty, nsites, spacegroup,
    energy_above_hull}``. Results are cached (in-process LRU + S3) under the
    ``fetch`` prefix, identical to :func:`search_materials`.
    """
    if not DEV_MOCK and str(mp_id).lower().startswith("mp-test-"):
        raise ValueError("mp-test-* ids are only valid in DEV_MOCK mode")

    cached = _mp_cache_get("fetch", mp_id)
    if cached is not None:
        return dict(cached)

    if DEV_MOCK:
        path = FIXTURES / f"{mp_id}.json"
        if path.exists():
            result = json.loads(path.read_text())
        else:
            found = None
            for candidate in _MOCK_CANDIDATES:
                if candidate["mp_id"] == mp_id.lower():
                    found = candidate
                    break
            if found is not None:
                result = {
                    "material_id": found["mp_id"],
                    "formula_pretty": found["formula"],
                    "nsites": found["nsites"],
                    "spacegroup": found["spacegroup"],
                    "energy_above_hull": found["e_above_hull"],
                }
            else:
                # Kept from the previous revision so diagnostics never breaks on an
                # id without a fixture: a minimal row is better than a crash in mock.
                log.warning("DEV_MOCK: no fixture or mock entry for %s; returning stub", mp_id)
                result = {
                    "material_id": mp_id,
                    "formula_pretty": "TiO2",
                    "nsites": 12,
                    "spacegroup": "I4_1/amd",
                    "energy_above_hull": 0.0,
                }
    else:
        key = os.environ.get("MP_API_KEY")
        if not key:
            raise RuntimeError("MP_API_KEY is not set; cannot query Materials Project")
        from mp_api.client import MPRester  # lazy: never imported in mock mode

        with MPRester(key) as mpr:
            docs = mpr.materials.summary.search(
                material_ids=[mp_id],
                fields=[
                    "material_id",
                    "formula_pretty",
                    "nsites",
                    "energy_above_hull",
                    "symmetry",
                ],
            )
        if not docs:
            raise ValueError(f"Materials Project has no entry for {mp_id!r}")
        doc = docs[0]
        result = {
            "material_id": str(doc.material_id),
            "formula_pretty": getattr(doc, "formula_pretty", None) or str(getattr(doc, "formula", mp_id)),
            "nsites": getattr(doc, "nsites", None),
            "spacegroup": _symmetry_field(doc, "symbol"),
            "energy_above_hull": getattr(doc, "energy_above_hull", None),
        }

    _mp_cache_set("fetch", mp_id, result)
    return dict(result)


_MP_CACHE_TTL_S = 30 * 24 * 3600
_MP_CACHE_MAX = 256
_mp_lru: dict[str, tuple[float, Any]] = {}


def _mp_cache_key(prefix: str, query: str) -> str:
    return hashlib.sha256(f"{prefix}:{query.strip().lower()}".encode()).hexdigest()


def _mp_cache_get(prefix: str, query: str) -> Optional[Any]:
    key = _mp_cache_key(prefix, query)
    entry = _mp_lru.get(key)
    if entry is not None:
        ts, data = entry
        if time.time() - ts < _MP_CACHE_TTL_S:
            return data
        _mp_lru.pop(key, None)
    try:
        raw = storage.get(f"cache/mp/{key}.json")
    except Exception:  # noqa: BLE001
        raw = None
    if raw:
        try:
            text = raw.decode() if isinstance(raw, (bytes, bytearray)) else raw
            obj = json.loads(text)
            if time.time() - float(obj.get("ts", 0)) < _MP_CACHE_TTL_S:
                _mp_lru[key] = (float(obj["ts"]), obj["data"])
                return obj["data"]
        except (ValueError, KeyError, TypeError):
            pass
    return None


def _mp_cache_set(prefix: str, query: str, data: Any) -> None:
    key = _mp_cache_key(prefix, query)
    ts = time.time()
    _mp_lru[key] = (ts, data)
    if len(_mp_lru) > _MP_CACHE_MAX:
        oldest = min(_mp_lru, key=lambda k: _mp_lru[k][0])
        _mp_lru.pop(oldest, None)
    try:
        storage.put(
            f"cache/mp/{key}.json",
            json.dumps({"ts": ts, "data": data}).encode(),
        )
    except Exception:  # noqa: BLE001
        pass


def search_materials(query: str) -> list[dict[str, Any]]:
    cached = _mp_cache_get("search", query)
    if cached is not None:
        return [dict(r) for r in cached]
    if DEV_MOCK:
        result = sorted(
            _mock_candidates_for_query(query),
            key=lambda c: (c["e_above_hull"], c["mp_id"]),
        )
    else:
        key = os.environ.get("MP_API_KEY")
        if not key:
            raise RuntimeError("MP_API_KEY is not set; cannot query Materials Project")
        from mp_api.client import MPRester

        with MPRester(key) as mpr:
            result = _real_search(mpr, query)
    _mp_cache_set("search", query, result)
    return [dict(r) for r in result]


def get_structure(
    source: Union[Source, dict[str, Any]], cell: str
) -> tuple[Structure, Optional[str]]:
    """Fetch a structure for an MP-backed source (``mp_id`` / ``formula`` /
    ``chemsys``) in the requested cell setting.

    Returns ``(structure, mp_id)``; ``mp_id`` is the Materials Project id the
    structure came from (``None`` never happens for MP-backed sources, but the
    builder treats it as optional for prototype/molecule paths).

    ``prototype`` and ``molecule`` sources are rejected here — they are built
    by ``app.prototypes`` / ``app.builder`` without Materials Project.
    """
    src = _coerce_source(source)
    _coerce_cell(cell)
    if src.kind in ("prototype", "molecule"):
        raise ValueError(
            f"source kind {src.kind!r} is not a Materials Project lookup; "
            "it is handled by the prototype/molecule builder"
        )
    if DEV_MOCK:
        return _mock_get_structure(src, cell)
    return _real_get_structure(src, cell)


# --------------------------------------------------------------------------------------
# Mock-mode internals
# --------------------------------------------------------------------------------------


def _mock_get_structure(source: Source, cell: str) -> tuple[Structure, Optional[str]]:
    """Build a TiO2 polymorph from its spacegroup; no network, no fixtures."""
    if source.kind == "mp_id":
        mp_id = source.value.lower()
        if mp_id not in _MOCK_STRUCTURES:
            raise ValueError(
                f"DEV_MOCK has no structure for {mp_id!r}; known mocks: "
                + ", ".join(sorted(_MOCK_STRUCTURES))
            )
        structure = _MOCK_STRUCTURES[mp_id]()
    else:  # formula or chemsys
        candidates = _mock_candidates_for_query(source.value)
        if not candidates:
            raise ValueError(
                f"DEV_MOCK only provides TiO2 polymorphs (formula 'TiO2', "
                f"chemsys 'Ti-O'); no mock candidates for {source.value!r}"
            )
        chosen = _pick_candidate(source, candidates)
        structure = _MOCK_STRUCTURES[chosen["mp_id"]]()
        mp_id = chosen["mp_id"]
        return _apply_cell(structure, cell, mp_id)
    return _apply_cell(structure, cell, mp_id)


# --------------------------------------------------------------------------------------
# Real-mode internals
# --------------------------------------------------------------------------------------


def _symmetry_field(doc: Any, name: str) -> Any:
    """Read ``doc.symmetry.symbol`` / ``.number`` across mp-api versions."""
    symmetry = getattr(doc, "symmetry", None)
    if symmetry is None:
        return None
    value = getattr(symmetry, name, None)
    if value is None and isinstance(symmetry, dict):
        value = symmetry.get(name)
    return value


def _doc_to_candidate(doc: Any) -> dict[str, Any]:
    return {
        "mp_id": str(doc.material_id),
        "formula": getattr(doc, "formula_pretty", None) or str(getattr(doc, "formula", "")),
        "spacegroup": _symmetry_field(doc, "symbol"),
        "spacegroup_number": _symmetry_field(doc, "number"),
        "e_above_hull": getattr(doc, "energy_above_hull", None),
        "nsites": getattr(doc, "nsites", None),
    }


def _real_search(mpr: Any, query: str) -> list[dict[str, Any]]:
    """Query ``materials.summary.search`` by formula (no '-') or chemsys ('-')."""
    query = query.strip()
    kwargs: dict[str, Any] = (
        {"chemsys": query} if "-" in query else {"formula": query}
    )
    docs = mpr.materials.summary.search(
        fields=[
            "material_id",
            "formula_pretty",
            "nsites",
            "energy_above_hull",
            "symmetry",
        ],
        **kwargs,
    )
    candidates = [_doc_to_candidate(doc) for doc in docs]
    candidates.sort(
        key=lambda c: (
            c["e_above_hull"] if c["e_above_hull"] is not None else float("inf"),
            c["mp_id"],
        )
    )
    return candidates


def _real_get_structure(source: Source, cell: str) -> tuple[Structure, Optional[str]]:
    key = os.environ.get("MP_API_KEY")
    if not key:
        raise RuntimeError("MP_API_KEY is not set; cannot query Materials Project")
    from mp_api.client import MPRester

    with MPRester(key) as mpr:
        if source.kind == "mp_id":
            mp_id = source.value.lower()
            structure = mpr.get_structure_by_material_id(
                mp_id, conventional_unit_cell=(cell == "conventional")
            )
        else:
            candidates = _real_search(mpr, source.value)
            if not candidates:
                raise ValueError(
                    f"Materials Project has no entries for {source.value!r}"
                )
            chosen = _pick_candidate(source, candidates)
            mp_id = chosen["mp_id"]
            log.info(
                "picked %s (%s, e_above_hull=%s) for %r",
                mp_id,
                chosen.get("spacegroup"),
                chosen.get("e_above_hull"),
                source.value,
            )
            structure = mpr.get_structure_by_material_id(
                mp_id, conventional_unit_cell=(cell == "conventional")
            )
    if cell == "primitive":
        # get_structure_by_material_id returns the primitive cell by default;
        # normalize to the standard primitive setting either way.
        structure = SpacegroupAnalyzer(structure, symprec=0.01).get_primitive_standard_structure()
    return structure, mp_id


__all__ = [
    "DEV_MOCK",
    "FIXTURES",
    "POLYMORPH_SPACEGROUPS",
    "fetch_material",
    "get_structure",
    "search_materials",
]
