"""The LLM-facing Intent contract (AGENTS.md §4).

The LLM never emits coordinates or POSCAR text: it fills this schema, Pydantic rejects
anything malformed, and deterministic builder code turns the result into a structure.

Design notes
------------
* Every model is ``extra="forbid"``. An LLM that invents a field must fail loudly rather
  than have its guess silently dropped.
* Field names are part of the wire contract; :mod:`app.main` embeds ``Intent`` directly
  in ``BuildRequest`` and ``InterpretResponse``.
* Defaults are chosen so that a minimal ``{"source": ..., "confidence": ...}`` is valid,
  while every cross-field contradiction (defect count vs fraction, molecule + periodic
  ops, low confidence without a question, ...) raises a readable ``ValueError``.
* Operations are a discriminated union on ``op``. Pydantic emits the discriminator in
  the JSON schema, which the interpretation prompt embeds verbatim.
"""

from __future__ import annotations

import os
import re
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

# --------------------------------------------------------------------------------------
# Vocabularies
# --------------------------------------------------------------------------------------

#: All 118 IUPAC element symbols, in atomic-number order. Kept as a set for membership
#: tests and so the interpret prompt can render it cheaply.
ELEMENTS = {
    "H", "He",
    "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr",
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe",
    "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho",
    "Er", "Tm", "Yb", "Lu",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn",
    "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es",
    "Fm", "Md", "No", "Lr",
    "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
}

#: Prototypes Phase 1 can build directly when Materials Project has no entry
#: (AGENTS.md §5.7).
KNOWN_PROTOTYPES = {
    "rocksalt",
    "zincblende",
    "wurtzite",
    "fcc",
    "bcc",
    "hcp",
    "diamond",
    "perovskite",
    "rutile",
    "fluorite",
    "spinel",
    "cscl",
}

Cell = Literal["conventional", "primitive", "as_is"]
#: v1 source kinds plus the v2 kinds (SPEC_STRUCTURES_V2.md §4): ``registry`` is a
#: material-registry entry id (backend/app/data/*.yaml), ``xyz`` is an uploaded or
#: pasted xyz description. Neither needs kind-specific validation here.
SourceKind = Literal["mp_id", "formula", "chemsys", "prototype", "molecule", "registry", "xyz", "upload"]
Selection = Literal["ground_state", "lowest_ehull_matching_hint", "exact_id"]

#: mp-id shape accepted on the wire. The canonical value is lowercase
#: ``mp-<digits>``; the ``mp-test-<digits>`` namespace is reserved for the
#: DEV_MOCK ids (AGENTS.md §3) so mock data can be told apart from real
#: Materials Project entries end-to-end. It is only accepted when
#: ``DEV_MOCK=1``; in real mode (cluster) only genuine mp-ids validate.
DEV_MOCK = os.getenv("DEV_MOCK") == "1"
MP_ID_RE = re.compile(
    r"mp-(?:\d{1,7}|test-\d{1,7})" if DEV_MOCK else r"mp-\d{1,7}"
)
_CHEMSYS_SPLIT_RE = re.compile(r"-")
_PROTOTYPE_NOISE_RE = re.compile(r"[\s_\-]+")
_ROLE_RE = re.compile(r"[A-Z]")

#: Assumptions are shown verbatim to the user; blanks are meaningless.
Assumption = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)
]
#: Spoken by speechSynthesis, so it has to be short enough to finish.
ClarifyingQuestion = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)
]


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _normalize_element(symbol: str) -> str:
    """Return the canonical symbol (``"na" -> "Na"``) or raise a readable error."""

    if not isinstance(symbol, str):  # defensive: also used by the prototype validator
        raise ValueError(f"{symbol!r} is not a chemical element")
    normalized = symbol.strip().capitalize()
    if normalized not in ELEMENTS:
        raise ValueError(f"{symbol!r} is not a chemical element")
    return normalized


def _determinant3(rows: list[list[int]]) -> int:
    (a, b, c), (d, e, f), (g, h, i) = rows
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


class _Strict(BaseModel):
    """Base class: unknown keys are rejected on every model in this module."""

    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------------------
# Source
# --------------------------------------------------------------------------------------


class Source(_Strict):
    """Where the structure comes from. One model covers all five source kinds."""

    kind: SourceKind
    value: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    polymorph_hint: Optional[str] = None
    spacegroup: Optional[Union[str, int]] = None
    #: v2 only (SPEC_STRUCTURES_V2.md §4): registry polytype, e.g. "1H" for MoS2.
    #: Free-form on purpose: registry entries own the vocabulary (§7).
    phase: Optional[str] = None
    elements_for_prototype: Optional[dict[str, str]] = None
    lattice_constant_ang: Optional[float] = Field(default=None, gt=0)
    selection: Selection = "ground_state"

    @model_validator(mode="after")
    def _validate_kind(self) -> "Source":
        if self.kind == "upload":
            if not re.fullmatch(r"[1-9][0-9]{0,6}", self.value):
                raise ValueError("Use a one-based POSCAR upload number")
            if self.model_fields_set - {"kind", "value"} and any(
                getattr(self, name) != field.default
                for name, field in type(self).model_fields.items()
                if name not in {"kind", "value"}
            ):
                raise ValueError("A POSCAR upload already specifies the crystal and phase")
            return self

        # --- mp_id -------------------------------------------------------------------
        if self.kind == "mp_id":
            if not MP_ID_RE.fullmatch(self.value):
                shape = (
                    "'mp-<1-7 digits>' or 'mp-test-<1-7 digits>'"
                    if DEV_MOCK
                    else "'mp-<1-7 digits>'"
                )
                raise ValueError(
                    f"mp_id value must look like {shape} (got {self.value!r})"
                )
            if self.polymorph_hint is not None:
                raise ValueError("polymorph_hint must be null when kind='mp_id'")
            if self.selection == "lowest_ehull_matching_hint":
                raise ValueError(
                    "selection='lowest_ehull_matching_hint' contradicts kind='mp_id'; "
                    "an mp-id identifies one structure exactly"
                )
            if self.elements_for_prototype is not None:
                raise ValueError(
                    "elements_for_prototype is only valid when kind='prototype'"
                )
            # An explicit id is, by definition, an exact selection.
            self.selection = "exact_id"
            return self

        # --- rules shared by the non-mp_id kinds -------------------------------------
        if self.selection == "exact_id":
            raise ValueError("selection='exact_id' is only valid when kind='mp_id'")
        if self.elements_for_prototype is not None and self.kind != "prototype":
            raise ValueError(
                "elements_for_prototype is only valid when kind='prototype'"
            )

        if self.kind == "chemsys":
            parts = _CHEMSYS_SPLIT_RE.split(self.value)
            if len(parts) < 2 or any(part not in ELEMENTS for part in parts):
                raise ValueError(
                    "chemsys value must be two or more element symbols separated by "
                    f"'-' (got {self.value!r})"
                )
            return self

        if self.kind == "prototype":
            name = _PROTOTYPE_NOISE_RE.sub("", self.value.strip().lower())
            if name not in KNOWN_PROTOTYPES:
                raise ValueError(
                    f"unknown prototype {self.value!r}; known prototypes are "
                    f"{sorted(KNOWN_PROTOTYPES)}"
                )
            if not self.elements_for_prototype:
                raise ValueError(
                    "elements_for_prototype is required (non-empty) when kind='prototype'"
                )
            normalized: dict[str, str] = {}
            for role, symbol in self.elements_for_prototype.items():
                if not _ROLE_RE.fullmatch(role):
                    raise ValueError(
                        "elements_for_prototype keys must be a single capital letter "
                        f"(got {role!r})"
                    )
                normalized[role] = _normalize_element(symbol)
            self.value = name
            self.elements_for_prototype = normalized
            return self

        return self


# --------------------------------------------------------------------------------------
# Operations
# --------------------------------------------------------------------------------------


class _Op(_Strict):
    """Base class for builder operations. Subclasses add the ``op`` literal tag."""


class SupercellOp(_Op):
    op: Literal["supercell"]
    #: Either a 3-vector of repeats (each 1..50) or a full 3x3 transformation matrix.
    scaling: Union[list[int], list[list[int]]]

    @field_validator("scaling")
    @classmethod
    def _validate_scaling(
        cls, value: Union[list[int], list[list[int]]]
    ) -> Union[list[int], list[list[int]]]:
        if not value:
            raise ValueError("scaling must be a 3-vector or a 3x3 matrix")
        if isinstance(value[0], list):
            matrix = value  # type: ignore[assignment]
            if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
                raise ValueError("scaling matrix must be exactly 3x3")
            if _determinant3(matrix) <= 0:
                raise ValueError(
                    "scaling matrix must have a positive determinant"
                )
            return matrix
        vector = value  # type: ignore[assignment]
        if len(vector) != 3:
            raise ValueError("scaling vector must have exactly 3 entries")
        for entry in vector:
            if not 1 <= entry <= 50:
                raise ValueError("each scaling entry must be in 1..50")
        return vector


class SlabOp(_Op):
    op: Literal["slab"]
    miller: list[int]
    min_thickness_ang: float = Field(default=12.0, gt=0)
    vacuum_ang: float = Field(default=15.0, gt=0)
    symmetric: bool = True
    termination_hint: Optional[str] = None

    @field_validator("miller")
    @classmethod
    def _validate_miller(cls, value: list[int]) -> list[int]:
        if len(value) != 3:
            raise ValueError("miller must have exactly 3 indices")
        if any(not -6 <= index <= 6 for index in value):
            raise ValueError("each Miller index must be in -6..6")
        if all(index == 0 for index in value):
            raise ValueError("Miller indices cannot all be zero")
        return value


class SubstituteOp(_Op):
    op: Literal["substitute"]
    from_el: str
    to_el: str
    count: Optional[int] = Field(default=None, ge=1)
    fraction: Optional[float] = Field(default=None, gt=0, le=1)

    @field_validator("from_el", "to_el")
    @classmethod
    def _validate_elements(cls, value: str) -> str:
        return _normalize_element(value)

    @model_validator(mode="after")
    def _validate_amount_and_elements(self) -> "SubstituteOp":
        if (self.count is None) == (self.fraction is None):
            raise ValueError(
                "exactly one of count or fraction is required; they are mutually exclusive"
            )
        if self.from_el == self.to_el:
            raise ValueError("from_el and to_el must be different")
        return self


class VacancyOp(_Op):
    op: Literal["vacancy"]
    element: str
    count: Optional[int] = Field(default=None, ge=1)
    fraction: Optional[float] = Field(default=None, gt=0, le=1)

    @field_validator("element")
    @classmethod
    def _validate_element(cls, value: str) -> str:
        return _normalize_element(value)

    @model_validator(mode="after")
    def _validate_amount(self) -> "VacancyOp":
        if (self.count is None) == (self.fraction is None):
            raise ValueError(
                "exactly one of count or fraction is required; they are mutually exclusive"
            )
        if self.fraction is not None and self.fraction == 1.0:
            raise ValueError(
                "vacancy fraction < 1 is required; removing every atom is not a structure"
            )
        return self


class InterstitialOp(_Op):
    op: Literal["interstitial"]
    element: str
    count: Optional[int] = Field(default=None, ge=1)
    fraction: Optional[float] = Field(default=None, gt=0, le=1)

    @field_validator("element")
    @classmethod
    def _validate_element(cls, value: str) -> str:
        return _normalize_element(value)

    @model_validator(mode="after")
    def _validate_amount(self) -> "InterstitialOp":
        if (self.count is None) == (self.fraction is None):
            raise ValueError(
                "exactly one of count or fraction is required; they are mutually exclusive"
            )
        return self


class StrainOp(_Op):
    op: Literal["strain"]
    percent: list[float]

    @field_validator("percent")
    @classmethod
    def _validate_percent(cls, value: list[float]) -> list[float]:
        if len(value) != 3:
            raise ValueError("percent must have exactly 3 components")
        if any(not -50 <= component <= 50 for component in value):
            raise ValueError("each strain component must be in -50..50")
        return value


class PerturbOp(_Op):
    op: Literal["perturb"]
    max_disp_ang: float = Field(gt=0, le=1)


class BoxMoleculeOp(_Op):
    op: Literal["box_molecule"]
    padding_ang: float = Field(gt=0)


Operation = Annotated[
    Union[
        SupercellOp,
        SlabOp,
        SubstituteOp,
        VacancyOp,
        InterstitialOp,
        StrainOp,
        PerturbOp,
        BoxMoleculeOp,
    ],
    Field(discriminator="op"),
]


# --------------------------------------------------------------------------------------
# Output block
# --------------------------------------------------------------------------------------


class Output(_Strict):
    selective_dynamics: Literal["none", "fix_bottom_fraction"] = "none"
    fix_fraction: Optional[float] = Field(default=None, ge=0, le=1)
    coords: Literal["direct", "cartesian"] = "direct"
    comment: Optional[str] = Field(default=None, max_length=200)

    @model_validator(mode="after")
    def _validate_selective_dynamics(self) -> "Output":
        if self.selective_dynamics == "fix_bottom_fraction":
            if self.fix_fraction is None:
                raise ValueError(
                    "fix_fraction is required when selective_dynamics='fix_bottom_fraction'"
                )
        elif self.fix_fraction is not None:
            raise ValueError(
                "fix_fraction must be null unless "
                "selective_dynamics='fix_bottom_fraction'"
            )
        return self


# --------------------------------------------------------------------------------------
# Intent
# --------------------------------------------------------------------------------------


class Intent(_Strict):
    source: Source
    cell: Cell = "as_is"
    operations: list[Operation] = Field(default_factory=list, max_length=20)
    output: Output = Field(default_factory=Output)
    assumptions: list[Assumption] = Field(default_factory=list, max_length=20)
    clarifying_question: Optional[ClarifyingQuestion] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_cross_field(self) -> "Intent":
        if self.confidence < 0.6 and self.clarifying_question is None:
            raise ValueError(
                "confidence < 0.6 requires a clarifying_question; ask instead of guessing"
            )

        if self.source.kind == "molecule":
            if self.cell != "as_is":
                raise ValueError(
                    "molecules require an isolated cell: cell must be 'as_is'"
                )
            if any(
                not isinstance(op, (BoxMoleculeOp, PerturbOp))
                for op in self.operations
            ):
                raise ValueError(
                    "molecules only support box_molecule and perturb operations"
                )

        if any(isinstance(op, BoxMoleculeOp) and self.source.kind != "molecule"
               for op in self.operations):
            raise ValueError(
                "box_molecule is only valid when source.kind='molecule'"
            )

        slab_count = sum(isinstance(op, SlabOp) for op in self.operations)
        if slab_count > 1:
            raise ValueError("at most one slab operation is allowed")

        return self


# --------------------------------------------------------------------------------------
# Intent v2 (SPEC_STRUCTURES_V2.md §4) — components, stacks, placements, alloys
# --------------------------------------------------------------------------------------
#
# v2 addresses every component by a short ``id`` so refinements can edit one part
# ("increase the gap between g and m to 3.5 A"). All id references are checked at the
# root (IntentV2) so the error names the offending id; the sub-models stay reusable.
# The GOOD example in tasks/task13.verify.py is the executable contract for this
# section, together with SPEC §4.


def _validate_miller_indices(value: list[int]) -> list[int]:
    """Shared Miller-index rules (same bounds as the v1 SlabOp)."""

    if len(value) != 3:
        raise ValueError("miller must have exactly 3 indices")
    if any(not -6 <= index <= 6 for index in value):
        raise ValueError("each Miller index must be in -6..6")
    if all(index == 0 for index in value):
        raise ValueError("Miller indices cannot all be zero")
    return value


#: Short component id the LLM uses to address parts of the request ("g", "m", "o2").
ComponentId = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,31}$")
]


class Component(_Strict):
    """One named part of the request: slab, layer, molecule, ribbon, flake, ..."""

    id: ComponentId
    #: Free-form on purpose: new kinds arrive with later tasks (ribbons, flakes).
    kind: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=50)]
    source: Source
    miller: Optional[list[int]] = None
    n_layers: Optional[int] = Field(default=None, ge=1, le=100)
    #: Optional minimum in-plane repeats before commensurate matching.
    repeat: list[Annotated[int, Field(ge=1, le=50)]] | None = Field(
        default=None, min_length=2, max_length=2
    )
    #: "auto" or a termination description; the builder owns the vocabulary.
    termination: Optional[str] = Field(default=None, max_length=100)
    #: Passivating species (e.g. "H") or null.
    passivation: Optional[str] = Field(default=None, max_length=100)
    fixed_bottom_layers: Optional[int] = Field(default=None, ge=1, le=100)
    #: Periodicity along (a, b, c) of the component's own cell.
    periodic: Optional[list[bool]] = None
    #: Molecule orientation: "search" or a named orientation.
    orientation: Optional[str] = Field(default=None, max_length=100)
    #: Adsorption site: "search" or a named site.
    site: Optional[str] = Field(default=None, max_length=100)

    @field_validator("miller")
    @classmethod
    def _validate_miller(cls, value: Optional[list[int]]) -> Optional[list[int]]:
        if value is None:
            return value
        return _validate_miller_indices(value)

    @field_validator("periodic")
    @classmethod
    def _validate_periodic(cls, value: Optional[list[bool]]) -> Optional[list[bool]]:
        if value is None:
            return value
        if len(value) != 3:
            raise ValueError("periodic must have exactly 3 entries (a, b, c)")
        return value


class Interface(_Strict):
    """How two stacked components meet. ``between`` ids are checked at the root."""

    between: list[str]
    #: Separation in Angstrom, or "auto" (builder picks, 3.3 A for vdW).
    gap_A: Union[Annotated[float, Field(gt=0)], Literal["auto"]] = "auto"
    #: In-plane fractional shift of the upper component, or "search".
    shift_frac: Union[list[float], Literal["search"]] = "search"
    twist_deg: float = 0.0

    @field_validator("between")
    @classmethod
    def _validate_between(cls, value: list[str]) -> list[str]:
        if len(value) != 2:
            raise ValueError(
                f"interface 'between' must name exactly 2 component ids (got {value!r})"
            )
        return value

    @field_validator("shift_frac")
    @classmethod
    def _validate_shift_frac(
        cls, value: Union[list[float], Literal["search"]]
    ) -> Union[list[float], Literal["search"]]:
        if isinstance(value, list) and len(value) != 2:
            raise ValueError(
                "shift_frac must have exactly 2 in-plane components (got {value!r})"
            )
        return value


class MatchSpec(_Strict):
    """Limits for the commensurate-cell search when stacking components."""

    max_strain_pct: float = Field(default=5.0, gt=0, le=50)
    #: §12: default cap 200 atoms, hard app cap 2000.
    max_atoms: int = Field(default=200, ge=1, le=2000)
    exact_atoms: int | None = Field(default=None, ge=1, le=2000)
    #: Component ids that may be strained to force a match; checked at the root.
    strain_on: list[str] = Field(default_factory=list)


class Stack(_Strict):
    """A (possibly empty) vertical assembly of components, bottom to top."""

    order: list[str] = Field(min_length=1)
    interfaces: list[Interface] = Field(default_factory=list)
    match: MatchSpec = Field(default_factory=MatchSpec)
    vacuum_A: float = Field(default=20.0, gt=0)


class Into(_Strict):
    """Where a placement goes. ``interface`` ids are checked at the root."""

    interface: list[str]

    @field_validator("interface")
    @classmethod
    def _validate_interface(cls, value: list[str]) -> list[str]:
        if len(value) != 2:
            raise ValueError(
                f"placement 'into.interface' must name exactly 2 component ids (got {value!r})"
            )
        return value


class Coverage(_Strict):
    """Adsorbate density."""

    per_cell: int = Field(ge=1, le=256)


class Placement(_Strict):
    """Place a molecule component onto an interface. Ids are checked at the root."""

    component: str
    into: Into
    coverage: Coverage
    #: How many candidate orientations/sites the search may return.
    candidates: Optional[int] = Field(default=None, ge=1, le=1000)


class SublatticeSpec(_Strict):
    """Which crystallographic site gets alloyed."""

    element: str

    @field_validator("element")
    @classmethod
    def _validate_element(cls, value: str) -> str:
        return _normalize_element(value)


class Alloy(_Strict):
    """Substitutional alloy on one component's sublattice. Id checked at the root."""

    component: str
    sublattice: SublatticeSpec
    #: Element -> fraction; keys are normalized and fractions must sum to 1.
    species: dict[str, Annotated[float, Field(gt=0, le=1)]]
    mode: Literal["sqs", "random"]
    n_structures: Optional[int] = Field(default=None, ge=1, le=1000)
    seed_base: Optional[int] = Field(default=None, ge=0)
    shells: Optional[int] = Field(default=None, ge=1, le=10)

    @field_validator("species")
    @classmethod
    def _validate_species(cls, value: dict[str, float]) -> dict[str, float]:
        normalized: dict[str, float] = {}
        for element, fraction in value.items():
            symbol = _normalize_element(element)
            if symbol in normalized:
                raise ValueError(f"duplicate element {symbol!r} in alloy species")
            normalized[symbol] = fraction
        if abs(sum(normalized.values()) - 1.0) > 1e-3:
            raise ValueError(
                "alloy species fractions must sum to 1 (got "
                f"{sum(normalized.values()):.4f})"
            )
        return normalized


class IntentV2(_Strict):
    """Root of the v2 intent (SPEC_STRUCTURES_V2.md §4).

    ``components`` may be empty: a vague request becomes an intent with only a
    ``clarifying_question`` (and low ``confidence``), never a guess.
    """

    schema_version: Literal[2] = 2
    components: list[Component] = Field(default_factory=list, max_length=50)
    stack: Optional[Stack] = None
    placements: list[Placement] = Field(default_factory=list, max_length=50)
    alloys: list[Alloy] = Field(default_factory=list, max_length=50)
    #: v1 builder operations, applied after the v2 assembly (same discriminated union).
    operations: list[Operation] = Field(default_factory=list, max_length=20)
    #: Physicality-check overrides, e.g. {"min_image_distance_A": 10}.
    checks: dict[str, Any] = Field(default_factory=dict)
    output: Output = Field(default_factory=Output)
    assumptions: list[Assumption] = Field(default_factory=list, max_length=20)
    clarifying_question: Optional[ClarifyingQuestion] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_references(self) -> "IntentV2":
        ids = [component.id for component in self.components]
        known = set(ids)
        if len(known) != len(ids):
            duplicates = sorted({cid for cid in ids if ids.count(cid) > 1})
            raise ValueError(
                f"duplicate component id(s): {', '.join(repr(d) for d in duplicates)}"
            )

        if self.stack is not None:
            for cid in self.stack.order:
                if cid not in known:
                    raise ValueError(
                        f"stack.order references unknown component id {cid!r}"
                    )
            for interface in self.stack.interfaces:
                for cid in interface.between:
                    if cid not in known:
                        raise ValueError(
                            f"stack interface references unknown component id {cid!r}"
                        )
            for cid in self.stack.match.strain_on:
                if cid not in known:
                    raise ValueError(
                        f"match.strain_on references unknown component id {cid!r}"
                    )

        for placement in self.placements:
            if placement.component not in known:
                raise ValueError(
                    f"placement references unknown component id {placement.component!r}"
                )
            for cid in placement.into.interface:
                if cid not in known:
                    raise ValueError(
                        f"placement into.interface references unknown component id {cid!r}"
                    )

        for alloy in self.alloys:
            if alloy.component not in known:
                raise ValueError(
                    f"alloy references unknown component id {alloy.component!r}"
                )

        return self


__all__ = [
    "Cell",
    "ELEMENTS",
    "InterstitialOp",
    "Intent",
    "IntentV2",
    "KNOWN_PROTOTYPES",
    "BoxMoleculeOp",
    "Operation",
    "Output",
    "PerturbOp",
    "SlabOp",
    "Source",
    "StrainOp",
    "SubstituteOp",
    "SupercellOp",
    "VacancyOp",
]
