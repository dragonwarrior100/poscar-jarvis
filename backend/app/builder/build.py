"""Build orchestration for the structure builder (task 11c)."""

from __future__ import annotations

import logging
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pymatgen.core import Structure

from app import prototypes, registry, validate
from app.builder.cell_ops import (
    _apply_perturb,
    _apply_strain,
    _apply_supercell,
)
from app.builder.defect_ops import (
    _apply_interstitial,
    _apply_substitute,
    _apply_vacancy,
)
from app.builder.facts import (
    _measured_fact_warnings,
    _measured_facts,
)
from app.builder.molecule_ops import _apply_box_molecule
from app.builder.resolve import _layer_request, resolve_source
from app.builder.slab_ops import _apply_slab
from app.builder.terminations import cleavage_note, termination_request
from app.intent import (
    BoxMoleculeOp,
    Intent,
    IntentV2,
    InterstitialOp,
    Operation,
    PerturbOp,
    SlabOp,
    StrainOp,
    SubstituteOp,
    SupercellOp,
    VacancyOp,
)

log = logging.getLogger(__name__)


#: Upper bound for auto-generated seeds (returned so results are reproducible,
#: AGENTS.md §4: "a fixed seed returned in the response").
_SEED_MAX = 2**32


@dataclass
class BuildOutput:
    """Everything one :func:`build` call produced.

    ``assumptions`` start with the intent's own interpretation notes (shown to
    the user, editable in the UI) followed by builder-added notes (which entry
    was picked, which cell setting, ...) and ending with measured facts
    computed from the final structure (formula, atom count, lattice
    parameters; layer count and vacuum for slabs). ``warnings`` come from
    :mod:`app.validate` plus builder-added notes whenever an intent
    assumption contradicts the measured structure.
    """

    structure: Structure
    mp_id: str | None = None
    assumptions: list[str] = field(default_factory=list)
    seed: int = 0
    warnings: list[str] = field(default_factory=list)
    checks: list[Any] = field(default_factory=list)


def _coerce_intent(intent: Intent | dict[str, Any]) -> Intent:
    """Accept a validated ``Intent`` or a raw dict (validated on the spot)."""
    if isinstance(intent, Intent):
        return intent
    if isinstance(intent, dict):
        return Intent.model_validate(intent)
    raise TypeError(
        f"intent must be an Intent model or dict, got {type(intent).__name__}"
    )


def _coerce_op(op: Operation) -> Operation:
    """Accept an operation model; a raw dict is validated through the union."""
    if isinstance(
        op,
        (
            SupercellOp,
            SlabOp,
            SubstituteOp,
            VacancyOp,
            InterstitialOp,
            StrainOp,
            PerturbOp,
            BoxMoleculeOp,
        ),
    ):
        return op
    if isinstance(op, dict):
        from pydantic import TypeAdapter

        return TypeAdapter(Operation).validate_python(op)
    raise TypeError(f"unsupported operation {op!r}")


def apply_operation(
    structure: Structure, op: Operation | dict[str, Any], rng: random.Random
) -> Structure:
    """Apply one operation, returning a new ``Structure`` (input untouched).

    ``rng`` is the seeded generator shared by the whole build so random ops
    (which site gets a vacancy, which site is doped, which void gets the
    interstitial, how far each atom is perturbed) stay reproducible;
    supercell, slab, strain and box_molecule are deterministic and do not
    draw from it.
    """
    op = _coerce_op(op)
    if not isinstance(structure, Structure):
        raise TypeError(
            f"structure must be a pymatgen Structure, got {type(structure).__name__}"
        )
    if isinstance(op, SupercellOp):
        return _apply_supercell(structure, op)
    if isinstance(op, SlabOp):
        return _apply_slab(structure, op)
    if isinstance(op, SubstituteOp):
        return _apply_substitute(structure, op, rng)
    if isinstance(op, VacancyOp):
        return _apply_vacancy(structure, op, rng)
    if isinstance(op, InterstitialOp):
        return _apply_interstitial(structure, op, rng)
    if isinstance(op, StrainOp):
        return _apply_strain(structure, op)
    if isinstance(op, PerturbOp):
        return _apply_perturb(structure, op, rng)
    if isinstance(op, BoxMoleculeOp):
        return _apply_box_molecule(structure, op)
    raise NotImplementedError(f"op '{op.op}' is not implemented")


def build(
    intent: Intent | IntentV2 | dict[str, Any],
    seed: int | None = None,
    progress: Callable[[str], None] | None = None,
    *,
    uploads: dict[int, Structure] | None = None,
) -> BuildOutput:
    """Build a structure from a validated intent.

    * ``seed`` — ``None`` draws a fresh seed (returned in :attr:`BuildOutput.seed`
      so the caller can reproduce the build); an explicit seed makes every
      random choice downstream reproducible (AGENTS.md §4).
    * ``progress`` — optional ``callback(stage_name)`` for coarse build
      progress (Task 7 streaming). Called with
      ``"querying_materials_project"`` just before source resolution,
      ``"building_lattice"`` right after it, ``"applying_operations"`` before
      the operation list runs and ``"validating"`` before final validation.
      The callback must never raise; when ``None`` (the default) behaviour is
      identical.
    * Operations run **in list order**.
    * Matched v2 stacks also emit ``"matching"`` and report measured
      per-component strains and interface geometry in their build notes.
    * ``assumptions`` are the intent's own notes followed by the builder's
      resolution notes. For molecule sources the boxing assumption reports
      the *effective* padding: the last ``box_molecule`` op's
      ``padding_ang`` if one is present, otherwise the default
      ``prototypes.MOLECULE_PADDING_ANG``. The list ends with **measured
      facts** (formula, atom count, lattice parameters, and — for slabs or
      any structure with > 5 Å vacuum along c — layer count and vacuum)
      computed from the final structure, never copied from the intent.
      Intent assumptions whose stated atom counts, layer counts or vacuum
      contradict the measurement add a warning; the measured value wins.
    * An intent carrying a ``clarifying_question`` is rejected: the question
      must be answered before anything is built (AGENTS.md §4).
    """
    if isinstance(intent, dict) and (
        intent.get("schema_version") == 2 or "components" in intent
    ):
        if "source" in intent:
            raise ValueError("Mixing v1 source and v2 components is not implemented")
        intent = IntentV2.model_validate(intent)
    if not isinstance(intent, IntentV2):
        intent = _coerce_intent(intent)
    if intent.clarifying_question is not None:
        raise ValueError(
            "intent carries a clarifying_question; answer it before building"
        )
    if seed is None:
        seed = random.randrange(_SEED_MAX)
    if not 0 <= seed < _SEED_MAX:
        raise ValueError(f"seed must be in 0..{_SEED_MAX - 1}, got {seed}")
    if isinstance(intent, IntentV2):
        from app.builder.interfaces import assemble

        structure, notes, checks = assemble(intent, progress, uploads)
        return BuildOutput(
            structure=structure,
            seed=seed,
            assumptions=notes,
            warnings=[c.message for c in checks if c.severity == "warning"],
            checks=checks,
        )
    rng = random.Random(seed)

    if progress is not None:
        progress("querying_materials_project")
    structure, mp_id, resolved = resolve_source(intent.source, intent.cell)
    if progress is not None:
        progress("building_lattice")
    if progress is not None:
        progress("applying_operations")
    for op in intent.operations:
        structure = apply_operation(structure, op, rng)
        if isinstance(op, SlabOp) and termination_request(op.termination_hint):
            resolved.append(cleavage_note(structure))

    if intent.source.kind == "molecule":
        # The molecule arrives boxed with the default padding; the final box
        # is set by the last ``box_molecule`` op, if any. Record the
        # effective padding instead of guessing it at resolution time.
        box_ops = [op for op in intent.operations if isinstance(op, BoxMoleculeOp)]
        padding = (
            box_ops[-1].padding_ang if box_ops else prototypes.MOLECULE_PADDING_ANG
        )
        resolved.append(f"Boxed molecule with {padding:g} Å vacuum padding.")

    # Track slab vacuum for final validation
    slab_vacuum_ang = None
    has_slab_op = False
    for op in intent.operations:
        if isinstance(op, SlabOp):
            has_slab_op = True
            slab_vacuum_ang = op.vacuum_ang

    # Validate the final structure with slab_vacuum_ang if any slab op was applied.
    # run_checks (task 12) never raises for what it measures: the builder
    # raises on the first blocking check, derives its warning strings from
    # the non-blocking ones, and stores the full report for the API layer.
    if progress is not None:
        progress("validating")
    # Context for the validate.py checks that depend on intent (task 12):
    # W103 (image separation along non-periodic directions) needs to know
    # which directions are periodic, W105 needs the intended layer count,
    # and W106 fires when the geometry was only estimated/unrelaxed.
    if intent.source.kind == "formula":
        try:
            layer_request = _layer_request(intent.source)
        except ValueError:  # pragma: no cover - malformed layer count
            layer_request = None
            log.warning("layer-request parsing failed; skipping layer checks")
    elif intent.source.kind == "registry" and not registry.is_bulk(intent.source.value):
        layer_request = (1, intent.source.value)
    else:
        layer_request = None
    is_molecule = intent.source.kind == "molecule"
    if is_molecule:
        periodic_flags: list[bool] | None = None
    elif has_slab_op or layer_request is not None:
        periodic_flags = [True, True, False]
    else:
        periodic_flags = [True, True, True]
    intended_layers = layer_request[0] if layer_request is not None else None
    geometry_estimated = intent.source.kind == "prototype" or any(
        "estimated" in note.lower()
        or "unrelaxed" in note.lower()
        or "prototype" in note.lower()
        for note in resolved
    )
    checks = validate.run_checks(
        structure,
        slab_vacuum_ang=slab_vacuum_ang,
        periodic=periodic_flags,
        intended_layers=intended_layers,
        geometry_estimated=geometry_estimated,
    )
    for check in checks:
        if check.severity == "error":
            raise ValueError(check.message)
    warnings = [c.message for c in checks if c.severity != "error"]

    # Measured facts (Task 3): computed from the FINAL structure so reported
    # numbers are never the LLM's guesses. Disagreements with the intent's
    # own assumptions become warnings; the measured value wins.
    measured_notes, measured = _measured_facts(structure, is_slab=has_slab_op)
    resolved.extend(measured_notes)
    warnings.extend(
        _measured_fact_warnings(
            intent.assumptions,
            is_slab=has_slab_op,
            measured=measured,
        )
    )

    assumptions = list(intent.assumptions) + resolved
    log.info(
        "build finished: %s, %d sites, %d ops, seed=%d, mp_id=%s",
        structure.composition.reduced_formula,
        structure.num_sites,
        len(intent.operations),
        seed,
        mp_id,
    )
    return BuildOutput(
        structure=structure,
        mp_id=mp_id,
        assumptions=assumptions,
        seed=seed,
        warnings=warnings,
        checks=checks,
    )
