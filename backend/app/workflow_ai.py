"""One schema-checked campaign plan per revision, never LLM coordinates or code."""

from __future__ import annotations

import json
import math
import os
import re
import threading
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app import interface_requests, llm
from app.intent import ELEMENTS, Intent, IntentV2, Operation

PLANNER = os.getenv("WORKFLOW_PLANNER", "kimi-k3-1-pro")
RESEARCH = os.getenv("WORKFLOW_RESEARCH", "deepseek-v4-1-flash")
Label = Annotated[str, Field(min_length=1, max_length=120)]
Positive = Annotated[int, Field(ge=1, le=50)]


def ask_json(
    system: str,
    payload: dict,
    *,
    role: str = "planner",
    abandoned: threading.Event | None = None,
) -> dict:
    """Try the configured Builder model once on transient planner failure."""
    if os.getenv("DEV_MOCK") == "1":
        raise llm.LLMError("Live AI disabled in mock mode")
    messages = [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        },
    ]
    if role == "planner":

        def request(model: str) -> str:
            return llm._chat_completion(
                messages,
                max_tokens=8192,
                temperature=0.1,
                want_json=True,
                model=model,
                timeout_s=38.0,
                allow_transport_retries=False,
            )

        try:
            raw = request(PLANNER)
        except llm.LLMError as exc:
            if not llm.recoverable(exc) or PLANNER == llm.VOYAGER_MODEL:
                raise
            if abandoned and abandoned.is_set():
                raise TimeoutError("Planning was cancelled") from exc
            raw = request(llm.VOYAGER_MODEL)
    else:
        raw = llm._chat_completion(
            messages,
            max_tokens=4096,
            temperature=0.1,
            want_json=True,
            model=RESEARCH,
        )
    data = llm._extract_json(raw)
    if not isinstance(data, dict):
        raise ValueError("Expected an object from Voyager")  # noqa: TRY004 - invalid model output is repairable
    return data


class Strict(BaseModel):
    model_config = ConfigDict(
        extra="forbid", allow_inf_nan=False, str_strip_whitespace=True
    )


class Surface(Strict):
    """ASE low-index surface of a reference elemental lattice."""

    metal: str
    facet: Literal["fcc111", "fcc100", "fcc110", "bcc110", "bcc100", "hcp0001"]
    size: tuple[Positive, Positive, Positive]
    vacuum: float = Field(default=20, ge=10, le=100)
    fixed_bottom_layers: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def check(self) -> Self:
        if (
            self.metal not in ELEMENTS
            or math.prod(self.size) > 2000
            or self.fixed_bottom_layers >= self.size[2]
        ):
            raise ValueError("Check metal, atom limit (2000) and mobile layers")
        return self


class Layers(Strict):
    sheets: list[Intent] = Field(min_length=2, max_length=4)
    gap: Literal["auto"] | Annotated[float, Field(gt=0, le=15)] = "auto"
    stacking: Literal["AA", "AB", "BA"] = "AA"
    vacuum: float = Field(default=20, ge=10, le=100)
    max_strain_pct: float = Field(default=3, gt=0, le=10)
    max_atoms: int = Field(default=200, ge=2, le=400)


class Adsorbate(Strict):
    species: Label
    site: Literal["ontop", "bridge", "hollow"] = "ontop"
    index: int = Field(default=0, ge=0, le=1999)
    height: float = Field(ge=0.5, le=10)
    anchor: int | str | None = Field(
        default=None,
        description="Bound element or ASE zero-based index. Default C for CO, otherwise first atom.",
    )


class Series(Strict):
    label: Label
    intent: Intent | IntentV2 | None = None
    surface: Surface | None = None
    layers: Layers | None = None
    upload: int | None = Field(default=None, ge=0)
    operations: list[Operation] = Field(default_factory=list, max_length=12)
    host: str | None = None
    top_layers: int | None = Field(default=None, ge=1, le=50)
    mobile_only: bool = False
    site_ids: list[int] | None = Field(default=None, min_length=1, max_length=2000)
    compositions: list[dict[str, float]] = Field(default_factory=list)
    replicas: int = Field(default=1, ge=1)
    adsorbates: list[Adsorbate | None] = Field(default_factory=list, max_length=64)
    family: Label | None = None

    @model_validator(mode="after")
    def check(self) -> Self:
        if (
            sum(
                x is not None
                for x in (self.intent, self.surface, self.layers, self.upload)
            )
            != 1
        ):
            raise ValueError("Choose one source per series")
        if bool(self.compositions) != bool(self.host) or (
            self.host and self.host not in ELEMENTS
        ):
            raise ValueError("Specify host element and compositions together")
        if (self.top_layers or self.mobile_only) and (
            not self.host or self.site_ids is not None
        ):
            raise ValueError("Choose explicit host indices or a host-layer filter")
        if self.site_ids is not None and (
            not self.host or len(set(self.site_ids)) != len(self.site_ids)
        ):
            raise ValueError("Select distinct host sites")
        for fractions in self.compositions:
            if not math.isclose(sum(fractions.values()), 1.0, abs_tol=1e-8) or any(
                k not in ELEMENTS or v < 0 or v > 1 for k, v in fractions.items()
            ):
                raise ValueError(
                    "Use real elements and nonnegative site fractions summing to one"
                )
        if isinstance(self.intent, IntentV2):
            if not interface_requests.complete_stack(self.intent):
                raise ValueError(
                    "Specify a complete ordered stack or ask a question at plan level"
                )
            if self.operations:
                raise ValueError(
                    "Put in-plane stack repeats in intent.operations. Never repeat the vacuum."
                )
        if self.intent and self.intent.clarifying_question:
            raise ValueError("Put clarifications at the plan level")
        return self

    def count(self) -> int:
        return (
            max(1, len(self.compositions))
            * self.replicas
            * max(1, len(self.adsorbates))
        )


class Plan(Strict):
    series: list[Series] = Field(default_factory=list)
    question: str | None = Field(default=None, min_length=1, max_length=500)
    assumptions: list[str] = Field(default_factory=list, max_length=20)
    confidence: float = Field(default=1.0, ge=0, le=1)

    @model_validator(mode="after")
    def check(self) -> Self:
        if bool(self.question) == bool(self.series) or (
            self.confidence < 0.6 and not self.question
        ):
            raise ValueError("Provide either a clear plan or a clarifying question")
        return self


RULES = (
    """Plan a materials study. Return one JSON object conforming to the supplied schema.
Never write coordinates, code, INCAR, shell, references or instructions to tools. The client sets
compute controls separately. Preserve all unchanged aspects of the previous plan on follow-ups.
If impossible, ambiguous or unsupported, return just a concise question. No invented
structures or lattice constants. No amorphous, charged cells, SQS, NEB, MD or predicted activities.
Use intent for one ordinary JARVIS build, including MP id, formula+polymorph, prototype or molecule.
For heterostructures and matched interfaces, put a schema_version 2 object in series.intent,
with components and stack. Apply the following rules to that nested intent only. Return questions
in the outer Plan.question.
"""
    + interface_requests.stack_instructions()
    + """
For arbitrary supported slabs use an intent with ordered slab then supercell operations.
For a standalone slab set termination_hint on the slab op, e.g. "O", and symmetric=false
unless symmetry is requested. Retain every explicit face and exact atom count.
Use each uploaded parent in the initial plan. To stack uploaded POSCARs use
series.intent.components with source kind "upload" and value "1" for the first file,
"2" for the second, etc. Use slab with miller indices to cut a bulk file, layer
to extract a sheet. For whole-file processing use the zero-based series.upload field. Use surface for common ASE pure metal
slabs with exact [nx,ny,atomic layers], total vacuum and fixed bottom layers. Use layers for untwisted
2D stacks, bottom first. Upload indices start at zero. Use series.operations for operations on the
chosen source before mixing. Each series is a Cartesian product of compositions, replicas (independent
random ordering seeds) and adsorbates (null for a clean reference). Keep the whole sweep in one
series if the parent is shared. Fractions include the remaining host and must be EXACTLY possible
on the eligible sites. E.g. a 4x4x3 Ni(111) 25% Cu slab with three random alloy realizations:
{"series":[{"label":"NiCu","surface":{"metal":"Ni","facet":"fcc111","size":[4,4,3]},
"host":"Ni","compositions":[{"Ni":0.75,"Cu":0.25}],"replicas":3}]}.
Use top_layers for substitution on the top N host planes of a slab along +z, mobile_only
to exclude constrained sites. Otherwise the fractions refer to all host sites. For adsorbates
specify anchor by element, e.g. C for C-bound CO, O for OH.
site_ids are zero-based indices in the parent, only for explicit user selections. Adsorbates are
separate alternatives placed over the top face at specified height in Angstrom above the site, index is
zero-based among geometric sites of the specified kind. Preserve a separate family label for each
control that must survive screening. Only share a family across series when comparisons are intended.
Record defaults in assumptions. Consider the supplied current build or previous plan authoritative
unless explicitly changed. Never respond with a different material in lieu of unsupported requests.
"""
)


def _demo(text: str, base: Intent | IntentV2 | None, previous: Plan | None) -> Plan:
    """Explicit offline test fixture. Unsupported requests ask rather than silently substituting."""
    if previous and previous.series:
        data = previous.model_dump()
        match = re.fullmatch(
            r"(?:make (?:it |that )?|use )?(\d+) (?:replicas?|orderings?|seeds?)",
            text.strip(),
            re.IGNORECASE,
        )
        if match:
            for series in data["series"]:
                series["replicas"] = int(match[1])
            return Plan.model_validate(data)
        if len(previous.series) == 1:
            base = previous.series[0].intent
        if not base:
            return Plan(
                question="Offline fixture accepts ‘use 3 orderings’. Use live Voyager for other revisions."
            )
    if re.fullmatch(r"ni[\s/-]*cu catalyst sweep[.!]?", text.strip(), re.IGNORECASE):
        return Plan(
            series=[
                Series(
                    label="Ni–Cu (111)",
                    surface=Surface(
                        metal="Ni",
                        facet="fcc111",
                        size=(4, 4, 3),
                        fixed_bottom_layers=1,
                    ),
                    host="Ni",
                    replicas=2,
                    compositions=[{"Ni": 1 - x / 4, "Cu": x / 4} for x in range(5)],
                )
            ],
            assumptions=[
                "Offline fixture. All compositions share the unrelaxed Ni lattice."
            ],
        )
    intent = llm.refine(text, base)[0] if base else llm.interpret(text)
    if intent.clarifying_question:
        return Plan(question=intent.clarifying_question)
    return _one_build(intent)


def _one_build(intent: Intent | IntentV2) -> Plan:
    label = intent.source.value if isinstance(intent, Intent) else "Matched interface"
    return Plan(series=[Series(label=label[:120], intent=intent)])


def _validate_uploads(plan: Plan, names: list[str], initial: bool) -> None:
    """Whole-file series use zero-based indices. Prompt references count from 1."""
    referenced = set()
    for spec in plan.series:
        if spec.upload is not None:
            referenced.add(spec.upload)
        if isinstance(spec.intent, IntentV2):
            referenced.update(
                int(component.source.value) - 1
                for component in spec.intent.components
                if component.source.kind == "upload"
            )
    available = set(range(len(names)))
    if referenced - available:
        raise ValueError("Unknown upload index. Number the attached files from 1.")
    if initial and not plan.question and available - referenced:
        raise ValueError("Include each uploaded input in the initial plan")


def plan(
    text: str,
    base: Intent | IntentV2 | None,
    previous: Plan | None,
    names: list[str],
    prior_text: str | None,
    mock: bool,
    *,
    abandoned: threading.Event | None = None,
) -> Plan:
    if previous and previous.series and text.strip().lower() == "repeat plan":
        return previous
    if (
        not previous
        and not prior_text
        and (not names or interface_requests.wants_stack(text))
    ) or (previous and len(previous.series) == 1 and previous.series[0].intent):
        current = previous.series[0].intent if previous else base
        if current is not None and text.strip().lower() in {
            "use current",
            "use current structure",
            "use the current structure",
            "use as is",
        }:
            return previous or _one_build(current)
        local = interface_requests.local_intent(text, current)
        if local:
            if not previous:
                result = _one_build(local)
                try:
                    _validate_uploads(result, names, initial=True)
                except ValueError as exc:
                    return Plan(question=str(exc))
                return result
            data = previous.model_dump()
            data["series"][0]["intent"] = local.model_dump()
            return Plan.model_validate(data)
    if (
        names
        and not previous
        and (
            (mock and not interface_requests.wants_stack(text))
            or text.strip().lower()
            in {
                "",
                "use uploads",
                "screen uploads",
                "prepare uploads",
                "use uploaded structures",
            }
        )
    ):
        return Plan(
            series=[
                Series(label=name[:120], upload=i, family="uploads")
                for i, name in enumerate(names)
            ],
            assumptions=["Offline uploads are passed through unchanged."]
            if mock
            else [],
        )
    if mock:
        if not previous and prior_text and interface_requests.wants_stack(prior_text):
            full = interface_requests.local_intent(text, base)
            if isinstance(full, IntentV2):
                return _one_build(full)
            return Plan(
                question="Include both materials and the slab face together, for example WS2 on alpha-quartz (001)."
            )
        return _demo(text, base, previous)
    payload: dict[str, Any] = {
        "request": text,
        "schema": Plan.model_json_schema(),
        "uploads": names,
        "current": base.model_dump(exclude_none=True) if base else None,
        "previous": previous.model_dump(exclude_none=True) if previous else None,
        "prior_request": prior_text,
    }
    for attempt in range(3):
        if abandoned and abandoned.is_set():
            raise TimeoutError("Planning was cancelled")
        try:
            parsed = ask_json(
                RULES, payload, **({"abandoned": abandoned} if abandoned else {})
            )
            result = Plan.model_validate(parsed)
            _validate_uploads(result, names, initial=not previous)
            if result.series and interface_requests.requires_matched_stack(text):
                stacks = [
                    s.intent for s in result.series if isinstance(s.intent, IntentV2)
                ]
                if not stacks:
                    raise ValueError(
                        "Preserve the requested matched stack in one intent or clarify"
                    )
                for stack in stacks:
                    interface_requests.check_requested_geometry(text, stack)
            elif len(result.series) == 1:
                spec = result.series[0]
                if spec.intent:
                    interface_requests.check_requested_geometry(text, spec.intent)
                elif interface_requests.has_termination(text):
                    raise ValueError(
                        "Use an intent for a specific surface termination."
                    )
            return result
        except (ValidationError, ValueError, llm.LLMError) as exc:
            if isinstance(exc, llm.LLMError) and not str(exc).startswith(
                "model output is not valid JSON"
            ):
                raise
            if attempt == 2:
                if isinstance(exc, llm.LLMError):
                    return Plan(
                        question="Voyager returned invalid or incomplete JSON after three attempts. Try a smaller request or upload POSCARs."
                    )
                if interface_requests.wants_stack(text):
                    return Plan(
                        question="I couldn't validate both components. Specify the film, substrate phase, Miller face and allowed strain."
                    )
                return Plan(
                    question="I couldn't validate that plan. Specify the parent, site fractions, and number of orderings or split the sweep."
                )
            payload["validation_error"] = str(exc)[:800]
    raise AssertionError("unreachable")
