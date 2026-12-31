"""FastAPI application for POSCAR-JARVIS.

Probes, diagnostics, and the full pipeline (interpret / build / generate /
candidates / download) are implemented. The models in this module are the single
source of truth for the HTTP contract; the TypeScript mirror in frontend/src/api.ts
must be kept in lockstep. Field names, nullability and the `seed` echo are part
of that contract.
"""

import asyncio
import json
import logging
import os
import queue
import re
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException
from fastapi import Path as PathParam
from fastapi import Query as QueryParam
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from pymatgen.io.cif import CifWriter
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from app import builder, llm, mp_client, storage, validate, workflow_checks, workflows
from app.intent import (
    BoxMoleculeOp,
    Intent,
    IntentV2,
    InterstitialOp,
    PerturbOp,
    SlabOp,
    StrainOp,
    SubstituteOp,
    SupercellOp,
    VacancyOp,
)

API_VERSION = "1"

log = logging.getLogger("poscar-jarvis")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "info").upper())


class WorkflowCompression(GZipMiddleware):
    """Compress large workflow reads without touching ZIP downloads or Builder events."""

    async def __call__(self, scope: dict, receive: Callable, send: Callable) -> None:
        path = scope.get("path", "")
        if (
            scope.get("method") == "GET"
            and path.startswith("/api/workflows/")
            and not path.endswith("/bundle")
        ):
            await super().__call__(scope, receive, send)
        else:
            await self.app(scope, receive, send)


app = FastAPI(
    title="POSCAR-JARVIS",
    version="0.1.0",
    description=f"Natural language to validated VASP POSCAR. Wire contract v{API_VERSION}.",
)

app.add_middleware(WorkflowCompression, minimum_size=32_768, compresslevel=1)
app.include_router(workflow_checks.router)
app.include_router(workflows.router)
_DOWNLOAD_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="download")

DEV_MOCK = os.getenv("DEV_MOCK") == "1"

#: Wall-clock budget (seconds) for a single storage read during download.
#: Matches storage._STORAGE_TIMEOUT_S. On timeout the endpoint answers 504
#: ("storage read timed out") so the client can retry; a missing key is 404.
_DOWNLOAD_TIMEOUT_S = 10.0

#: job_id doubles as an S3 path segment, so it must never contain a separator or dots.
JOB_ID_PATTERN = r"^[0-9A-Za-z][0-9A-Za-z_-]{7,63}$"
#: The ``mp-test-`` namespace exists only in DEV_MOCK mode (AGENTS.md §3); in the
#: cluster, only real Materials Project ids are accepted on the wire.
MP_ID_PATTERN = r"^mp-(?:[0-9]{1,7}|test-[0-9]{1,7})$" if DEV_MOCK else r"^mp-[0-9]{1,7}$"

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
Note = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
Narration = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
JobId = Annotated[str, StringConstraints(strip_whitespace=True, pattern=JOB_ID_PATTERN)]
MpId = Annotated[str, StringConstraints(strip_whitespace=True, pattern=MP_ID_PATTERN)]



class ApiModel(BaseModel):
    """Base for every wire model: unknown keys are rejected, never silently dropped."""

    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------------------
# Requests
# --------------------------------------------------------------------------------------


class InterpretRequest(ApiModel):
    text: Text = Field(
        description="What the user typed or said, verbatim.",
        examples=["3x3x1 supercell of anatase TiO2 with one oxygen vacancy"],
    )


class BuildRequest(ApiModel):
    intent: Intent | IntentV2 = Field(description="A previously validated Intent (POST /api/interpret).")
    seed: int | None = Field(
        default=None,
        ge=0,
        le=2**32 - 1,
        description=(
            "Seed for random defect placement. Omit for a fresh seed; the seed actually "
            "used is echoed in BuildResult.seed and can be sent back to reproduce the build."
        ),
    )


class GenerateRequest(ApiModel):
    text: Text = Field(
        description="What the user typed or said, verbatim.",
        examples=["a 12 angstrom thick (1 0 1) slab of rutile TiO2 with 15 angstrom vacuum"],
    )
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)


class RefineRequest(ApiModel):
    """Iterative chat (Task 5): refine the current session's intent, never a new build."""

    text: Text = Field(
        description="The refinement request, e.g. 'make it 4x4x1' or 'add a sulfur vacancy'.",
        examples=["make it 4x4x1"],
    )
    previous_intent: Intent | IntentV2 = Field(
        description="The Intent the current chat session is refining (unchanged source)."
    )
    seed: int | None = Field(
        default=None,
        ge=0,
        le=2**32 - 1,
        description=(
            "Carried for session continuity only; this endpoint never builds. The "
            "client reuses the prior build's seed (a fresh one on 'reroll') when "
            "calling /api/build with the refined intent."
        ),
    )


# --------------------------------------------------------------------------------------
# Responses
# --------------------------------------------------------------------------------------


class LatticeParams(ApiModel):
    a: float = Field(gt=0, description="Angstrom.")
    b: float = Field(gt=0, description="Angstrom.")
    c: float = Field(gt=0, description="Angstrom.")
    alpha: float = Field(gt=0, lt=180, description="Degrees.")
    beta: float = Field(gt=0, lt=180, description="Degrees.")
    gamma: float = Field(gt=0, lt=180, description="Degrees.")


class InterpretResponse(ApiModel):
    intent: Intent | IntentV2
    assumptions: list[Note] = Field(
        description=(
            "Mirrors intent.assumptions, so envelope-only clients do not have to dig into "
            "the intent. Kept identical by the /api/interpret implementation."
        )
    )
    clarifying_question: Question | None = Field(
        description="Set when the interpreter is unsure; the app asks this instead of building."
    )


class RefineResponse(ApiModel):
    """The refined intent plus a short list of what changed (Task 5)."""

    intent: Intent | IntentV2 = Field(description="The updated intent; the source is never switched to a different material.")
    assumptions: list[Note] = Field(description="Mirrors intent.assumptions.")
    clarifying_question: Question | None = Field(
        description=(
            "Set when the refinement could not be applied (e.g. a different material "
            "was named — start a new chat — or the request was unparseable)."
        )
    )
    changes: list[Note] = Field(
        default_factory=list,
        description="One short string per applied modification, e.g. 'supercell 4x4x1 replaces 3x3x1'.",
    )


class BuildResult(ApiModel):
    """Everything the UI needs in one payload (AGENTS.md §8)."""

    job_id: JobId = Field(description="Opaque id, also the download key and S3 path segment.")
    poscar: Annotated[str, StringConstraints(min_length=1)] = Field(
        description="Full POSCAR text; byte-identical to the download payload."
    )
    formula: ShortText = Field(description="Reduced formula of the written structure.")
    nsites: int = Field(ge=1, description="Atom count in the written POSCAR.")
    spacegroup: str | None = Field(
        description=(
            "Spacegroup symbol of the final structure, or null when it is not meaningful "
            "(molecules, heavily perturbed cells)."
        )
    )
    lattice: LatticeParams
    mp_id: MpId | None = Field(
        description="Source Materials Project id, or null for prototypes and molecules."
    )
    assumptions: list[Note] = Field(description="Interpretation notes from the intent.")
    warnings: list[Note] = Field(
        description=(
            "Non-fatal validation findings (shown in amber). Blocking problems abort the "
            "request with 422 instead of being reported here."
        )
    )
    checks: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Validation checks (as_dict list).",
    )
    narration: Narration = Field(description="One or two spoken-style sentences for speechSynthesis.")
    cif: Annotated[str, StringConstraints(min_length=1)] = Field(
        description="CIF for 3Dmol rendering only; the POSCAR is the download artifact."
    )
    seed: int = Field(
        ge=0,
        le=2**32 - 1,
        description="Seed actually used for random choices; send it back to reproduce this structure.",
    )


class Candidate(ApiModel):
    """One Materials Project polymorph, as shown in the candidates picker."""

    mp_id: MpId
    formula: ShortText
    spacegroup: str | None = Field(description="Null when MP has no symmetry analysis for the entry.")
    spacegroup_number: int | None = Field(ge=1, le=230)
    e_above_hull: float | None = Field(description="eV/atom; null when MP has no hull entry.")
    nsites: int = Field(ge=1, description="Atoms in the MP conventional cell.")


# --------------------------------------------------------------------------------------
# Probes
# --------------------------------------------------------------------------------------


def _keys_present() -> bool:
    if DEV_MOCK:
        return True
    return bool(os.getenv("MP_API_KEY")) and bool(os.getenv("ASU_API_KEY"))


@app.get("/healthz", tags=["ops"])
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/readyz", tags=["ops"])
def readyz() -> dict[str, str]:
    if not _keys_present():
        raise HTTPException(status_code=503, detail="missing required API keys")
    return {"status": "ready"}


@app.get("/api/diagnostics", tags=["ops"], summary="Live self-test (run in the cluster)")
def diagnostics() -> dict:
    checks = {}
    mp_id = "mp-test-1" if DEV_MOCK else "mp-149"
    try:
        data = mp_client.fetch_material(mp_id)
        checks["materials_project"] = {
            "ok": True,
            "detail": "fetched " + str(data.get("material_id", mp_id)),
        }
    except Exception as e:  # noqa: BLE001 - diagnostics must report, never raise
        checks["materials_project"] = {"ok": False, "error": str(e)}
    checks["voyager"] = llm.diagnostics_chat()
    checks["s3"] = storage.diagnostics()
    overall = all(isinstance(v, dict) and v.get("ok") is True for v in checks.values())
    return {"ok": overall, "checks": checks}


# --------------------------------------------------------------------------------------
# Pipeline (Phase 1 stubs -- the shapes below are final)
# --------------------------------------------------------------------------------------


@app.post(
    "/api/interpret",
    response_model=InterpretResponse,
    tags=["pipeline"],
    summary="English/voice -> Intent JSON (no structure is built)",
)
def interpret(body: InterpretRequest) -> InterpretResponse:
    try:
        intent = llm.interpret(body.text)
    except llm.LLMError as exc:
        raise HTTPException(status_code=502, detail=llm.model_failure(exc)) from exc
    return InterpretResponse(
        intent=intent,
        assumptions=list(intent.assumptions),
        clarifying_question=intent.clarifying_question,
    )


def _spacegroup_of(structure, intent: Intent | IntentV2):
    if isinstance(intent, Intent) and intent.source.kind == "molecule":
        return None
    if any(isinstance(op, PerturbOp) for op in intent.operations):
        return None
    try:
        return SpacegroupAnalyzer(structure, symprec=0.01).get_space_group_symbol()
    except Exception:  # noqa: BLE001
        return None


def _op_summary(op) -> str:
    if isinstance(op, SupercellOp):
        if isinstance(op.scaling[0], list):
            return "supercell matrix"
        return "supercell " + "x".join(str(x) for x in op.scaling)
    if isinstance(op, SlabOp):
        return (
            f"slab ({' '.join(str(i) for i in op.miller)}) "
            f"{op.min_thickness_ang:g} Å thick, {op.vacuum_ang:g} Å vacuum"
        )
    if isinstance(op, SubstituteOp):
        n = op.count if op.count is not None else f"{op.fraction:g} fraction"
        return f"substitute {op.from_el}->{op.to_el} x{n}"
    if isinstance(op, VacancyOp):
        n = op.count if op.count is not None else f"{op.fraction:g} fraction"
        return f"{n} {op.element} vacancy" if (op.count or 0) == 1 else f"{n} {op.element} vacancies"
    if isinstance(op, InterstitialOp):
        n = op.count if op.count is not None else f"{op.fraction:g} fraction"
        return f"{n} {op.element} interstitial"
    if isinstance(op, StrainOp):
        return f"strain {op.percent} percent"
    if isinstance(op, PerturbOp):
        return f"perturb {op.max_disp_ang:g} Å"
    if isinstance(op, BoxMoleculeOp):
        return f"box with {op.padding_ang:g} Å padding"
    d = op.model_dump() if hasattr(op, "model_dump") else dict(op)
    return str(d)


def _build_summary(intent: Intent, out, spacegroup) -> str:
    parts = []
    src = intent.source
    if src.kind == "mp_id":
        parts.append(f"source mp-id {src.value}")
    elif src.kind == "prototype":
        roles = ", ".join(f"{r}={e}" for r, e in sorted((src.elements_for_prototype or {}).items()))
        parts.append(f"{src.value} prototype ({roles})")
    elif src.kind == "molecule":
        parts.append(f"{src.value} molecule")
    else:
        parts.append(f"{src.value} ({src.kind})")
        if src.polymorph_hint:
            parts.append(f"polymorph {src.polymorph_hint}")
    parts.append(f"cell {intent.cell}")
    if intent.operations:
        parts.append("operations: " + "; ".join(_op_summary(op) for op in intent.operations))
    lattice = out.structure.lattice
    parts.append(
        f"Result: {out.structure.num_sites} atoms, "
        f"{out.structure.composition.reduced_formula}, "
        f"a={lattice.a:.2f} b={lattice.b:.2f} c={lattice.c:.2f} Å"
    )
    if spacegroup:
        parts.append(f"spacegroup {spacegroup}")
    if out.mp_id:
        parts.append(f"mp-id {out.mp_id}")
    warnings = out.warnings or []
    if warnings:
        parts.append("Warnings: " + " | ".join(warnings))
    else:
        parts.append("Warnings: none")
    return ". ".join(parts)


def _dedupe_preserve_order(items):
    """Remove duplicates while preserving order."""
    return list(dict.fromkeys(items))


def _make_build_result(intent: Intent | IntentV2, out, seed_used: int) -> BuildResult:
    structure = out.structure
    spacegroup = _spacegroup_of(structure, intent)
    sd = None
    try:
        sd = validate.selective_dynamics_array(
            structure, intent.output.selective_dynamics, intent.output.fix_fraction
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    coords = intent.output.coords or "direct"
    comment = intent.output.comment or ""
    if isinstance(intent, IntentV2):
        comment = f"JARVIS seed={seed_used} {comment or 'matched interface'}"
    try:
        poscar = validate.write_poscar(
            structure, coords=coords, comment=comment, selective_dynamics=sd
        )
        validate.assert_round_trip(structure, poscar)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    cif = str(CifWriter(structure))
    job_id = uuid.uuid4().hex
    try:
        storage_notice = storage.put_build(
            job_id,
            poscar.encode(),
            json.dumps({"formula": structure.composition.reduced_formula}).encode(),
        )
    except Exception as exc:  # noqa: BLE001 - always return the generated bytes
        log.warning("Builder persistence failed: %s", type(exc).__name__)
        storage_notice = "Storage could not be confirmed. Save the POSCAR from this result."

    narration = f"Done. {structure.composition.reduced_formula}, {structure.num_sites} atoms. Ready to download."
    if isinstance(intent, IntentV2):
        narration = f"Matched stack, {len(structure)} atoms. Review the strain and gap before relaxation."
    elif intent.source.kind != "registry":
        try:
            narration = llm.narrate(_build_summary(intent, out, spacegroup))
        except llm.LLMError as exc:
            log.warning("narration failed (%s)", type(exc).__name__)
    # Defensive: Narration field caps at 1000 chars; long model output must not
    # fail BuildResult validation.
    narration = narration[:1000]

    warnings = _dedupe_preserve_order(out.warnings)
    if storage_notice:
        warnings.append(storage_notice)

    lattice = LatticeParams(
        a=structure.lattice.a,
        b=structure.lattice.b,
        c=structure.lattice.c,
        alpha=structure.lattice.alpha,
        beta=structure.lattice.beta,
        gamma=structure.lattice.gamma,
    )
    return BuildResult(
        job_id=job_id,
        poscar=poscar,
        formula=structure.composition.reduced_formula,
        nsites=structure.num_sites,
        spacegroup=spacegroup,
        lattice=lattice,
        mp_id=out.mp_id,
        assumptions=_dedupe_preserve_order(out.assumptions),
        warnings=warnings,
        checks=[c.as_dict() if hasattr(c, "as_dict") else c for c in (out.checks or [])],
        narration=narration,
        cif=cif,
        seed=seed_used,
    )


@app.post(
    "/api/build",
    response_model=BuildResult,
    tags=["pipeline"],
    summary="Intent JSON -> validated POSCAR",
)
def build_endpoint(body: BuildRequest) -> BuildResult:
    intent = body.intent
    if intent.clarifying_question is not None:
        raise HTTPException(
            status_code=422, detail=f"clarifying_question: {intent.clarifying_question}"
        )
    try:
        out = builder.build(intent, seed=body.seed)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))
    return _make_build_result(intent, out, out.seed)


@app.post(
    "/api/generate",
    response_model=BuildResult,
    tags=["pipeline"],
    summary="interpret + build in one call",
)
def generate(body: GenerateRequest) -> BuildResult:
    try:
        intent = llm.interpret(body.text)
    except llm.LLMError as exc:
        raise HTTPException(status_code=502, detail=llm.model_failure(exc)) from exc
    if intent.clarifying_question is not None:
        raise HTTPException(
            status_code=422, detail=f"clarifying_question: {intent.clarifying_question}"
        )
    try:
        out = builder.build(intent, seed=body.seed)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))
    return _make_build_result(intent, out, out.seed)


@app.post(
    "/api/refine",
    response_model=RefineResponse,
    tags=["pipeline"],
    summary="Refine the current session's intent (interpret-only, never builds)",
)
def refine(body: RefineRequest) -> RefineResponse:
    """Apply a follow-up request to the session's previous intent (Task 5).

    Never builds and never switches the source material: a different material is
    answered with a clarifying question telling the user to start a new chat.
    Random-seed continuity is client-side — the client reuses the prior build's
    seed (fresh on 'reroll') when it POSTs the refined intent to /api/build.
    """
    try:
        intent, changes = llm.refine(body.text, body.previous_intent)
    except llm.LLMError as exc:
        raise HTTPException(status_code=502, detail=llm.model_failure(exc)) from exc
    return RefineResponse(
        intent=intent,
        assumptions=list(intent.assumptions),
        clarifying_question=intent.clarifying_question,
        changes=changes,
    )


# --------------------------------------------------------------------------------------
# Streaming pipeline (Task 7) — Server-Sent Events over the same build path
# --------------------------------------------------------------------------------------


def _streamed_build(
    get_intent: Callable[[], tuple[Intent | IntentV2, list[str]]], seed: int | None
) -> StreamingResponse:
    """Shared SSE pipeline for /api/generate/stream and /api/refine/stream.

    ``get_intent`` runs the "interpreting" stage (``llm.interpret`` or
    ``llm.refine``) and returns the intent and changes or raises. The pipeline
    then builds with ``builder.build(..., progress=emit)`` so the builder's
    stage callbacks stream in real time, and finishes with
    ``_make_build_result`` behind a "writing_poscar" event.

    The whole pipeline runs on a daemon worker thread pushing JSON payloads
    into a :class:`queue.Queue`; the response generator drains the queue, so
    a slow stage never buffers earlier events. Each ``data: {json}\\n\\n``
    event carries ``stage`` and ``elapsed_ms`` — the milliseconds spent in
    the *previous* stage (0 for the first event). Terminal events: ``done``
    (with the full BuildResult under ``result``) or ``error`` (with
    ``error``); the stream always closes after either. A clarifying question
    is reported as an ``error`` event mirroring the non-streaming 422 detail,
    because there is nothing to build yet.
    """
    events: queue.Queue[dict[str, Any] | None] = queue.Queue()
    # Touched only by the worker thread; no lock needed.
    timing = {"last": 0.0, "first": True}

    def emit(stage: str, **extra: Any) -> None:
        now = time.monotonic()
        elapsed_ms = 0 if timing["first"] else round((now - timing["last"]) * 1000, 1)
        timing["first"] = False
        timing["last"] = now
        payload: dict[str, Any] = {"stage": stage, "elapsed_ms": elapsed_ms}
        payload.update(extra)
        events.put(payload)

    def worker() -> None:
        try:
            emit("interpreting")
            intent, changes = get_intent()
            if intent.clarifying_question is not None:
                emit(
                    "error",
                    error=f"clarifying_question: {intent.clarifying_question}",
                )
                return
            out = builder.build(intent, seed=seed, progress=emit)
            emit("writing_poscar")
            result = _make_build_result(intent, out, out.seed)
            emit("done", result=result.model_dump(mode="json"),
                 intent=intent.model_dump(mode="json"), changes=changes)
        except llm.LLMError as exc:
            emit("error", error=llm.model_failure(exc))
        except HTTPException as exc:
            emit("error", error=str(exc.detail))
        except Exception as exc:  # noqa: BLE001 - the stream must report, never hang
            log.warning("streaming build failed: %s", exc)
            emit("error", error=str(exc))
        finally:
            events.put(None)

    def stream():
        threading.Thread(target=worker, daemon=True, name="poscar-stream").start()
        while True:
            item = events.get()
            if item is None:
                return
            yield f"data: {json.dumps(item)}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.post(
    "/api/generate/stream",
    tags=["pipeline"],
    summary="interpret + build in one call, streaming stage events (SSE)",
)
def generate_stream(body: GenerateRequest) -> StreamingResponse:
    """Same pipeline as /api/generate with live progress over SSE.

    Events: interpreting, querying_materials_project, building_lattice,
    applying_operations, validating, writing_poscar, then done (with the
    full BuildResult) or error. Accepts the same body as /api/generate.
    """

    def get_intent() -> tuple[Intent | IntentV2, list[str]]:
        return llm.interpret(body.text), []

    return _streamed_build(get_intent, body.seed)


@app.post(
    "/api/refine/stream",
    tags=["pipeline"],
    summary="refine the session intent and build it, streaming stage events (SSE)",
)
def refine_stream(body: RefineRequest) -> StreamingResponse:
    """Same pipeline as /api/refine followed by a build, streamed over SSE.

    The refined Intent is built in the same request; a clarifying question
    (different material, unparseable request) is an ``error`` event — nothing
    is built. Accepts the same body as /api/refine; ``seed`` is used for the
    build exactly as in /api/build.
    """

    def get_intent() -> tuple[Intent | IntentV2, list[str]]:
        return llm.refine(body.text, body.previous_intent)

    return _streamed_build(get_intent, body.seed)


@app.get(
    "/api/candidates",
    response_model=list[Candidate],
    tags=["data"],
    summary="Materials Project polymorphs for a formula",
)
def candidates(
    formula: Annotated[
        str, QueryParam(min_length=1, max_length=200, description="Formula, e.g. TiO2", examples=["TiO2"])
    ],
) -> list[Candidate]:
    try:
        rows = mp_client.search_materials(formula)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=str(exc))
    result = []
    for row in rows:
        result.append(
            Candidate(
                mp_id=row["mp_id"],
                formula=row["formula"],
                spacegroup=row.get("spacegroup"),
                spacegroup_number=row.get("spacegroup_number"),
                e_above_hull=row.get("e_above_hull"),
                nsites=row.get("nsites", 1) or 1,
            )
        )
    return result


@app.get(
    "/api/download/{job_id}",
    response_class=PlainTextResponse,
    response_model=None,
    tags=["data"],
    summary="Download the POSCAR for a finished build",
)
async def download(
    job_id: Annotated[
        str,
        PathParam(
            min_length=8,
            max_length=64,
            pattern=JOB_ID_PATTERN,
            description="job_id from BuildResult.",
        ),
    ],
) -> PlainTextResponse:
    async def _load(key: str) -> bytes | None:
        """Fetch a storage key with a hard wall-clock budget; None == missing.

        A timeout (either the endpoint's own asyncio deadline or the storage
        layer's wall-clock budget surfacing as StorageTimeout) becomes a 504:
        the object may well exist, storage just did not answer in time. Any
        other storage failure is logged sanitized and treated as a miss so
        the caller answers 404.
        """
        try:
            return await asyncio.wait_for(
                asyncio.get_running_loop().run_in_executor(
                    _DOWNLOAD_POOL, lambda: storage.get(key, skip_local=True)
                ),
                timeout=_DOWNLOAD_TIMEOUT_S,
            )
        except (TimeoutError, storage.StorageTimeout):
            log.warning("storage read timed out after %.1fs", _DOWNLOAD_TIMEOUT_S)
            raise HTTPException(status_code=504, detail="storage read timed out")
        except Exception as exc:  # noqa: BLE001 - storage failure == missing key
            log.warning("storage read failed, treating as missing: %s", type(exc).__name__)
            return None

    local_timeout = False

    async def _local(key: str) -> bytes | None:
        # Avoid queueing a local hit behind unrelated, stalled S3 downloads.
        nonlocal local_timeout
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(storage.get_local, key), storage._LOCAL_BUDGET_S + 0.25
            )
        except (TimeoutError, storage.StorageTimeout):
            local_timeout = True
            return None
        except OSError:
            return None

    key = f"poscars/{job_id}/POSCAR"
    poscar = await _local(key)
    if poscar is None:
        poscar = await _load(key)
    if poscar is None:
        if local_timeout:
            raise HTTPException(status_code=504, detail="storage read timed out")
        raise HTTPException(status_code=404, detail="unknown or expired job_id")

    # Missing filename metadata must never cost another S3 call or turn a hit into a 504.
    formula = "structure"
    meta = None if local_timeout else await _local(f"poscars/{job_id}/meta.json")
    if meta:
        try:
            label = json.loads(meta)["formula"]
            if isinstance(label, str) and re.fullmatch(r"[A-Za-z0-9().+-]{1,160}", label):
                formula = label
        except (KeyError, TypeError, ValueError):
            pass
    filename = f"POSCAR_{formula}_{job_id}"
    return PlainTextResponse(
        poscar, headers={"Content-Disposition": f'attachment; filename="{filename}"'}
    )


static_dir = Path(__file__).resolve().parent / "static"
if static_dir.is_dir():
    app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")
