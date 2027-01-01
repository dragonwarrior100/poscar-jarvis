"""Private single-user batch workspace. The remote compute boundary is Gaudi Studio."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import os
import re
import secrets
import threading
import time
import uuid
import zipfile
from collections.abc import Callable, Iterable, Iterator, Mapping, MutableMapping
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from queue import Empty, SimpleQueue
from typing import Annotated, Literal, Self

from fastapi import APIRouter, HTTPException, UploadFile
from fastapi.responses import FileResponse
from filelock import FileLock, Timeout
from pydantic import ConfigDict, Field, StringConstraints, model_validator
from pymatgen.io.cif import CifWriter
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from app import (
    alloy_sweep,
    gaudi,
    literature,
    llm,
    material_tools,
    relaxation_review,
    validate,
    vasp_prep,
    workflow_ai,
)
from app import campaign_structures as structures
from app.intent import Intent, IntentV2
from app.workflow_ai import Plan, Strict

router = APIRouter(prefix="/api/workflows", tags=["workflows"])
log = logging.getLogger(__name__)
ROOT = Path(os.getenv("WORKFLOW_DIR", "/tmp/poscar-jarvis-workflows"))
RUNS = ThreadPoolExecutor(max_workers=1, thread_name_prefix="campaign")
SLOTS = threading.BoundedSemaphore(8)
PLANNING = ThreadPoolExecutor(max_workers=1, thread_name_prefix="planner")
PLAN_TIMEOUT = 90.0
RESEARCH = ThreadPoolExecutor(max_workers=1, thread_name_prefix="literature")
ID = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]
CASE = Annotated[str, StringConstraints(pattern=r"^c[0-9]{4,}$")]
ACTIVE = {"queued", "running"}
STAGER = Path(__file__).resolve().parents[2] / "scripts" / "jarvis_stage.py"
if not STAGER.is_file():
    STAGER = Path(__file__).resolve().parent.parent / "scripts" / "jarvis_stage.py"


class Upload(Strict):
    name: str = Field(min_length=1, max_length=240)
    poscar: str = Field(min_length=1, max_length=500_000)

    # SHA-256 and atom order must refer to the actual uploaded bytes.
    model_config = ConfigDict(str_strip_whitespace=False)


class Request(Strict):
    text: str = Field(min_length=1, max_length=4000)
    parent_id: ID | None = None
    base: Intent | IntentV2 | None = None
    inputs: list[Upload] = Field(default_factory=list)
    seed: int | None = Field(default=None, ge=0, lt=2**32)
    mode: Literal["off", "screen", "relax"] = "off"
    cell: Literal["fixed", "bulk"] = "fixed"
    model: Literal["matpes", "omat", "surface", "molecule", "r2scan"] = "matpes"
    research: bool = True
    # Archived requests used the two-stage review without a mode selector.
    research_mode: Literal["vasp", "legacy"] = "legacy"
    restage: bool = False
    settings: vasp_prep.Settings = Field(default_factory=vasp_prep.Settings)
    profiles: list[vasp_prep.Profile] = Field(default_factory=list, max_length=32)
    keep: int = Field(default=5, ge=1, le=100)
    batch: int = Field(default=3, ge=1, le=16)
    auto_batch: bool = False
    fmax: float = Field(default=0.05, ge=0.005, le=1)

    @model_validator(mode="after")
    def check(self) -> Self:
        if sum(len(u.poscar.encode()) for u in self.inputs) > 32 * 1024**2:
            raise ValueError("Split inputs into batches smaller than 32 MiB")
        if self.cell == "bulk" and self.model in {"surface", "molecule"}:
            raise ValueError("Surface and molecule models require fixed cells")
        if self.base and (self.inputs or self.parent_id):
            raise ValueError("Choose either a current build or a batch")
        if self.parent_id and self.inputs:
            raise ValueError("Use a new workflow for replacement uploads")
        if len({p.name for p in self.profiles}) != len(self.profiles):
            raise ValueError("Use distinct profile names")
        return self


def _save(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf8"
    )
    tmp.replace(path)


def _load(path: Path) -> dict:
    if not path.is_file():
        raise HTTPException(404, "Run or candidate not found")
    return json.loads(path.read_text(encoding="utf8"))


# A switch in storage strategy, never a limit on the number of structures.
DISK_CASES = 20_000


class _CaseIndex(MutableMapping[str, dict]):
    """Index committed case files in insertion order, leaving the heavy data on disk."""

    def __init__(self, folder: Path, *, original: bool):
        self.folder = folder
        self.original = original
        self.ids: dict[str, None] = {}

    def __getitem__(self, key: str) -> dict:
        if key not in self.ids:
            raise KeyError(key)
        data = _load(self.folder / (key + ".json"))
        if self.original:
            data["poscar"] = data.pop("original")
            for name in ("mlip", "stage", "vasp"):
                data.pop(name, None)
        return data

    def __setitem__(self, key: str, value: dict) -> None:
        # Writers atomically save first so that a failed write never enters the index.
        self.ids[key] = None

    def __delitem__(self, key: str) -> None:
        del self.ids[key]

    def __contains__(self, key: object) -> bool:
        return key in self.ids

    def __len__(self) -> int:
        return len(self.ids)

    def __iter__(self) -> Iterator[str]:
        return iter(self.ids)


def _queries(
    cases: Mapping[str, dict], plan: Plan, stop: Callable[[], None] | None = None
) -> list[str]:
    """Public search contains only element symbols, formulas and fixed terms."""
    by_system = {}
    for i, case in enumerate(cases.values()):
        if stop and i % 256 == 0:
            stop()
        elements = tuple(sorted(set(case["poscar"].splitlines()[5].split())))
        by_system.setdefault(elements, case["formula"])
    queries = []
    for spec in plan.series:
        if spec.compositions or spec.grid:
            alloy = sorted(
                spec.grid.elements
                if spec.grid
                else {el for mix in spec.compositions for el in mix}
            )
            queries.append(" ".join(alloy) + " alloy catalyst DFT")
    systems = sorted(by_system, key=len, reverse=True)
    queries.extend(by_system[key] + " density functional theory" for key in systems)
    queries.extend(" ".join(key) + " VASP" for key in systems)
    return list(dict.fromkeys(queries))[:4]


def _method_queries(
    rows: list[dict], plan: Plan, stop: Callable[[], None]
) -> tuple[list[list[str]], tuple[str, ...]]:
    """Sample verified chemical systems, never uploaded names, comments or prompts.

    A whole grid can contain hundreds of thousands of formulas. Keep one simple
    representative per system using the reduced formulas already in the index.
    """
    systems: dict[tuple[str, ...], str] = {}
    for i, row in enumerate(rows):
        if i % 256 == 0:
            stop()
        if formula := row.get("formula"):
            elements = tuple(sorted(set(re.findall(r"[A-Z][a-z]?", formula))))
            if elements and (
                elements not in systems or len(formula) < len(systems[elements])
            ):
                systems[elements] = formula
    by_size = sorted(systems, key=len, reverse=True)
    common: tuple[str, ...] = ()
    mixtures = {
        tuple(
            sorted(
                s.grid.elements if s.grid else {e for c in s.compositions for e in c}
            )
        )
        for s in plan.series
    }
    # A shared recipe may cover endpoints as well as interior compositions.
    # Include other elements from the actual material, e.g. an oxide support.
    sweep = any(s.grid or len(s.compositions) > 1 for s in plan.series)
    if len(mixtures) == 1 and () not in mixtures and sweep:
        common = tuple(sorted({e for system in by_size for e in system}))
    # The first two terms receive open-access full text searches. Give every
    # independent system a turn there, plus up to two family searches. One
    # homogeneous alloy sweep shares a single study across all its endpoints.
    groups = (
        [by_size] if common else [by_size[i : i + 2] for i in range(0, len(by_size), 2)]
    )
    studies = []
    for group in groups:
        terms = [" ".join(common) + " alloy VASP"] if len(common) > 1 else []
        terms.extend(systems[key] + " VASP" for key in group)
        terms.extend(" ".join(key) + " VASP" for key in group)
        studies.append(list(dict.fromkeys(t for t in terms if len(t) <= 140))[:4])
    return studies, common


def _merge_evidence(state: dict, evidence: dict) -> str:
    """Each study cites from [1]. Keep one source index across the UI and export."""
    papers = list(state["papers"])
    known = {(p["id"], p["summary"]): n for n, p in enumerate(papers, 1)}
    refs = {}
    for n, paper in enumerate(evidence["papers"], 1):
        key = (paper["id"], paper["summary"])
        if key not in known:
            known[key] = len(papers) + 1
            papers.append({**paper, "reference": known[key]})
        refs[n] = known[key]
    review = re.sub(
        r"\[(\d{1,5})\]",
        lambda m: f"[{refs.get(int(m[1]), m[1])}]",
        evidence["review"],
    )
    if "settings_evidence" in evidence:
        # Keep machine-readable citations aligned if a source was deduplicated.
        records = [
            {**record, "reference": refs[record["reference"]]}
            for record in evidence["settings_evidence"]
            if isinstance(record, dict)
            and type(record.get("reference")) is int
            and record["reference"] in refs
        ]
        state.setdefault("settings_evidence", []).extend(records)
    queries = list(dict.fromkeys([*state.get("queries", []), *evidence["queries"]]))
    state.update(papers=papers, queries=queries)
    return review


class Cancelled(Exception):
    pass


def _message(exc: Exception) -> str:
    if isinstance(exc, (gaudi.StudioHTTPError, gaudi.StudioTransportError)):
        # Only these wrappers construct their message entirely from trusted text.
        return str(exc)
    if isinstance(exc, (ValueError, TimeoutError)) and not isinstance(
        exc, json.JSONDecodeError
    ):
        return str(exc)[:450]
    if isinstance(exc, llm.LLMError):
        return llm.model_failure(exc)
    # Do not return raw transport errors, URLs, script bodies or service responses.
    return f"{type(exc).__name__}. Check configured services and input files."


def _studio_files(cases: Mapping[str, dict], cell: str) -> Iterator[tuple[str, str]]:
    for cid, case in cases.items():
        yield from gaudi.files_for({cid: case}, cell).items()


def _bundle(
    folder: Path,
    state: dict,
    details: Mapping[str, dict],
    files: Iterable[tuple[str, str]],
) -> None:
    """Write separate trees for Studio, all geometries and selected VASP starts."""
    index = io.StringIO()
    columns = [
        "id",
        "label",
        "formula",
        "nsites",
        "status",
        "selection",
        "group",
        "energy_eV",
        "delta_eV",
        "profile",
        "error",
    ]
    writer = csv.DictWriter(index, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for row in state["cases"]:
        writer.writerow(
            {
                k: "'" + v
                if isinstance(v, str) and v.lstrip().startswith(("=", "@", "+", "-"))
                else v
                for k, v in row.items()
            }
        )
    tmp = folder / "bundle.tmp"
    with zipfile.ZipFile(
        tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3
    ) as z:

        def put(path: str, obj: dict) -> None:
            z.writestr(
                path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
            )

        put("workflow.json", state)
        z.writestr("cases.csv", index.getvalue())
        if STAGER.is_file():
            z.write(STAGER, "jarvis_stage.py")
        z.writestr(
            "README.txt",
            "studio/ is the input for Gaudi Studio. Archive all/ for reproducibility.\n"
            "VASP/ contains selected starting geometries only. A partial, review or failed result may have none.\n"
            "POTCAR.spec lists required PAW labels in order. No licensed potential is included.\n"
            "See all/<id>/recommendation.json for settings and source numbers in review.md.\n"
            "Verify any submit.sh draft against local resources, modules and queue policies.\n"
            "Inspect warnings and convergence. On the cluster, run python3 jarvis_stage.py VASP --potentials /path/to/potpaw_PBE --check\n"
            "Remove --check to assemble potentials. Submission also requires --submit --trusted /path/to/approved/scripts\n"
            "Compare MLIP energies only inside one group. DFT verification remains necessary.\n",
        )
        z.writestr(
            "review.md",
            state["review"]
            + "\n\n"
            + "\n".join(
                f"[{n}] {p['title']} ({p.get('year') or 'n.d.'}) {p['url']}\n"
                f"{p['summary']}\n"
                for n, p in enumerate(state["papers"], 1)
            ),
        )

        def small_file(path: str, text: str) -> None:
            # Deflating thousands of tiny entries can cost more than it saves.
            codec = zipfile.ZIP_STORED if len(text) <= 64 else zipfile.ZIP_DEFLATED
            z.writestr(path, text, compress_type=codec)

        for name, value in files:
            small_file("studio/" + name, value)
        last_deck = None
        recommendation = ""
        for cid, detail in details.items():
            root = "all/" + cid + "/"
            z.writestr(root + "POSCAR.original", detail["original"])
            z.writestr(root + "POSCAR", detail["poscar"])
            put(
                root + "record.json",
                {
                    k: v
                    for k, v in detail.items()
                    if k not in {"original", "poscar", "vasp"}
                },
            )
            if not detail.get("vasp"):
                continue
            v = detail["vasp"]
            if v is not last_deck:
                recommendation = json.dumps(
                    {k: value for k, value in v.items() if k != "script"},
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False,
                )
                last_deck = v
            z.writestr(root + "recommendation.json", recommendation)
            if not detail.get("stage"):
                continue
            root = "VASP/" + cid + "/"
            z.writestr(root + "POSCAR", detail["poscar"])
            z.writestr(root + "INCAR", v["incar"])
            small_file(root + "KPOINTS", v["kpoints"])
            small_file(root + "POTCAR.spec", "\n".join(v["potentials"]) + "\n")
            if v["script"]:
                z.writestr(root + "submit.sh", v["script"])
    tmp.replace(folder / "bundle.zip")


class PlanningEvent(threading.Event):
    """Carry per-run context to the planner and signal abandonment on timeout."""

    def __init__(self, session: material_tools.Session) -> None:
        super().__init__()
        self.material_session = session


def _interrupt_activity(state: dict, detail: str) -> None:
    for event in state.get("tool_activity", []):
        if event["status"] == "running":
            event.update(status="error", detail=detail)


class Campaign:
    def __init__(
        self,
        folder: Path,
        request: Request,
        state: dict,
        *,
        lock: FileLock | None = None,
    ):
        self.folder = folder
        self.lock = lock or FileLock(folder / "worker.lock", thread_local=False)
        self.req = request
        self.state = state
        self.details: MutableMapping[str, dict] = {}
        self.cases: MutableMapping[str, dict] = {}
        self.staged_count = 0
        self.applied_count = 0
        self.generated_count = 0
        self.methods = request.research and request.research_mode == "vasp"
        self.missing_script = False
        self.missing_enmax = False
        self.partial = False
        self.source_cache: dict = {}
        self.next_progress = 0.0
        self.grid_decks: dict[tuple[str, ...], dict] | None = None

    def choose_storage(self, total: int) -> None:
        if total >= DISK_CASES:
            self.cases = _CaseIndex(self.folder, original=True)
            self.details = _CaseIndex(self.folder, original=False)

    def activity(self, tool: str, detail: str, status: str = "ok") -> None:
        """Only the campaign worker mutates the public log, never a late model reply."""
        events = self.state.setdefault("tool_activity", [])
        for event in reversed(events):
            if event["tool"] == tool and event["status"] == "running":
                event.update(detail=detail, status=status)
                return
        events.append({"tool": tool, "detail": detail, "status": status})

    def progress(self, done: int) -> None:
        # A checkpoint contains all rows. Pace writes by wall time as grids grow.
        now = time.monotonic()
        if done == 1 or done == self.state["total"] or now >= self.next_progress:
            self.checkpoint(done=done)
            self.next_progress = time.monotonic() + min(8.0, max(1.0, done / 12000))

    def checkpoint(self, **updates: object) -> None:
        self.state.update(updates)
        self.state["updated"] = time.time()
        _save(self.folder / "status.json", self.state)

    def stop(self) -> None:
        if (self.folder / "cancel").exists():
            raise Cancelled

    def note(self, message: str) -> None:
        if message and message not in self.state["notes"]:
            self.state["notes"].append(message)

    def update(
        self,
        row: dict,
        case: dict,
        result: dict | None = None,
        *,
        verified: validate.VerifiedPoscar | None = None,
    ) -> None:
        """Only validated candidates reach this point. Keep raw input and relaxed POSCAR."""
        cid = row["id"]
        detail = {**case, "original": case["poscar"], "stage": False, "vasp": None}
        if result:
            for key in ("selection", "energy_eV", "delta_eV", "group"):
                if key in result:
                    row[key] = result[key]
            detail["mlip"] = {
                k: v for k, v in result.items() if k not in {"poscar", "checks"}
            }
            if result["selection"] == "error":
                row.update(status="error", error=result["error"])
                self.partial = True
            else:
                detail.update(
                    poscar=result["poscar"],
                    checks=result["checks"],
                    warnings=[
                        *case["warnings"],
                        *[
                            c["message"]
                            for c in result["checks"]
                            if c["severity"] == "warning"
                        ],
                    ],
                )
                if result["selection"] == "review":
                    self.partial = True
                    row.update(
                        status="review",
                        error=result.get("note")
                        or "Check geometry or force convergence",
                    )
                elif result["selection"] in gaudi.SELECTED:
                    row.update(status="ready")
                else:
                    row.update(status=result["selection"])
        else:
            row.update(status="ready", selection="original")
        if row["status"] == "ready":
            try:
                # Only generated grids share decks, within a campaign with
                # fixed settings and profiles. Never reuse for Studio output.
                cache = self.grid_decks
                key = (
                    vasp_prep.grid_key(detail["poscar"])
                    if cache is not None and result is None
                    else None
                )
                if cache is not None and key is not None and key in cache:
                    deck = cache[key]
                else:
                    source = (
                        verified
                        if result is None
                        and verified is not None
                        and verified.text == detail["poscar"]
                        else detail["poscar"]
                    )
                    deck = vasp_prep.prepare(
                        source,
                        self.req.settings,
                        self.req.profiles,
                        evidence=self.state.get("settings_evidence")
                        if self.methods
                        else None,
                        series_elements=tuple(self.state.get("series_elements", ())),
                    )
                    if cache is not None and key is not None:
                        cache.clear()  # replicas are consecutive
                        cache[key] = deck
                row.update(profile=deck["profile"])
                detail.update(vasp=deck, stage=True)
            except Exception as exc:  # noqa: BLE001 - one failed deck must not discard the batch
                self.partial = True
                row.update(status="review", error=_message(exc))
        _save(self.folder / (cid + ".json"), detail)
        self.details[cid] = detail
        if detail["stage"]:
            self.staged_count += 1
            self.applied_count += bool(deck.get("applied"))
            self.generated_count += bool(deck.get("generated_submit"))
            self.missing_script |= not bool(deck["script"])
            self.missing_enmax |= bool(deck["missing_enmax"])

    def make_plan(
        self, parent: dict, prior: Plan | None, prior_text: str | None
    ) -> Plan:
        req = self.req
        if self.state["mock"] and not req.base and not req.inputs:
            result = alloy_sweep.resolve(req.text, parent, compact=True)
            if result:
                plan, context = result
                self.state.update(context)
                if not plan.question:
                    series = plan.series[0]
                    self.activity(
                        "Enumerate compositions",
                        f"Local grid · {series.count() // series.replicas:,} compositions × {series.replicas:,} orderings",
                    )
                return plan
        start = time.monotonic()
        # Bound stalls, not the sum of successful tool turns and repairs.
        progress_at = start
        events: SimpleQueue[tuple[str, str, str]] = SimpleQueue()

        def drain() -> None:
            nonlocal progress_at
            while True:
                try:
                    self.activity(*events.get_nowait())
                    progress_at = time.monotonic()
                except Empty:
                    return

        session = material_tools.Session(
            [u.poscar for u in req.inputs],
            self.state["seed"],
            lambda tool, detail, status: events.put((tool, detail, status)),
        )
        abandoned = PlanningEvent(session)
        future = PLANNING.submit(
            workflow_ai.plan,
            req.text,
            req.base,
            prior,
            [u.name for u in req.inputs],
            prior_text,
            self.state["mock"],
            abandoned=abandoned,
        )
        try:
            while not future.done():
                self.stop()
                drain()
                now = time.monotonic()
                elapsed = now - start
                remaining = PLAN_TIMEOUT - (now - progress_at)
                if remaining <= 0:
                    raise TimeoutError(
                        "The planner did not return another response in time. Check tool "
                        "activity and the Planner connection. No Gaudi job was started."
                    )
                self.checkpoint(stage=f"Planning the sweep · {int(elapsed)} s")
                try:
                    future.result(timeout=min(0.5, remaining))
                except TimeoutError:
                    continue
            plan = future.result()
            self.source_cache = session.cache
            return plan
        finally:
            drain()
            abandoned.set()
            future.cancel()

    def build(self, plan: Plan) -> None:
        req = self.req
        total = sum(spec.count() for spec in plan.series)
        self.choose_storage(total)
        candidates = structures.expand(plan, self.state["seed"])
        if req.mode == "off" and all(s.grid and s.upload is None for s in plan.series):
            self.grid_decks = {}
        factory = structures.Factory(plan, [u.poscar for u in req.inputs])
        factory.cache.update(self.source_cache)
        rows: list[dict] = []
        stage = (
            "Building structures and VASP inputs"
            if req.mode == "off" and not self.methods
            else "Building structures"
        )
        if any(isinstance(s.intent, IntentV2) or s.layers for s in plan.series):
            stage = "Matching in-plane cells and checking strain"
        self.activity(
            "Build structures", f"Generating and validating {total:,} cases", "running"
        )
        # During generation previously published rows are immutable. The UI can
        # ask for only the new ones while polling a large run or watching Studio.
        self.state["append_only"] = True
        self.checkpoint(stage=stage, total=total, cases=rows)
        seen = {}
        for i, item in enumerate(candidates, 1):
            self.stop()
            row = {"id": item.id, "label": item.label, "status": "queued"}
            rows.append(row)
            spec = plan.series[item.series]
            try:
                # For small minority populations two seeds can pick exactly the
                # same sites. Try alternative seeds within this composition only.
                retry_mix = (
                    spec.replicas > 1
                    and sum(v > 0 for v in item.fractions.values()) > 1
                    # Paired clean/adsorbate cases must use the same alloy sites.
                    and len(spec.adsorbates) <= 1
                )
                for attempt in range(8 if retry_mix else 1):
                    self.stop()
                    seed = (item.seed + attempt * 256) % 2**32
                    case, verified = factory.build_verified(replace(item, seed=seed))
                    # Ignore the seed/comment without retaining a second POSCAR
                    # for every candidate in the duplicate index.
                    body = case["poscar"].partition("\n")[2]
                    signature = (case["family"], hashlib.sha256(body.encode()).digest())
                    if signature not in seen:
                        break
                if signature in seen and (spec.upload is None or spec.host):
                    row.update(
                        status="duplicate", selection="same input as " + seen[signature]
                    )
                else:
                    if req.mode == "off" and not self.methods:
                        # The round-trip parse is still in hand. Prepare the
                        # final record now, avoiding a second parse and write.
                        self.update(row, case, verified=verified)
                    else:
                        # Hold the original until the paper search or Studio completes.
                        seed_detail = {
                            **case,
                            "original": case["poscar"],
                            "stage": False,
                            "vasp": None,
                        }
                        _save(self.folder / (item.id + ".json"), seed_detail)
                        self.details[item.id] = seed_detail
                        row.update(status="built")
                    seen[signature] = item.id
                    self.cases[item.id] = case
                    row.update(formula=case["formula"], nsites=case["nsites"])
            except Cancelled:
                raise
            except Exception as exc:  # noqa: BLE001 - keep per-candidate build errors isolated
                self.partial = True
                row.pop("selection", None)
                row.pop("profile", None)
                row.update(status="error", error=_message(exc))
            self.progress(i)
        self.activity(
            "Build structures",
            f"{len(self.cases):,} validated · {sum(r['status'] == 'duplicate' for r in rows):,} duplicates · {sum(r['status'] == 'error' for r in rows):,} errors",
            "error" if self.partial else "ok",
        )
        if not self.cases:
            raise ValueError(
                "No structures passed validation. Inspect each case and revise the request."
            )

    def collect(self, resume_job: str | None = None) -> Mapping[str, dict]:
        req = self.req

        def notify(stage: str, job: str | None) -> None:
            # Persist acceptance immediately. A repeated poll need not rewrite the
            # entire case list, and a transient wait must never clear an accepted ID.
            accepted = self.state.get("gaudi_id") or job
            if self.state["stage"] == stage and self.state.get("gaudi_id") == accepted:
                return
            self.activity("Gaudi Studio", stage, "running")
            self.checkpoint(stage=stage, gaudi_id=accepted)

        if req.cell == "bulk":
            for c in self.cases.values():
                verified = structures.parse_verified(c["poscar"])
                if (
                    c.get("slab")
                    or c.get("molecule")
                    or req.settings.geometry in {"molecule", "slab"}
                    or not structures.flags(verified.parsed.structure).all()
                    or vasp_prep.prepare(verified, {"geometry": "auto"}, [])["geometry"]
                    != "bulk"
                ):
                    raise ValueError(
                        "Cell relaxation requires unconstrained bulk structures"
                    )
        if resume_job is None and (self.folder / "import.zip").is_file():
            self.checkpoint(stage="Checking Studio results")
            results, meta = gaudi.read_results(
                (self.folder / "import.zip").read_bytes(),
                self.cases,
                {"cell": req.cell},
            )
            self.state["requested_studio"] = {
                k: self.state[k]
                for k in ("mode", "model", "cell", "batch", "keep", "fmax")
            }
            self.state.update(
                {k: meta["options"][k] for k in self.state["requested_studio"]}
            )
            self.state["requested_studio"]["auto_batch"] = req.auto_batch
            self.state["auto_batch"] = meta["options"].get("auto_batch") is True
            self.note(
                "Studio ZIP imported. Mode, model and force threshold reflect the archived run."
            )
        else:
            manifest = self.folder / "studio-parts.json"
            if resume_job is None:
                parts = (
                    gaudi.submissions(
                        self.cases,
                        req.model_dump(
                            include={
                                "mode",
                                "cell",
                                "model",
                                "batch",
                                "fmax",
                                "keep",
                                "auto_batch",
                            }
                        ),
                        self.stop,
                    )
                    if len(self.cases) > 1
                    else []
                )
                if len(parts) > 1:
                    _save(manifest, {"parts": parts})
                    return self.collect_parts(parts, None)
                blob = gaudi.run(self.cases, self.state, notify, self.stop)
            else:
                if self.state.get("studio_part"):
                    return self.collect_parts(_load(manifest)["parts"], resume_job)
                blob = gaudi.resume(
                    resume_job,
                    notify,
                    self.stop,
                    total=len(self.cases),
                    target=req.fmax,
                )
            self.stop()
            self.checkpoint(stage="Checking Studio results")
            results, meta = gaudi.read_results(blob, self.cases, self.state)
        self.state["studio"] = meta
        return results

    def collect_parts(
        self, parts: list[list[str]], resume_job: str | None
    ) -> Mapping[str, dict]:
        """Run bounded Studio submissions serially. Never replay a POST on recovery."""
        if sum(map(len, parts)) != len(self.cases) or {
            k for p in parts for k in p
        } != set(self.cases):
            raise ValueError("Studio batches do not match the validated input list.")
        folder = self.folder / "studio-results"
        folder.mkdir(exist_ok=True)
        output = _CaseIndex(folder, original=False)
        current = self.state.get("studio_part", 0) if resume_job else 0
        jobs = self.state.setdefault("studio_jobs", [])
        if resume_job and not (
            1 <= current <= len(parts)
            and len(jobs) == current
            and jobs[-1] == resume_job
        ):
            raise ValueError(
                "Inconsistent Studio batch history. Check the accepted run ID."
            )
        meta = None
        batches = []
        for number, ids in enumerate(parts, 1):
            self.stop()
            prefix = f"Gaudi · batch {number}/{len(parts)}"
            if resume_job and number > current:
                self.partial = True
                self.note(
                    "Recovered accepted Studio jobs. Remaining batches were never submitted and require a new run."
                )
                break
            batch = {cid: self.cases[cid] for cid in ids}
            archive = folder / f"part-{number}.zip"

            def report(
                stage: str, job: str | None, prefix: str = prefix, number: int = number
            ) -> None:
                label = f"{prefix} · {stage.removeprefix('Gaudi · ')}"
                if job and len(jobs) < number:
                    jobs.append(job)
                accepted = jobs[number - 1] if len(jobs) >= number else None
                if (
                    self.state.get("stage") != label
                    or self.state.get("gaudi_id") != accepted
                ):
                    self.activity("Gaudi Studio", label, "running")
                    self.checkpoint(stage=label, studio_part=number, gaudi_id=accepted)

            try:
                if resume_job and number < current:
                    # Revalidate previously downloaded parts against the exact input bytes.
                    blob = archive.read_bytes()
                elif resume_job:
                    report("Reconnecting to Studio", resume_job)
                    blob = gaudi.resume(
                        resume_job,
                        report,
                        self.stop,
                        total=len(ids),
                        target=self.req.fmax,
                    )
                else:
                    report("Preparing inputs", None)
                    blob = gaudi.run(batch, self.state, report, self.stop)
                self.stop()
                if len(jobs) < number:
                    raise ValueError("Studio did not identify the accepted batch")
                if number >= current:
                    report("Checking Studio results", jobs[number - 1])
                rows, info = gaudi.read_results(blob, batch, self.state)
                if meta is None:
                    meta = info
                elif any(
                    info[k] != meta[k]
                    for k in ("options", "model", "digest", "libraries")
                ):
                    raise ValueError(
                        "Studio model, settings or libraries changed between batches"
                    )
                if number >= current:
                    tmp = archive.with_suffix(".tmp")
                    tmp.write_bytes(blob)
                    tmp.replace(archive)
                for cid, record in rows.items():
                    record["studio_job"] = jobs[number - 1]
                    if "group" in record:
                        record["group"] = f"{number}/{record['group']}"
                    _save(folder / (cid + ".json"), record)
                for cid in rows:
                    output[cid] = rows[cid]
                batches.append(
                    {
                        "job": jobs[number - 1],
                        "workers": info.get("workers"),
                        "batch_tuning": info.get("batch_tuning", []),
                    }
                )
                del rows, blob
            except Cancelled:
                raise
            except Exception as exc:
                if not output:
                    raise
                self.partial = True
                self.note(
                    f"Stopped at Studio batch {number}/{len(parts)}. Only previous verified results are eligible for VASP. "
                    + _message(exc)
                )
                self.activity(
                    "Gaudi Studio",
                    f"Batch {number}/{len(parts)} failed. {_message(exc)}",
                    "error",
                )
                break
        if meta and output:
            # Per-job telemetry varies across transport parts. Never report
            # the first worker's tuning as the result of the whole campaign.
            self.state["studio"] = {**meta, "jobs": list(jobs), "batches": batches}
            self.state["studio"].pop("batch_tuning", None)
        return output

    def _study(self, queries: list[str], summary: dict | None = None) -> str:
        """Wait cancellably. Only this thread can publish a finished study."""
        tool = "Literature review" if summary is None else "Post-relaxation review"
        self.stop()
        try:
            if summary is None:
                study = RESEARCH.submit(
                    literature.vasp_research if self.methods else literature.research,
                    queries,
                    self.req.text,
                    mock=self.state["mock"],
                )
            else:
                study = RESEARCH.submit(
                    literature.after_relaxation,
                    queries,
                    self.req.text,
                    summary,
                    mock=self.state["mock"],
                )
            try:
                while not wait([study], timeout=0.2).done:
                    self.stop()
                self.stop()
            except Cancelled:
                study.cancel()
                raise
            evidence = study.result()
            for note in evidence["notes"]:
                self.note(note)
            review = _merge_evidence(self.state, evidence)
            count = len(evidence["papers"])
            ok = bool(count) or self.state["mock"]
            self.partial |= not ok
            if self.methods and not ok:
                self.state["pre_research_partial"] = True
            self.activity(
                tool,
                "Offline demonstration"
                if self.state["mock"]
                else f"{count} sources retrieved",
                "ok" if ok else "error",
            )
            return review
        except Cancelled:
            raise
        except Exception:  # noqa: BLE001 - research must not discard a validated deck
            self.partial = True
            if self.methods:
                self.state["pre_research_partial"] = True
            self.activity(tool, "Service unavailable", "error")
            message = f"{tool} unavailable. Settings are provisional."
            self.note(message)
            return message

    def pre_research(self, plan: Plan, parent: dict) -> None:
        """Persist methods before dispatch. Only pre-study evidence is reusable."""
        if parent.get("research_mode", "legacy") != self.req.research_mode:
            parent = {}
        count = parent.get("pre_paper_count", len(parent.get("papers", [])))
        if count:
            self.state.update(
                papers=parent["papers"][:count],
                queries=parent.get("pre_queries", parent.get("queries", [])),
            )
            if self.methods:
                if parent.get("pre_research_partial"):
                    self.partial = True
                    self.state["pre_research_partial"] = True
                    self.note(
                        "Some literature searches were incomplete in the reused review."
                    )
                self.state.update(
                    settings_evidence=parent.get("settings_evidence", []),
                    series_elements=parent.get("series_elements", []),
                )
            review = parent.get("pre_review", parent["review"])
            self.note("Reused the initial literature review for these same inputs.")
            self.activity(
                "Literature review", "Reused published methods for these inputs"
            )
        else:
            stage = (
                "Finding published VASP settings"
                if self.methods
                else "Reviewing phases and published methods"
            )
            self.activity("Literature review", stage, "running")
            self.checkpoint(stage=stage)
            if self.methods:
                studies, common = _method_queries(self.state["cases"], plan, self.stop)
                self.state["series_elements"] = list(common)
                reports = []
                for number, queries in enumerate(studies, 1):
                    self.stop()
                    heading = ""
                    if len(studies) > 1:
                        progress = f"{stage} · group {number}/{len(studies)}"
                        self.activity("Literature review", progress, "running")
                        self.checkpoint(stage=progress)
                        heading = "### " + " · ".join(queries) + "\n\n"
                    reports.append(heading + self._study(queries))
                review = "\n\n".join(reports)
            else:
                review = self._study(_queries(self.cases, plan, self.stop))
        heading = (
            "Published VASP settings" if self.methods else "Initial literature review"
        )
        self.checkpoint(
            pre_review=review,
            pre_paper_count=len(self.state["papers"]),
            pre_queries=self.state.get("queries", []),
            review=f"## {heading}\n\n" + review,
        )

    def post_research(self, results: Mapping[str, dict]) -> None:
        """Compare verified outcomes to evidence without editing prepared files."""
        tool = "Post-relaxation review"
        self.activity(tool, "Comparing validated relaxations", "running")
        self.checkpoint(
            stage="Comparing validated relaxations", staged=self.staged_count
        )
        try:
            summary = relaxation_review.summarize(
                self.cases,
                results,
                self.state["cases"],
                details=self.details,
                stop=self.stop,
            )
            measured = relaxation_review.render(summary)
            self.state["post_summary"] = summary
            if summary["converged"]:
                self.activity(
                    tool, "Checking relaxed structures against papers", "running"
                )
                self.checkpoint(stage="Reviewing relaxed structures and VASP settings")
                study = self._study(self.state.get("pre_queries", []), summary)
                post = measured + "\n\n" + study
            else:
                self.activity(tool, "Skipped search. No verified converged results.")
                post = measured
        except Cancelled:
            raise
        except Exception:  # noqa: BLE001 - optional diagnostics must not block export
            self.partial = True
            post = "Could not compare relaxation results. Inspect the case records."
            self.activity(tool, post, "error")
            self.note(post)
        self.state["post_review"] = post
        self.state["review"] += "\n\n## Post-relaxation review\n\n" + post

    def process(self) -> None:
        req = self.req
        self.stop()
        self.checkpoint(status="running", stage="Planning the sweep")
        parent = _load(ROOT / req.parent_id / "status.json") if req.parent_id else {}
        context = parent.get("plan") or parent.get("last_plan")
        prior = Plan.model_validate(context) if context else None
        prior_text = parent.get("conversation") or parent.get("text")
        if prior:
            self.state["last_plan"] = context
        imported = (self.folder / "import.zip").exists()
        if imported or req.restage or (prior and req.text.lower() == "repeat plan"):
            plan = prior
            if plan:
                material_tools.record_grid_notes(plan)
            self.activity("Local planner", "Reused the saved plan")
            for key in ("alloy_request", "choices"):
                if key in parent:
                    self.state[key] = parent[key]
        else:
            if parent.get("conversation"):
                self.state["conversation"] = f"{prior_text}\n{req.text}"[-10000:]
            plan = self.make_plan(parent, prior, prior_text)
        self.stop()
        if not self.state.get("tool_activity"):
            self.activity(
                "Local planner",
                "Clarification needed" if plan.question else "Plan accepted",
            )
        if plan.question:
            _interrupt_activity(self.state, "Clarification needed")
            self.state["conversation"] = "\n".join(
                filter(None, [prior_text, req.text, plan.question])
            )[-10000:]
        else:
            self.state.pop("conversation", None)
            self.state.pop("last_plan", None)
            self.state["plan"] = plan.model_dump(mode="json", exclude_none=True)
        for note in plan.assumptions:
            self.note(note)
        if plan.question:
            self.checkpoint(
                status="clarify", question=plan.question, stage="Clarification needed"
            )
            return
        cached: MutableMapping[str, dict] = {}
        if imported or req.restage:
            self.choose_storage(parent["total"])
            if req.restage and parent["total"] >= DISK_CASES:
                scratch = self.folder / "studio-results"
                scratch.mkdir(exist_ok=True)
                cached = _CaseIndex(scratch, original=False)
            self.state.update(cases=[], done=0, total=parent["total"])
            for old in parent["cases"]:
                self.stop()
                row = {
                    key: old[key]
                    for key in (
                        "id",
                        "label",
                        "formula",
                        "nsites",
                        "status",
                        "selection",
                        "error",
                    )
                    if key in old
                }
                self.state["cases"].append(row)
                if "formula" in row:
                    original = _load(ROOT / req.parent_id / (row["id"] + ".json"))
                    previous_result = original.pop("mlip", None)
                    if req.restage and previous_result:
                        saved = {
                            **previous_result,
                            "poscar": original["poscar"],
                            "checks": original["checks"],
                        }
                        if isinstance(cached, _CaseIndex):
                            _save(cached.folder / (row["id"] + ".json"), saved)
                        cached[row["id"]] = saved
                    elif req.restage and old.get("selection") != "awaiting Studio":
                        raise ValueError("Previous Studio record is incomplete")
                    original["poscar"] = original["original"]
                    original.update(vasp=None, stage=False)
                    _save(self.folder / (row["id"] + ".json"), original)
                    self.cases[row["id"]] = original
                    self.details[row["id"]] = original
                    row.update(status="built")
                    row.pop("selection", None)
                    row.pop("error", None)
                elif row["status"] == "error":
                    self.partial = True
        else:
            self.build(plan)
        self.stop()
        if req.research:
            self.pre_research(plan, parent if imported or req.restage else {})
            self.stop()
        results = {}
        advanced = req.mode != "off" or imported
        if req.restage:
            self.activity("Gaudi Studio", "Reused the saved geometries and selections")
            results = cached
            self.state.update(studio=parent["studio"], gaudi_id=parent.get("gaudi_id"))
            self.note(
                "Reused validated Studio geometries and selection. No new HPU job was launched."
            )
        elif advanced:
            results = self.studio(imported=imported)
        else:
            self.note("Prepared original geometries without MLIP relaxation.")
        self.stage(results, advanced=advanced)

    def resume(self, job: str) -> None:
        """Recover only a known submission. Never invoke planners or dispatch again."""
        self.stop()
        self.activity("Gaudi Studio", "Reconnecting to Studio", "running")
        self.choose_storage(self.state["total"])
        self.checkpoint(stage="Gaudi · reconnecting")
        for row in self.state["cases"]:
            self.stop()
            if row["status"] == "error":
                self.partial = True
                continue
            if row["status"] == "duplicate":
                continue
            cid = row["id"]
            if row["status"] != "built" or not re.fullmatch(r"c[0-9]{4,}", cid):
                raise ValueError("Incomplete Studio input records")
            case = _load(self.folder / (cid + ".json"))
            if (
                case["original"] != case["poscar"]
                or hashlib.sha256(case["original"].encode()).hexdigest() != case["sha"]
            ):
                raise ValueError("Saved Studio input changed. Check the Studio run ID.")
            self.cases[cid] = self.details[cid] = case
        if not self.cases:
            raise ValueError("Missing saved Studio inputs")
        if self.req.research and "pre_paper_count" not in self.state:
            # A worker from before the two-stage review may have saved only
            # the job ID. Mark the source boundary before adding any new work.
            self.state.update(
                pre_review=self.state.get("review", ""),
                pre_queries=self.state.get("queries", []),
                pre_paper_count=len(self.state.get("papers", [])),
                post_review="",
            )
        if self.methods and self.state.get("pre_research_partial"):
            self.partial = True
        if self.req.research and not self.state.get("papers"):
            if self.state.get("pre_review"):
                # The study already finished before dispatch. Preserve its
                # outcome even when OpenAlex yielded no usable papers.
                self.partial |= not self.state["mock"] or any(
                    e["tool"] == "Literature review" and e["status"] == "error"
                    for e in self.state["tool_activity"]
                )
            else:
                self.partial = True
                message = "Literature review interrupted by restart. Settings are provisional."
                self.activity("Literature review", message, "error")
                self.note(message)
        self.stage(self.studio(resume_job=job), advanced=True)

    def studio(
        self, *, imported: bool = False, resume_job: str | None = None
    ) -> Mapping[str, dict]:
        if resume_job is None:
            action = (
                "Checking imported results"
                if imported
                else f"Preparing {len(self.cases):,} inputs"
            )
            self.activity("Gaudi Studio", action, "running")
            self.checkpoint(stage=action)
        try:
            results = self.collect(resume_job)
            meta = self.state["studio"]
            if (
                not imported
                and self.req.auto_batch
                and any(
                    not part.get("batch_tuning") for part in meta.get("batches", [meta])
                )
            ):
                self.note(
                    "Automatic batch tuning could not be confirmed for every Studio job. "
                    "Older Studio versions use the fixed batch size."
                )
            self.activity("Gaudi Studio", f"Read {len(results):,} results")
            return results
        except Cancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - preserve originals on a Studio failure
            self.partial = True
            message = _message(exc)
            if part := self.state.get("studio_part"):
                message = f"Batch {part}. {message}"
            self.activity("Gaudi Studio", message, "error")
            self.note(message)
            self.note(
                "No VASP starts staged. The original Studio inputs are available in the ZIP."
            )
            return {}

    def stage(
        self,
        results: Mapping[str, dict],
        *,
        advanced: bool,
    ) -> None:
        files = _studio_files(self.cases, self.req.cell)
        self.activity(
            "Prepare VASP", "Checking inputs and matching Slurm profiles", "running"
        )
        self.state.pop("append_only", None)
        if advanced or self.methods:
            self.checkpoint(stage="Preparing VASP inputs", done=0)
            for i, row in enumerate(self.state["cases"], 1):
                self.stop()
                cid = row["id"]
                if cid in self.cases:
                    if advanced and cid not in results:
                        self.partial = True
                        row.update(status="review", selection="awaiting Studio")
                    else:
                        self.update(row, self.cases[cid], results.get(cid))
                self.progress(i)
        ready = self.staged_count
        self.activity(
            "Prepare VASP",
            f"{ready:,} starts prepared"
            if ready
            else "No verified Studio results. Original inputs are in the export."
            if advanced and not results
            else "No starts staged. See run notes and cases.",
            "ok" if ready else "error",
        )
        self.stop()
        if self.methods and ready:
            self.state["applied_count"] = self.applied_count
            self.state["review"] += (
                f"\n\n## Prepared inputs\n\n{self.applied_count:,} of {ready:,} "
                "VASP starts use a published value. Other settings follow your "
                "choices and calculation defaults. Check each recommendation "
                "and test convergence before production runs."
            )
        elif (
            self.req.research
            and self.req.research_mode == "legacy"
            and advanced
            and results
        ):
            self.post_research(results)
            self.stop()
        if self.generated_count:
            self.note(
                f"{self.generated_count:,} Slurm drafts generated. Verify resources, "
                "module and partition on the cluster before submission."
            )
        if self.missing_script:
            self.note(
                "Some cases have no matching Slurm profile. Add a trusted script and matching bounds."
            )
        if self.missing_enmax:
            self.note(
                "Provisional cutoff. Check the actual PAW ENMAX values on the cluster."
            )
        if advanced and results:
            self.note(
                "MLIP energies are comparable only within each group. Confirm rankings in DFT."
            )
        self.activity("Export ZIP", "Packaging structures and settings", "running")
        self.checkpoint(
            stage="Packaging results", done=self.state["total"], staged=ready
        )
        # Store the completed log in the ZIP. Publish it to the UI only after
        # the archive is committed, keeping the running entry on failure.
        terminal = {
            "status": "partial" if self.partial else "complete",
            "stage": (
                "Studio results unavailable · original inputs saved"
                if advanced and not results
                else "1 VASP start prepared"
                if ready == 1
                else f"{ready} VASP starts prepared"
            ),
            "tool_activity": [
                *self.state["tool_activity"][:-1],
                {"tool": "Export ZIP", "status": "ok", "detail": "Archive ready"},
            ],
        }
        _bundle(self.folder, {**self.state, **terminal}, self.details, files)
        self.stop()
        self.checkpoint(**terminal)

    def execute(self, resume_job: str | None = None) -> None:
        try:
            if resume_job is None:
                self.process()
            else:
                self.resume(resume_job)
        except Cancelled:
            _interrupt_activity(self.state, "Local processing cancelled")
            self.note(
                "Stopped local processing. Check Studio for any already dispatched HPU job."
            )
            self.checkpoint(status="cancelled", stage="Cancelled")
        except Exception as exc:  # noqa: BLE001 - background jobs must always report terminal status
            _interrupt_activity(self.state, "Stopped. Check the run notes.")
            log.warning("Workflow stopped (%s)", type(exc).__name__)
            self.note(_message(exc))
            self.checkpoint(status="failed", stage="Workflow stopped")
        finally:
            self.lock.release()
            SLOTS.release()
            (self.folder / "import.zip").unlink(missing_ok=True)


def _start(req: Request, blob: bytes | None = None) -> dict:
    if req.parent_id:
        prior = status(req.parent_id)
        if prior["status"] in ACTIVE:
            raise HTTPException(409, "The previous revision is still running")
        original = Request.model_validate(_load(ROOT / req.parent_id / "request.json"))
        req.inputs = original.inputs
        req.base = (
            original.base if not (prior.get("plan") or prior.get("last_plan")) else None
        )
        if req.seed is None:
            req.seed = prior["seed"]
    if req.restage:
        if (
            not req.parent_id
            or not prior.get("studio")
            or prior["status"] not in {"complete", "partial"}
        ):
            raise HTTPException(409, "Restaging requires a completed Studio revision")
        for key in ("mode", "cell", "model", "batch", "fmax", "keep", "seed", "text"):
            setattr(req, key, prior[key])
        req.auto_batch = prior.get("auto_batch", False)
    if req.mode != "off" and not req.restage and not gaudi.service() and blob is None:
        raise HTTPException(
            409, "Configure GAUDI_STUDIO_URL or use off mode and import results."
        )
    if not SLOTS.acquire(blocking=False):
        raise HTTPException(429, "Queue full. Retry after a run finishes.")
    try:
        uid = uuid.uuid4().hex
        folder = ROOT / uid
        folder.mkdir(mode=0o700, parents=True)
        if req.seed is None:
            req.seed = secrets.randbits(32)
        state = dict(
            id=uid,
            status="queued",
            stage="Queued",
            done=0,
            total=0,
            notes=[],
            cases=[],
            papers=[],
            settings_evidence=[],
            review="",
            pre_review="",
            post_review="",
            question=None,
            gaudi_id=None,
            plan=None,
            mock=_mock(),
            cache_bundle=not req.profiles,
            planner=workflow_ai.PLANNER,
            research_model=workflow_ai.RESEARCH,
            embedding=os.getenv("WORKFLOW_EMBEDDING", "qwen3-embedding-8b"),
            **req.model_dump(mode="json", exclude={"base", "inputs", "profiles"}),
        )
        _save(
            folder / "request.json",
            req.model_dump(mode="json", exclude={"parent_id", "restage"}),
        )
        if blob is not None:
            (folder / "import.zip").write_bytes(blob)
        worker = Campaign(folder, req, state)
        worker.lock.acquire()
        try:
            worker.checkpoint()
            initial = dict(state)
            RUNS.submit(worker.execute)
        except Exception:
            worker.lock.release()
            raise
        return {"id": uid, "initial": initial}
    except Exception:
        SLOTS.release()
        raise


def _mock() -> bool:
    return os.getenv("DEV_MOCK") == "1"


@router.get("/config")
def config() -> dict:
    return {
        "mock": _mock(),
        "gaudi": bool(gaudi.service()),
        "auto_screen": os.getenv("WORKFLOW_DEFAULT_MODE", "screen") == "screen",
        "planner": workflow_ai.PLANNER,
        "embedding": os.getenv("WORKFLOW_EMBEDDING", "qwen3-embedding-8b"),
    }


@router.post("", status_code=202)
def start(req: Request) -> dict:
    return _start(req)


def _can_resume(folder: Path, state: dict) -> bool:
    job = state.get("gaudi_id")
    return (
        state["status"] == "running"
        and isinstance(job, str)
        and bool(re.fullmatch("[a-f0-9]{16}", job))
        and state.get("mode") in {"relax", "screen"}
        and not state.get("studio")
        and not state.get("restage")
        and not (folder / "import.zip").exists()
        and not (folder / "cancel").exists()
        and bool(state.get("cases"))
        and state.get("total") == len(state["cases"]) == state.get("done")
        and (
            state.get("stage", "").startswith("Gaudi · ")
            or state.get("stage") == "Checking Studio results"
        )
    )


@router.get("/status")
def progress_snapshot(uid: ID, append_after: Annotated[int, Field(ge=0)] = 0) -> dict:
    """An optional delta for one run. Older clients always get a full snapshot."""
    state = status(uid)
    if (
        state["status"] == "running"
        and state.get("append_only")
        and 0 < append_after <= len(state["cases"])
    ):
        state = {
            **state,
            "cases": state["cases"][append_after:],
            "case_offset": append_after,
        }
    return state


@router.get("/{uid}")
def status(uid: ID) -> dict:
    folder = ROOT / uid
    path = folder / "status.json"
    state = _load(path)
    if state["status"] not in ACTIVE:
        return state
    # One poll takes ownership across uvicorn workers. Hand this exact lock to
    # the worker without a gap, even while it waits in the executor queue.
    lock = FileLock(folder / "worker.lock", thread_local=False)
    try:
        lock.acquire(timeout=0)
    except Timeout:
        return state
    submitted = False
    try:
        state = _load(path)
        if state["status"] not in ACTIVE:
            return state
        if _can_resume(folder, state):
            if not SLOTS.acquire(blocking=False):
                return state  # A later poll can try again after a slot frees up.
            try:
                req = Request.model_validate(_load(folder / "request.json"))
                worker = Campaign(folder, req, state, lock=lock)
                RUNS.submit(worker.execute, state["gaudi_id"])
                submitted = True
            except Exception:  # noqa: BLE001 - handle a lost request like any interruption
                SLOTS.release()
            else:
                return _load(path)  # Don't serialize the worker's mutable dictionary.
        _interrupt_activity(state, "Worker interrupted")
        state.update(status="failed", stage="Worker interrupted", updated=time.time())
        state["notes"].append("Check Studio for an existing job before rerunning.")
        _save(path, state)
        return state
    finally:
        if not submitted:
            lock.release()


@router.post("/{uid}/cancel")
def cancel(uid: ID) -> dict:
    # A cancellation request must never start a recovery.
    if _load(ROOT / uid / "status.json")["status"] in ACTIVE:
        (ROOT / uid / "cancel").touch()
    return {"id": uid}


@router.post("/{uid}/import", status_code=202)
def import_results(uid: ID, file: UploadFile) -> dict:
    parent = status(uid)
    if parent["status"] not in {"complete", "partial"} or not parent["cases"]:
        raise HTTPException(409, "Finish building the inputs first")
    blob = file.file.read(gaudi.MAX_ZIP + 1)
    if len(blob) > gaudi.MAX_ZIP or not zipfile.is_zipfile(io.BytesIO(blob)):
        raise HTTPException(422, "Expected a Studio results ZIP up to 64 MiB")
    req = Request.model_validate(_load(ROOT / uid / "request.json"))
    req.parent_id = uid
    return _start(req, blob)


@router.get("/{uid}/cases/{cid}")
def case_detail(uid: ID, cid: CASE) -> dict:
    case = _load(ROOT / uid / (cid + ".json"))
    s = structures.parse_poscar(case["poscar"])
    try:
        group = SpacegroupAnalyzer(s, symprec=0.01).get_space_group_symbol()
    except Exception:  # noqa: BLE001 - symmetry is optional for preview
        group = None
    stage = (
        "MLIP result"
        if "mlip" in case and "error" not in case["mlip"]
        else "starting geometry"
    )
    build = {
        "job_id": f"{uid}-{cid}",
        "poscar": case["poscar"],
        "formula": case["formula"],
        "nsites": len(s),
        "mp_id": case["mp_id"],
        "assumptions": case["assumptions"],
        "checks": case["checks"],
        "warnings": list(dict.fromkeys(case["warnings"])),
        "seed": case["seed"],
        "spacegroup": group,
        "narration": f"{case['formula']}, {len(s)} atoms, {stage}.",
        "cif": str(CifWriter(s)),
        "lattice": dict(
            zip(("a", "b", "c", "alpha", "beta", "gamma"), s.lattice.parameters)
        ),
    }
    v = case.get("vasp")
    if v:
        v.pop("script", None)
    return {
        "build": build,
        "original": case["original"],
        "vasp": v,
        "mlip": case.get("mlip"),
    }


@lru_cache(maxsize=4)
def _history_ids(
    uid: str, _revision: tuple[Path, int, int, int, int, int]
) -> tuple[str | None, ...]:
    """Cache only final case IDs, keeping gaps for errors and duplicates."""
    state = status(uid)
    if state["status"] in ACTIVE:
        raise HTTPException(409, "Previews are still changing")
    return tuple(row["id"] if row.get("formula") else None for row in state["cases"])


@router.get("/{uid}/history")
def history(
    uid: ID,
    offset: Annotated[int, Field(ge=0)] = 0,
    limit: Annotated[int, Field(ge=1, le=64)] = 8,
) -> dict:
    """Page through final previews. The default preserves eight-row clients."""
    # Recheck the file on every request. Atomic status updates replace the
    # inode. A deleted run must stay unavailable even if its index was cached.
    path = ROOT / uid / "status.json"
    try:
        info = path.stat()
    except FileNotFoundError as exc:
        raise HTTPException(404, "Run or candidate not found") from exc
    revision = (
        path,
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )
    ids = _history_ids(uid, revision)
    return {
        cid: case_detail(uid, cid)
        for cid in ids[offset : offset + limit]
        if cid is not None
    }


@router.get("/{uid}/bundle")
def bundle(uid: ID) -> FileResponse:
    path = ROOT / uid / "bundle.zip"
    if status(uid)["status"] not in {"complete", "partial"} or not path.is_file():
        raise HTTPException(409, "No completed bundle available")
    return FileResponse(
        path, filename=f"jarvis-{uid[:10]}.zip", media_type="application/zip"
    )
