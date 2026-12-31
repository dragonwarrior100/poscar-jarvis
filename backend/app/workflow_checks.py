"""On-demand, fixed-input probes for a private workflow deployment."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, wait
from functools import partial
from threading import Lock
from typing import Literal

import httpx
from fastapi import APIRouter, HTTPException, Request

from app import gaudi, literature, llm, storage, workflow_ai

router = APIRouter(prefix="/api/workflows", tags=["workflows"])
_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="workflow-check")
_BUDGET = 22
_RUNNING = Lock()
Check = dict[str, str]


def _row(name: str, status: Literal["ok", "error", "skipped"], detail: str) -> Check:
    return {"name": name, "status": status, "detail": detail}


def _mp() -> str:
    # Bypass both MP caches and the SDK's retry loop. Require the actual requested record.
    response = httpx.get(
        "https://api.materialsproject.org/materials/summary/",
        params={"material_ids": "mp-149", "_fields": "material_id,formula_pretty"},
        headers={"X-API-KEY": os.environ["MP_API_KEY"], "Cache-Control": "no-cache"},
        follow_redirects=False,
        timeout=12,
    )
    row = response.raise_for_status().json()["data"][0]
    if row["material_id"] != "mp-149" or row["formula_pretty"] != "Si":
        raise ValueError
    return "Fetched mp-149 (silicon) directly."


def _chat(model: str) -> str:
    llm._chat_completion(
        [
            {
                "role": "user",
                "content": "Reply with only the chemical symbol for silicon.",
            }
        ],
        model=model,
        max_tokens=512,
        temperature=0.1,
        want_json=False,
        reasoning_effort="none",
        allow_transport_retries=False,
        timeout_s=18,
    )
    return "Received a nonempty chat completion."


def _embedding(model: str) -> str:
    # The first input always bypasses the public document cache.
    literature._rank_vectors(("silicon crystal",), model)
    return "Received a finite, nonzero vector."


def _openalex() -> str:
    body = literature._get(
        "https://api.openalex.org/works",
        {"search": "silicon crystal", "per_page": "1", "select": "id,title"},
    )
    if not json.loads(body)["results"][0]["title"]:
        raise ValueError
    return "Retrieved a paper by keyword."


def _studio() -> str:
    page = httpx.get(gaudi.service() + "/", timeout=8, follow_redirects=False)
    if not re.search(
        r"""const\s+session\s*=\s*["'][a-zA-Z0-9_-]{16,100}["']""",
        page.raise_for_status().text,
    ):
        raise ValueError
    return "Studio page reachable. No job started."


class _WorkspaceError(Exception):
    """Only fixed descriptions may cross the diagnostics boundary."""


def _s3() -> str:
    result = storage.diagnostics()
    if result.get("mode") != "s3" or result.get("ok") is not True:
        kind = result.get("error")
        if result.get("mode") == "memory":
            reason = "Workspace client unavailable. Check the endpoint, bucket and both keys."
        elif kind in {
            "timed out",
            "ReadTimeoutError",
            "ConnectTimeoutError",
            "EndpointConnectionError",
        }:
            reason = (
                "Could not reach S3 in time. Check the workspace endpoint and network."
            )
        elif kind == "ClientError":
            reason = "S3 rejected the probe. Check bucket, prefix and write, read and delete permissions."
        else:
            reason = "Could not verify the workspace backup."
        raise _WorkspaceError(
            reason + " Download POSCAR works from the displayed result."
        )
    return "Wrote, read and deleted a temporary test object."


def _probe(name: str, call: Callable[[], str]) -> Check:
    # Never expose upstream bodies, exception messages, service URLs or session tokens.
    try:
        return _row(name, "ok", call())
    except _WorkspaceError as exc:
        return _row(name, "error", str(exc))
    except llm.LLMError as exc:
        # Only surface a numeric status from our client's fixed error templates.
        code = re.match(
            r"voyager (?:HTTP |unreachable after \d+ attempts \(last status: )(\d{3})\b",
            str(exc),
        )
        if code:
            return _row(
                name, "error", f"HTTP {code[1]}. Check Voyager access, model and quota."
            )
        if str(exc).startswith("voyager timed out"):
            return _row(
                name, "error", "Model timed out. Try again when the queue clears."
            )
        return _row(
            name, "error", "No usable chat response. Check Voyager and model access."
        )
    except httpx.HTTPStatusError as exc:
        return _row(
            name, "error", f"HTTP {exc.response.status_code}. Check service access."
        )
    except httpx.TimeoutException:
        return _row(name, "error", "Service timed out.")
    except Exception:  # noqa: BLE001 - keep errors local and redact SDK messages
        return _row(
            name, "error", "Check service configuration, access and response format."
        )


@router.post("/checks")
def checks(request: Request) -> dict:
    """Probe configured dependencies without reading client content or submitting jobs."""
    if (
        request.headers.get("x-jarvis-check") != "1"
        or request.headers.get("sec-fetch-site", "same-origin") != "same-origin"
    ):
        raise HTTPException(status_code=403, detail="Run checks from the workspace.")
    if not _RUNNING.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Connection test already running.")
    try:
        return _run_checks()
    finally:
        _RUNNING.release()


def _run_checks() -> dict:
    mock = os.getenv("DEV_MOCK") == "1"
    embedding = os.getenv("WORKFLOW_EMBEDDING", "qwen3-embedding-8b").strip()
    has_s3 = any(
        os.getenv(k) for k in ("S3_BUCKET", "AWS_ACCESS_KEY_ID", "AWS_ENDPOINT_URL")
    )
    rows: list[Check] = []
    keys = {
        name: bool(os.getenv(name, "").strip())
        for name in ("MP_API_KEY", "ASU_API_KEY")
    }
    for key, present in keys.items():
        if mock:
            rows.append(_row(key, "skipped", "Mock mode. No key needed."))
        else:
            rows.append(
                _row(
                    key,
                    "ok" if present else "error",
                    "Present." if present else "Missing.",
                )
            )

    mp = "" if keys["MP_API_KEY"] else "Requires MP_API_KEY."
    asu = "" if keys["ASU_API_KEY"] else "Requires ASU_API_KEY."
    emb = "Embeddings disabled." if embedding.lower() in {"", "off", "none"} else asu
    probes: list[tuple[str, Callable[[], str], str]] = [
        ("Materials Project", _mp, mp),
        ("Builder", partial(_chat, llm.VOYAGER_MODEL), asu),
        ("Planner", partial(_chat, workflow_ai.PLANNER), asu),
        ("Research", partial(_chat, workflow_ai.RESEARCH), asu),
        ("Embeddings", partial(_embedding, embedding), emb),
        ("OpenAlex", _openalex, ""),
        ("S3", _s3, "" if has_s3 else "Optional storage not configured."),
        ("Gaudi Studio", _studio, "" if gaudi.service() else "Studio not configured."),
    ]
    # A single wall-clock cap also covers slow trickling responses and stalled DNS.
    pending = {
        name: _POOL.submit(_probe, name, call)
        for name, call, skip in probes
        if not mock and not skip
    }
    done, late = wait(pending.values(), timeout=_BUDGET)
    for future in late:
        future.cancel()
    for name, _, skip in probes:
        if mock or skip:
            rows.append(
                _row(name, "skipped", "Mock mode. No live request." if mock else skip)
            )
        elif pending[name] in done:
            rows.append(pending[name].result())
        else:
            detail = (
                "S3 check timed out. Download POSCAR works from the displayed result."
                if name == "S3"
                else "Check timed out."
            )
            rows.append(_row(name, "error", detail))
    return {"mode": "mock" if mock else "live", "checks": rows}
