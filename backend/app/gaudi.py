"""Client for the single- and multi-HPU Voyager Studio deployments."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import time
import zipfile
from collections import defaultdict
from collections.abc import Callable, Mapping

import httpx
import numpy as np
from pymatgen.core import Structure

from app import relaxation_review
from app.campaign_structures import checked, flags, parse_poscar

MAX_ZIP = 64 * 1024**2
# Leave room for the original, final and selected POSCARs in a result.
# No file-count budget. Check the actual byte limits on upload and download.
_TARGET_BYTES = 20 * 1024**2
SELECTED = {"relaxed", "low energy", "diversity"}


def service() -> str:
    return (
        ""
        if os.getenv("DEV_MOCK") == "1"
        else os.getenv("GAUDI_STUDIO_URL", "").rstrip("/")
    )


def files_for(cases: Mapping[str, dict], cell: str) -> dict[str, str]:
    files = {}
    for cid, case in cases.items():
        files[f"{cid}/POSCAR"] = case["poscar"]
        files[f"{cid}/case.json"] = json.dumps({"family": case["family"], "cell": cell})
    return files


Notify = Callable[[str, str | None], None]
Stop = Callable[[], None]


class StudioHTTPError(httpx.HTTPStatusError):
    """An HTTP failure with a user-safe message, independent of the server body."""

    def __init__(self, response: httpx.Response, phase: str) -> None:
        status = response.status_code
        method = "POST" if phase == "upload" else "GET"
        if status in (401, 403):
            hint = "Check access to the private Studio service and its session."
        elif status == 404 and phase in ("poll", "download"):
            hint = "Check whether Studio restarted or the job is missing before resubmitting."
        elif status == 404 or response.is_redirect:
            hint = "Check that the private service URL points to Gaudi Studio."
        elif phase == "upload" and status in (400, 413, 422):
            hint = "Check Studio's 64 MiB upload limit, model and cell settings."
            if status == 400:
                # Older Studio versions used this error for large, valid file maps.
                # Never retry the upload or echo the response body.
                try:
                    error = response.json()
                except (ValueError, RecursionError):
                    error = None
                if error == {"error": "Select a folder containing POSCAR files."}:
                    hint = "Check that Studio is running the updated Gaudi Studio YAML without the file-count limit."
        elif phase == "upload":
            hint = "Check Studio before resubmitting. JARVIS did not retry this upload."
        else:
            hint = "Check the Studio service and job log."
        super().__init__(
            f"Studio {phase} failed ({method} HTTP {status}). {hint}",
            request=response.request,
            response=response,
        )


class StudioTransportError(httpx.HTTPError):
    """An upload may already have started even when the connection failed."""

    def __init__(self) -> None:
        super().__init__(
            "Studio upload (POST) lost its connection. Check Studio before resubmitting. "
            "The job may already be running."
        )


def _checked(response: httpx.Response, phase: str) -> httpx.Response:
    if not response.is_success:
        raise StudioHTTPError(response, phase)
    return response


def _client() -> httpx.Client:
    url = service()
    if not url:
        raise ValueError(
            "Gaudi is not configured. Export the studio directory and import its result ZIP."
        )
    # Bound each network operation, never the lifetime of a Studio job.
    return httpx.Client(base_url=url + "/", timeout=50, follow_redirects=False)


def _wait(seconds: int, stop: Stop) -> None:
    for _ in range(seconds):
        stop()
        time.sleep(1)


def _retry_read[T](
    read: Callable[[], T], job: str | None, notify: Notify, stop: Stop
) -> T:
    """Only GETs are replayable. Never retry a possibly accepted submission."""
    delay = 3
    while True:
        stop()
        try:
            return read()
        except StudioHTTPError as exc:
            if not exc.response.is_server_error and exc.response.status_code not in (
                408,
                429,
            ):
                raise
            reason = str(exc)
        except (httpx.UnsupportedProtocol, httpx.LocalProtocolError):
            raise
        except httpx.TransportError:
            reason = "Studio connection lost."
        notify(f"Gaudi · {reason} · reconnecting in {delay}s", job)
        _wait(delay, stop)
        delay = min(delay * 2, 30)


def _check_job(job: str) -> None:
    if not isinstance(job, str) or not re.fullmatch("[a-f0-9]{16}", job):
        raise ValueError("Unexpected Studio run ID")


def _encode(data: dict) -> bytes:
    return json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def _payload(cases: Mapping[str, dict], options: dict, *, chips: int = 1) -> bytes:
    data = {k: options[k] for k in ("mode", "cell", "model", "batch", "fmax", "keep")}
    if options.get("auto_batch") is True:
        data["auto_batch"] = True
    data.update(files=files_for(cases, options["cell"]), steps=1000, chips=chips)
    return _encode(data)


def _screen_key(case: dict) -> tuple[str, str]:
    # Every input already went through POSCAR validation. Use absolute
    # populations, never a reduced formula or a user-supplied label. Group
    # conservatively even if Studio may further split by cell or constraints.
    rows = case["poscar"].strip().splitlines()
    population: dict[str, int] = defaultdict(int)
    for symbol, count in zip(rows[5].split(), rows[6].split(), strict=True):
        population[symbol] += int(count)
    return case["family"], "".join(f"{k}{v}" for k, v in sorted(population.items()))


def submissions(
    cases: Mapping[str, dict], options: dict, stop: Stop | None = None
) -> list[list[str]]:
    """Preflight ordered Studio uploads without retaining structures or sending jobs.

    Never divide a potential comparison group across Studio shortlists, even
    when its members were originally interleaved with other compositions.
    """
    screen = options["mode"] == "screen"
    target = min(_TARGET_BYTES, MAX_ZIP)
    # Each nonempty file map contributes its contents plus a comma, except
    # the first. Count the real escaped UTF-8 bytes, as in run().
    overhead = len(_payload({}, options)) - 1
    used = overhead
    chunks: list[list[str]] = []
    groups: dict[tuple[str, str], tuple[list[str], int]] = {}

    def append(ids: list[str], cost: int) -> None:
        nonlocal used
        if overhead + cost > MAX_ZIP:
            if screen:
                raise ValueError(
                    "One screening family and composition exceeds Studio's 64 MiB "
                    "upload limit. Use Pre-relax all or reduce that group's orderings."
                )
            raise ValueError("One input exceeds Studio's 64 MiB upload limit.")
        if not chunks or used + cost > target:
            chunks.append([])
            used = overhead
        chunks[-1].extend(ids)
        used += cost

    for cid, case in cases.items():
        if stop:
            stop()
        files = files_for({cid: case}, options["cell"])
        cost = len(_encode(files)) - 1
        if screen:
            key = _screen_key(case)
            ids, size = groups.get(key, ([], 0))
            ids.append(cid)
            groups[key] = ids, size + cost
        else:
            append([cid], cost)
    for ids, size in groups.values():
        if stop:
            stop()
        append(ids, size)
    # Preserve the exact file order of an unsplit request.
    return [list(cases)] if len(chunks) == 1 else chunks


def run(cases: dict[str, dict], options: dict, notify: Notify, stop: Stop) -> bytes:
    """Submit at most once after acceptance. Never retry an ambiguous POST."""
    with _client() as client:
        session = _retry_read(
            lambda: _checked(client.get(""), "session"), None, notify, stop
        )
        # Old Studio only accepts one HPU. Negotiate before the first POST so
        # ambiguous upload failures never require re-submitting a job.
        count = session.headers.get("X-Studio-HPUs", "1")
        capacity = int(count) if count in ("2", "3", "4") else 1
        chips = min(capacity, max(1, len(cases)))
        page = session.text
        match = re.search(
            r"""const\s+session\s*=\s*["']([a-zA-Z0-9_-]{16,100})["']""", page
        )
        if not match:
            raise ValueError(
                "Studio session unavailable. Check the private service URL."
            )
        auto = options.get("auto_batch") is True
        tuning = auto and session.headers.get("X-Studio-Auto-Batch") == "1"
        payload = _payload(cases, {**options, "auto_batch": tuning}, chips=chips)
        if len(payload) > MAX_ZIP:
            raise ValueError(
                "Batch exceeds Studio's 64 MiB upload limit, split the run."
            )
        delay = 4
        while True:
            stop()
            try:
                response = client.post(
                    "runs",
                    headers={
                        "X-Studio-Session": match[1],
                        "Content-Type": "application/json",
                    },
                    content=payload,
                )
            except httpx.RequestError:
                raise StudioTransportError() from None
            if (
                response.status_code != 409
                or "already running" not in response.text.lower()
            ):
                break
            notify("Waiting for the current Studio batch", None)
            _wait(delay, stop)
            delay = min(delay * 2, 30)
        job = _checked(response, "upload").json()["id"]
        del payload, response
        _check_job(job)
        status = f"Gaudi · starting · {chips} HPU" + ("s" if chips != 1 else "")
        if auto:
            status += (
                " · auto batch"
                if tuning
                else f" · older Studio, fixed batch {options['batch']}"
            )
        notify(status, job)
        return _monitor(client, job, notify, stop, len(cases), options["fmax"])


def resume(
    job: str,
    notify: Notify,
    stop: Stop,
    *,
    total: int | None = None,
    target: float | None = None,
) -> bytes:
    """Reconnect to a saved Studio job using only status and download GETs."""
    _check_job(job)
    with _client() as client:
        return _monitor(client, job, notify, stop, total, target)


def _workers(rows: object) -> str:
    """Show only bounded numeric telemetry, never text from a remote log."""
    if not isinstance(rows, list) or not 1 <= len(rows) <= 4:
        return ""
    parts = []
    for rank, row in enumerate(rows, 1):
        if not isinstance(row, dict) or row.get("worker") != rank:
            return ""
        count, total, step = (row.get(k) for k in ("completed", "total", "step"))
        if type(count) is not int or not 0 <= count <= 10**9:
            return ""
        text = f"W{rank} {count}"
        if type(total) is int and count <= total <= 10**9:
            text += f"/{total}"
        if type(step) is int and 0 <= step <= 1000 and count != total:
            text += f" FIRE {step}"
            force = row.get("max_force")
            if type(force) in (int, float) and 0 <= force < 1e6:
                text += f" ({force:.3g} eV/Å)"
        size = row.get("batch_size")
        sizing = " (auto)" if row.get("auto_batch") is True else ""
        valid = type(size) is int and 1 <= size <= 16
        if len(rows) == 1:
            return f"Batch {size}{sizing}" if valid else ""
        if valid:
            text += f" batch {size}{sizing}"
        parts.append(text)
    return f"{len(parts)} HPUs · " + " · ".join(parts)


def _monitor(
    client: httpx.Client,
    job: str,
    notify: Notify,
    stop: Stop,
    total: int | None = None,
    target: float | None = None,
) -> bytes:
    path = f"runs/{job}"

    def status() -> dict:
        # JARVIS verifies the full report from the ZIP, so avoid sending it twice.
        return _checked(
            client.get(path, headers={"X-Studio-Progress": "only"}), "poll"
        ).json()

    def download() -> bytes:
        # Start from byte zero on every attempt, discarding any interrupted stream.
        result = bytearray()
        with client.stream("GET", f"{path}/download") as response:
            _checked(response, "download")
            for chunk in response.iter_bytes():
                stop()
                result.extend(chunk)
                if len(result) > MAX_ZIP:
                    raise ValueError("Studio ZIP exceeds 64 MiB")
        return bytes(result)

    while True:
        state = _retry_read(status, job, notify, stop)
        if state.get("state") == "complete":
            count = f"{total}/{total} processed · " if total is not None else ""
            notify(f"Gaudi · {count}downloading results", job)
            return _retry_read(download, job, notify, stop)
        if state.get("state") != "running":
            raise ValueError(f"Studio run {job} failed. Inspect the Studio log.")
        p = state.get("progress") or {}
        completed = p.get("completed", p.get("done", 0))
        completed = max(0, completed) if type(completed) is int else 0
        if total is not None:
            parts = [f"Gaudi · {min(total, completed)}/{total} processed"]
        else:
            parts = [f"Gaudi · {completed} processed"]
        phase = p.get("stage")
        if phase in (
            "Preparing",
            "Loading model",
            "Checking forces against CPU",
            "Relaxing",
            "Finalizing",
        ):
            parts.append(phase)
        if workers := _workers(p.get("workers")):
            parts.append(workers)
        step = p.get("step")
        if type(step) is int and 0 <= step <= 1000:
            parts.append(f"FIRE {step}/1000")
        force = p.get("max_force")
        if type(force) in (int, float) and 0 <= force < math.inf:
            parts.append(f"Batch max force {force:.4g} eV/Å")
        if target is not None:
            parts.append(f"Target {target:g} eV/Å")
        notify(" · ".join(parts), job)
        _wait(3, stop)


def _verify(
    original: str, final: str, cell: str, slab: bool = False
) -> tuple[list[dict], Structure, np.ndarray, Structure]:
    """Check the final structure and keep the parsed original for screening."""
    a = parse_poscar(original)
    b = a if final == original else parse_poscar(final)
    free = flags(a)
    if b is not a and (a.species != b.species or not np.array_equal(free, flags(b))):
        raise ValueError("Gaudi changed species order or constraints")
    if cell == "fixed":
        if not np.allclose(a.lattice.matrix, b.lattice.matrix, atol=1e-6, rtol=0):
            raise ValueError("Gaudi changed the fixed cell")
    elif not free.all():
        raise ValueError("Bulk relaxation cannot have constraints")
    if not free.all():
        shift = a.frac_coords - b.frac_coords
        if np.any(np.abs((shift - np.rint(shift))[~free]) > 1e-6):
            raise ValueError("Gaudi changed frozen coordinates")
    return checked(b, slab=slab), a, free, b


def _number(value: object) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Expected finite numerical Studio metadata")
    return float(value)


def read_results(
    blob: bytes, cases: dict[str, dict], expected: dict | None = None
) -> tuple[dict, dict]:
    """Reconcile by original bytes instead of untrusted file order. Never extract archive paths."""
    # Ordered dictionaries preserve the previous last-in-first-out fallback
    # and avoid repeated linear searches when many inputs are identical.
    pending: dict[str, dict[str, None]] = defaultdict(dict)
    for cid, case in cases.items():
        pending[case["sha"]][cid] = None
    unambiguous: set[str] = set()
    resolved = {}
    minima = {}
    fingerprints = {}
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        # A Studio result can include originals, finals, VASP copies,
        # logs and metadata for each input. Scale with our saved input
        # count, never with a count claimed by an untrusted archive.
        members = z.infolist()
        if len(members) > 64 + 8 * len(cases):
            raise ValueError("Too many Studio ZIP entries for the submitted batch")
        names = {f.filename for f in members}
        if (
            len(names) != len(members)
            or sum(f.file_size for f in members) > 256 * 1024**2
        ):
            raise ValueError("Ambiguous or oversized Studio ZIP")

        def read(path: str, limit: int = 1_000_000) -> bytes:
            if path not in names or z.getinfo(path).file_size > limit:
                raise ValueError(f"Missing or oversized Studio file {path}")
            return z.read(path)

        # Keep compatibility with small archives. Allow more metadata for
        # larger runs based on locally known inputs, inside the aggregate budget.
        plan = json.loads(read("plan.json", max(4_000_000, 1024 * len(cases))))
        opts = plan["options"]
        mode = opts["mode"]
        if mode not in {"screen", "relax"} or opts["cell"] not in {"fixed", "bulk"}:
            raise ValueError("Unknown Studio settings")
        if (
            opts.get("model") not in {"matpes", "omat", "r2scan", "surface", "molecule"}
            or not 0 < _number(opts["fmax"]) <= 1
        ):
            raise ValueError("Unexpected Studio model or force threshold")
        if any(
            type(opts.get(k)) is not int or not 1 <= opts[k] <= limit
            for k, limit in (("batch", 16), ("keep", 100))
        ):
            raise ValueError("Unsupported Studio batch or shortlist size")
        if expected and any(
            opts[k] != expected[k]
            for k in ("mode", "model", "cell", "fmax", "keep", "batch")
            if k in expected
        ):
            raise ValueError("Studio settings mismatch")
        data = json.loads(read("results.json", max(8_000_000, 2048 * len(cases))))
        rows = data["results"]
        if len(rows) != len(cases) or data["summary"]["inputs"] != len(cases):
            raise ValueError("ZIP must cover exactly the exported candidates")
        seen = set()
        claimed = {
            f"for-vasp/{r['id']}/POSCAR" for r in rows if r["selection"] in SELECTED
        }
        staged = {
            n for n in names if n.startswith("for-vasp/") and n.endswith("/POSCAR")
        }
        if (
            claimed != staged
            or len(claimed) != data["summary"]["staged"]
            or mode != data["summary"]["mode"]
        ):
            raise ValueError("Studio shortlist does not match summary")
        for r in rows:
            uid = r["id"]
            if not re.fullmatch(r"[\w.+-]{1,96}", uid) or uid in seen:
                raise ValueError("Invalid or duplicate Studio identifier")
            seen.add(uid)
            folder = "all/" + uid + "/"
            sha = hashlib.sha256(read(folder + "POSCAR.original")).hexdigest()
            matches = pending.get(sha)
            if not matches or sha != r.get("source_sha256", sha):
                raise ValueError("Studio source hashes do not match this workflow")
            name = r["case"].split("/")[-1]
            if name in matches:
                del matches[name]
                cid = name
            else:
                # Matches only shrink. Once a hash has a single possible
                # family, all later unnamed matches are also unambiguous.
                if sha not in unambiguous:
                    if len({cases[i]["family"] for i in matches}) > 1:
                        raise ValueError(
                            "Identical inputs across families require the original case folders"
                        )
                    unambiguous.add(sha)
                cid, _ = matches.popitem()
            if r["status"] == "ERROR":
                resolved[cid] = {
                    "selection": "error",
                    "error": "Studio could not relax this candidate.",
                }
                continue
            if r.get("cell") != opts["cell"]:
                raise ValueError("Inconsistent cell policy in Studio output")
            case = cases[cid]
            final_bytes = read(folder + "POSCAR")
            final = final_bytes.decode()
            checks, original, free, relaxed = _verify(
                case["poscar"], final, opts["cell"], case.get("slab", False)
            )
            selection = r["selection"]
            if selection in SELECTED and read(f"for-vasp/{uid}/POSCAR") != final_bytes:
                raise ValueError(
                    "Shortlisted geometry differs from the reviewed Studio output"
                )
            if selection not in SELECTED | {"duplicate", "reserve", "review"}:
                raise ValueError("Unknown Studio selection")
            if (
                r["status"] != "READY"
                or r.get("converged") is not True
                or r.get("changed_pairs")
                or not 0
                <= _number(r["final_force_eV_A"])
                <= _number(opts["fmax"]) + 1e-6
            ):
                selection = "review"
            if (mode == "relax" and selection not in {"review", "relaxed"}) or (
                mode == "screen" and selection == "relaxed"
            ):
                raise ValueError("Selection is inconsistent with Studio mode")
            resolved[cid] = {
                "poscar": final,
                "checks": checks,
                "selection": selection,
                "energy_eV": _number(r["energy_eV"]),
                "group": str(r["group"]),
                "force": _number(r["final_force_eV_A"]),
                "steps": int(r["steps"]),
                "note": str(r.get("notes", ""))[:500],
                "studio_case": uid,
            }
            changes = r.get("changed_pairs")
            if isinstance(changes, list):
                resolved[cid]["changed_pairs"] = len(changes)
            # Reuse the verified coordinates. A failed measurement must never
            # discard a valid relaxation or mark a flagged case as converged.
            try:
                resolved[cid]["geometry_change"] = relaxation_review.geometry_change(
                    original, relaxed
                )
            except (
                ValueError,
                FloatingPointError,
                RuntimeError,
                np.linalg.LinAlgError,
            ):
                pass
            if selection == "review":
                continue
            # Every accepted result still needs its original family.
            family = case["family"]
            if mode == "screen":
                # Compare the original geometries only. Relaxed coordinates
                # or relaxed cells must never influence group membership.
                signature = (
                    family,
                    tuple(original.species),
                    free.tobytes(),
                    original.frac_coords[~free].round(6).tobytes(),
                    original.lattice.matrix.round(7).tobytes()
                    if opts["cell"] == "fixed"
                    else None,
                )
                group = resolved[cid]["group"]
                if fingerprints.setdefault(group, signature) != signature:
                    raise ValueError(
                        "Studio mixed comparison families, species, fixed geometries or cells"
                    )
                minima[group] = min(
                    minima.get(group, math.inf), resolved[cid]["energy_eV"]
                )
    if mode == "screen":
        for row in resolved.values():
            if row["selection"] not in {"error", "review"}:
                row["delta_eV"] = row["energy_eV"] - minima[row["group"]]
    metadata = {
        "model": plan["model"],
        "digest": plan.get("digest"),
        "options": {
            k: opts.get(k)
            for k in (
                "mode",
                "model",
                "fmax",
                "batch",
                "steps",
                "keep",
                "diverse",
                "cell",
                "duplicate",
                "device",
            )
        },
        "libraries": plan.get("libraries", {}),
    }
    workers = opts.get("workers")
    if type(workers) is int and 1 <= workers <= 4:
        metadata["workers"] = workers
    if opts.get("auto_batch") is True:
        metadata["options"]["auto_batch"] = True
        if tuning := _tuning(
            data["summary"].get("batch_tuning"), metadata.get("workers")
        ):
            metadata["batch_tuning"] = tuning
    return resolved, metadata


def _tuning(rows: object, workers: int | None) -> list[dict[str, int]]:
    """Retain only bounded measurements, never arbitrary fields from ZIPs."""
    if not isinstance(rows, list) or len(rows) != workers:
        return []
    fields = {
        "worker": 4,
        "batch_size": 16,
        "best_size": 16,
        "splits": 10**9,
        "batches": 10**9,
    }
    clean = []
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict) or row.get("worker") != i:
            return []
        if any(
            type(row.get(k)) is not int or not 0 <= row[k] <= limit
            for k, limit in fields.items()
        ):
            return []
        clean.append({k: row[k] for k in fields})
    return clean
