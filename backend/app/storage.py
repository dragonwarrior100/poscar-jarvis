"""Builder artifacts use a private local store with optional S3 backups.

Other keys, including the Materials Project cache, remain S3-first. All S3
operations and Builder reads/writes have wall-clock budgets. Mock mode uses
only process memory.
"""

import logging
import os
import re
import stat
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)
DEV_MOCK = os.getenv("DEV_MOCK") == "1"

#: Wall-clock budget (seconds) for a single S3 call. Also used as the boto3
#: connect/read timeout so the client gives up on its own when it can.
_STORAGE_TIMEOUT_S = 10.0

#: Budget (seconds) for the full diagnostics put/get/delete probe.
_DIAG_TIMEOUT_S = 30.0

# A remote filesystem can stall in stat, read, fsync or rename. Limit both
# how long one file can delay a request and how many blocked threads can linger.
_LOCAL_BUDGET_S = 0.5
_LOCAL_SLOTS = threading.BoundedSemaphore(8)

_memory: dict[str, bytes] = {}
_memory_lock = threading.Lock()
_s3: Any = None


class StorageTimeout(Exception):
    """A storage read exceeded its wall-clock budget and was abandoned.

    Raised by :func:`get` when the S3 call does not finish in time. Callers
    should map this to a 504 ("storage read timed out"), not a 404: the data
    may exist but the backend could not reach storage within the deadline.
    """


#: Backwards-compatible aliases (module namespace) for the timeout signal.
StorageTimeoutError = StorageTimeout
TimeoutError = StorageTimeout


def _exc_name(e: BaseException) -> str:
    """Exception type name only — never str(e), which can leak endpoint
    URLs, bucket names, or key material from boto3 error messages."""
    return type(e).__name__


def _init() -> None:
    global _s3
    if DEV_MOCK:
        _s3 = None
        return
    # A pilot can start without its workspace Secret. Do not silently switch
    # partial credentials to the default AWS endpoint or a fallback bucket.
    if os.getenv("S3_REQUIRE_WORKSPACE") == "1" and not all(
        os.getenv(key, "").strip()
        for key in (
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_ENDPOINT_URL",
            "S3_BUCKET",
        )
    ):
        _s3 = None
        return
    try:
        import boto3
        from botocore.config import Config

        config = Config(
            connect_timeout=int(_STORAGE_TIMEOUT_S),
            read_timeout=_STORAGE_TIMEOUT_S,
            retries={"max_attempts": 1},
        )
        _s3 = boto3.client(
            "s3",
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
            region_name=os.getenv("AWS_DEFAULT_REGION"),
            endpoint_url=os.getenv("AWS_ENDPOINT_URL"),
            config=config,
        )
    except Exception as e:  # noqa: BLE001 - degrade to memory, never crash startup
        log.warning("S3 client init failed; using in-memory cache: %s", _exc_name(e))
        _s3 = None


_init()


def _bucket() -> str:
    return os.getenv("S3_BUCKET", "poscar-jarvis")


def _prefix() -> str:
    return (os.getenv("S3_PREFIX") or "").strip("/")


def _key(key: str) -> str:
    p = _prefix()
    return f"{p}/{key}" if p else key


def _with_timeout(
    fn: Callable[[], Any], description: str, timeout: float, *, local: bool = False
) -> tuple[bool, Any]:
    """Run ``fn()`` under a wall-clock deadline on a daemon thread.

    Returns ``(True, result)`` on success, ``(False, exception)`` on failure, or
    ``(False, None)`` if the deadline or local concurrency limit was reached.
    A stalled daemon keeps its local slot until its filesystem call returns.
    """
    backend = "Local" if local else "S3"
    box: dict[str, tuple[bool, Any]] = {}

    def run() -> None:
        try:
            box["r"] = (True, fn())
        except Exception as e:  # noqa: BLE001 - caller decides how to degrade
            box["r"] = (False, e)
        finally:
            if local:
                _LOCAL_SLOTS.release()

    thread = threading.Thread(
        target=run, daemon=True, name=f"poscar-{backend}-{description}"
    )
    if local and not _LOCAL_SLOTS.acquire(blocking=False):
        return False, None
    try:
        thread.start()
    except RuntimeError as exc:
        if local:
            _LOCAL_SLOTS.release()
        return False, exc
    thread.join(timeout)
    if thread.is_alive():
        log.warning("%s %s timed out after %.1fs", backend, description, timeout)
        return False, None
    ok, value = box.get("r", (False, None))
    if not ok and value is not None:
        # Sanitized: type name only, never str(e) — boto3 messages embed
        # bucket names and endpoint URLs.
        log.warning("%s %s failed: %s", backend, description, _exc_name(value))
    return ok, value


# Only UUID Builder outputs are eligible for filesystem storage. Never map
# general S3 keys, user paths, or the configurable S3 prefix onto the volume.
_ARTIFACT = re.compile(
    r"poscars/([0-9a-f]{32}|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})/(POSCAR|meta\.json)"
)
_BACKUP_BUDGET_S = 2.0


def _path(key: str, *, create: bool = False) -> Path | None:
    match = _ARTIFACT.fullmatch(key)
    if DEV_MOCK or not match:
        return None
    root = Path(os.getenv("POSCAR_DIR") or "/tmp/poscar-jarvis-poscars")
    directory = root / match[1]
    for folder in (root, directory):
        if create:
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = folder.lstat()
        # Refuse symlinks or a public/unowned directory pre-created in /tmp.
        # Never chmod an existing directory selected by the operator.
        if (
            not stat.S_ISDIR(info.st_mode)
            or info.st_uid != os.geteuid()
            or info.st_mode & 0o077
        ):
            raise PermissionError
    return directory / match[2]


def _write_local(key: str, data: bytes) -> bool:
    """Publish complete files atomically. Keep a memory copy if local disk fails."""
    deadline = time.monotonic() + _LOCAL_BUDGET_S

    def publish() -> bool:
        path = _path(key, create=True)
        if path is None:
            return False
        with tempfile.NamedTemporaryFile(
            dir=path.parent, delete_on_close=False
        ) as temp:
            temp.write(data)
            temp.flush()
            os.fsync(temp.fileno())
            if time.monotonic() >= deadline:
                return False
            os.replace(temp.name, path)
        return True

    if not DEV_MOCK:
        ok, saved = _with_timeout(publish, "Builder write", _LOCAL_BUDGET_S, local=True)
        if ok and saved:
            return True
    with _memory_lock:
        _memory[_key(key)] = data
    return DEV_MOCK


def _read_disk(key: str) -> bytes | None:
    try:
        path = _path(key)
        if path is not None:
            info = path.lstat()
            if (
                stat.S_ISREG(info.st_mode)
                and info.st_uid == os.geteuid()
                and not info.st_mode & 0o077
            ):
                return path.read_bytes()
    except FileNotFoundError:
        pass
    return None


def get_local(key: str) -> bytes | None:
    """Prefer fallback bytes when a previous write stalled on the same disk."""
    with _memory_lock:
        cached = _memory.get(_key(key))
    if cached is not None or DEV_MOCK or not _ARTIFACT.fullmatch(key):
        return cached
    ok, value = _with_timeout(
        lambda: _read_disk(key), "Builder read", _LOCAL_BUDGET_S, local=True
    )
    if not ok and (value is None or _exc_name(value) == "TimeoutError"):
        raise StorageTimeout("Local Builder read timed out")
    return value if ok else None


def put_build(job_id: str, poscar: bytes, meta: bytes) -> str | None:
    """Write both local files before one bounded backup attempt. Return any warning."""
    key = f"poscars/{job_id}/POSCAR"
    metadata = f"poscars/{job_id}/meta.json"
    if not _ARTIFACT.fullmatch(key):
        raise ValueError("Invalid Builder job ID")
    on_disk = put(key, poscar, local_only=True)
    meta_saved = put(metadata, meta, local_only=True)
    if DEV_MOCK and _s3 is None:
        return (
            None
            if on_disk and meta_saved
            else "Failed to persist Builder files in memory."
        )

    location = (
        "A local POSCAR copy was saved. It may be temporary."
        if on_disk
        else "Disk save unconfirmed. A copy is in this worker's memory. Download it now."
    )
    if _s3 is None:
        return f"S3 backup unavailable. {location}"

    budget = min(_STORAGE_TIMEOUT_S, _BACKUP_BUDGET_S)
    deadline = time.monotonic() + budget
    primary_done = threading.Event()

    def backup() -> bool:
        _s3.put_object(Bucket=_bucket(), Key=_key(key), Body=poscar)
        primary_done.set()
        if time.monotonic() >= deadline:
            return False
        _s3.put_object(Bucket=_bucket(), Key=_key(metadata), Body=meta)
        return True

    ok, backed_up = _with_timeout(backup, "Builder backup", budget)
    if not ok or not backed_up:
        if primary_done.is_set():
            notice = "S3 saved the POSCAR. The optional filename metadata backup was not confirmed."
            return notice if on_disk else f"{notice} {location}"
        return f"S3 POSCAR backup was not confirmed. {location}"
    if not on_disk:
        return "S3 saved the POSCAR. The local disk copy was not confirmed."
    if not meta_saved:
        return "Local filename metadata was not confirmed. The POSCAR is available."
    return None


def put(
    key: str, data: bytes, timeout: float | None = None, *, local_only: bool = False
) -> bool:
    """Write a key, retaining a local artifact even if S3 hangs or fails."""
    artifact = bool(_ARTIFACT.fullmatch(key))
    if artifact:
        saved = _write_local(key, data)
        if local_only or _s3 is None:
            return saved
    elif local_only:
        raise ValueError("Only Builder artifacts support local-only writes")

    k = _key(key)
    if _s3 is not None:
        budget = _STORAGE_TIMEOUT_S if timeout is None else timeout
        ok, _ = _with_timeout(
            lambda: _s3.put_object(Bucket=_bucket(), Key=k, Body=data),
            "put",
            budget,
        )
        if ok or artifact:
            return ok
    with _memory_lock:
        _memory[k] = data
    return _s3 is None


def get(
    key: str, timeout: float | None = None, *, skip_local: bool = False
) -> bytes | None:
    """Check immutable Builder outputs locally unless the caller already tried."""
    local_timeout = False
    if not skip_local and _ARTIFACT.fullmatch(key):
        try:
            cached = get_local(key)
            if cached is not None:
                return cached
        except StorageTimeout:
            local_timeout = True
    k = _key(key)
    if _s3 is not None:
        budget = _STORAGE_TIMEOUT_S if timeout is None else timeout
        ok, value = _with_timeout(
            lambda: _s3.get_object(Bucket=_bucket(), Key=k)["Body"].read(),
            "get",
            budget,
        )
        if ok and value is not None:
            return value
        if not ok and (
            value is None
            or _exc_name(value)
            in {"ReadTimeoutError", "ConnectTimeoutError", "TimeoutError"}
        ):
            raise StorageTimeout(f"storage get exceeded {budget}s budget")
    with _memory_lock:
        cached = _memory.get(k)
    if cached is None and local_timeout:
        raise StorageTimeout("Local Builder read timed out")
    return cached


def delete(key: str, timeout: float | None = None) -> None:
    k = _key(key)
    try:
        path = _path(key)
        if path is not None:
            path.unlink(missing_ok=True)
    except FileNotFoundError:
        pass
    except OSError as exc:
        log.warning("Local Builder delete failed: %s", _exc_name(exc))
    if _s3 is not None:
        budget = _STORAGE_TIMEOUT_S if timeout is None else timeout
        ok, _err = _with_timeout(
            lambda: _s3.delete_object(Bucket=_bucket(), Key=k),
            "delete",
            budget,
        )
        if not ok:
            log.warning("S3 delete failed or timed out; object may remain")
    with _memory_lock:
        _memory.pop(k, None)


def diagnostics() -> dict:
    payload = b"poscar-jarvis-diag"
    if DEV_MOCK or _s3 is None:
        k = _key("diag/" + str(uuid.uuid4()) + ".txt")
        with _memory_lock:
            _memory[k] = payload
            got = _memory.get(k)
            _memory.pop(k, None)
        if got != payload:
            return {"ok": False, "error": "memory read-back mismatch"}
        return {"ok": True, "mode": "memory"}
    k = _key("diag/" + str(uuid.uuid4()) + ".txt")

    def _probe() -> None:
        _s3.put_object(Bucket=_bucket(), Key=k, Body=payload)
        try:
            got_ = _s3.get_object(Bucket=_bucket(), Key=k)["Body"].read()
            if got_ != payload:
                raise RuntimeError("read-back mismatch")
        finally:
            _s3.delete_object(Bucket=_bucket(), Key=k)

    # Whole probe (put + read-back + delete) under one wall-clock budget;
    # _with_timeout already logs the sanitized failure type name.
    ok, value = _with_timeout(_probe, "diagnostics", _DIAG_TIMEOUT_S)
    if ok:
        return {"ok": True, "mode": "s3"}
    if value is None:
        return {"ok": False, "error": "timed out"}
    # Sanitized error text: exception type name only, so the diagnostics
    # response can never echo bucket names or endpoint URLs.
    return {"ok": False, "error": _exc_name(value)}
