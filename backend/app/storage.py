"""S3-backed key/value store with an in-memory fallback.

Every S3 interaction is bounded by ``_STORAGE_TIMEOUT_S`` (wall clock): the
call runs on a daemon thread and is abandoned if it exceeds the budget, so a
hung S3 endpoint can never stall a request. A read that exceeds its budget
raises :class:`StorageTimeout` so callers can map it to 504. Failed or
timed-out writes (and failed reads) log a sanitized warning (never key
material) and fall back to the in-memory store. In DEV_MOCK mode the client
is never created and everything is memory.
"""

import logging
import os
import threading
import uuid
from typing import Any, Callable

log = logging.getLogger(__name__)
DEV_MOCK = os.getenv("DEV_MOCK") == "1"

#: Wall-clock budget (seconds) for a single S3 call. Also used as the boto3
#: connect/read timeout so the client gives up on its own when it can.
_STORAGE_TIMEOUT_S = 10.0

#: Budget (seconds) for the full diagnostics put/get/delete probe.
_DIAG_TIMEOUT_S = 30.0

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
TimeoutError = StorageTimeout  # noqa: A001 - deliberate builtin shadow, per contract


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
        for key in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_ENDPOINT_URL", "S3_BUCKET")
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
    fn: Callable[[], Any], description: str, timeout: float
) -> tuple[bool, Any]:
    """Run ``fn()`` under a wall-clock deadline on a daemon thread.

    Returns ``(True, result)`` on success and ``(False, None)`` on timeout or
    error, after logging a warning. The abandoned thread keeps running in the
    background but is a daemon, so it never blocks process exit and its
    eventual result is discarded.
    """
    box: dict[str, tuple[bool, Any]] = {}

    def run() -> None:
        try:
            box["r"] = (True, fn())
        except Exception as e:  # noqa: BLE001 - caller decides how to degrade
            box["r"] = (False, e)

    thread = threading.Thread(
        target=run, daemon=True, name=f"poscar-s3-{description}"
    )
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        log.warning("S3 %s timed out after %.1fs", description, timeout)
        return False, None
    ok, value = box.get("r", (False, None))
    if not ok and value is not None:
        # Sanitized: type name only, never str(e) — boto3 messages embed
        # bucket names and endpoint URLs.
        log.warning("S3 %s failed; degrading to memory: %s", description, _exc_name(value))
    return ok, value


def put(key: str, data: bytes, timeout: float | None = None) -> bool:
    """Best-effort write: S3 within the timeout, then memory fallback.

    Returns True only when the S3 write succeeded. On timeout or S3 failure
    the payload still lands in the in-memory store (so this process can keep
    serving it), a sanitized warning is logged, and False is returned so the
    caller can warn that the artifact may not survive this process. In
    DEV_MOCK mode (no S3 client) the memory store *is* the store and True is
    returned on a successful memory write.
    """
    k = _key(key)
    if _s3 is None:
        with _memory_lock:
            _memory[k] = data
        return True
    budget = _STORAGE_TIMEOUT_S if timeout is None else timeout
    ok, _err = _with_timeout(
        lambda: _s3.put_object(Bucket=_bucket(), Key=k, Body=data),
        "put",
        budget,
    )
    if ok:
        return True
    # _with_timeout already logged the sanitized failure; keep the payload
    # in memory so downloads still work from this process.
    with _memory_lock:
        _memory[k] = data
    return False


def get(key: str, timeout: float | None = None) -> bytes | None:
    """Read a key: S3 within the timeout, then memory fallback.

    Raises:
        StorageTimeout: the S3 read did not finish within its wall-clock
            budget (default ``_STORAGE_TIMEOUT_S``). The read was abandoned;
            the caller should surface a 504, not a 404.

    Returns the value, or None when the key is absent. An S3 error (including
    the missing-key NoSuchKey error) is logged sanitized and the in-memory
    store is consulted as a fallback, so a write that earlier degraded to
    memory can still be read back.
    """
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
        if not ok and value is None:
            # Thread still alive at the deadline: the wall-clock budget was
            # exhausted and the read was abandoned.
            raise StorageTimeout(f"storage get exceeded {budget}s budget")
        # S3 error (including missing key): _with_timeout logged the
        # sanitized exception type; fall through to the memory fallback.
    with _memory_lock:
        return _memory.get(k)


def delete(key: str, timeout: float | None = None) -> None:
    k = _key(key)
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
