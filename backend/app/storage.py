import os, logging, uuid
log = logging.getLogger(__name__)
DEV_MOCK = os.getenv("DEV_MOCK") == "1"
_memory = {}
_s3 = None
def _init():
    global _s3
    if DEV_MOCK:
        _s3 = None; return
    try:
        import boto3
        _s3 = boto3.client("s3", aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"), aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"), region_name=os.getenv("AWS_DEFAULT_REGION"), endpoint_url=os.getenv("AWS_ENDPOINT_URL"))
    except Exception as e:
        log.warning("S3 client init failed; using in-memory cache: %s", e); _s3 = None
_init()
def _bucket(): return os.getenv("S3_BUCKET", "poscar-jarvis")
def _prefix(): return (os.getenv("S3_PREFIX") or "").strip("/")
def _key(key):
    p = _prefix(); return f"{p}/{key}" if p else key
def put(key, data):
    k = _key(key)
    if _s3 is not None:
        try:
            _s3.put_object(Bucket=_bucket(), Key=k, Body=data); return
        except Exception as e:
            log.warning("S3 put failed; falling back to memory: %s", e)
    _memory[k] = data

def get(key):
    k = _key(key)
    if _s3 is not None:
        try:
            r = _s3.get_object(Bucket=_bucket(), Key=k); return r["Body"].read()
        except Exception as e:
            log.warning("S3 get failed; trying memory: %s", e)
    return _memory.get(k)
def delete(key):
    k = _key(key)
    if _s3 is not None:
        try: _s3.delete_object(Bucket=_bucket(), Key=k)
        except Exception as e: log.warning("S3 delete failed: %s", e)
    _memory.pop(k, None)
def diagnostics():
    payload = b"poscar-jarvis-diag"
    if DEV_MOCK or _s3 is None:
        k = _key("diag/" + str(uuid.uuid4()) + ".txt")
        _memory[k] = payload
        if _memory.get(k) != payload: return {"ok": False, "error": "memory read-back mismatch"}
        _memory.pop(k, None); return {"ok": True, "mode": "memory"}
    k = _key("diag/" + str(uuid.uuid4()) + ".txt")
    try:
        _s3.put_object(Bucket=_bucket(), Key=k, Body=payload)
        got = _s3.get_object(Bucket=_bucket(), Key=k)["Body"].read()
        if got != payload: raise RuntimeError("read-back mismatch")
        _s3.delete_object(Bucket=_bucket(), Key=k)
        return {"ok": True, "mode": "s3"}
    except Exception as e:
        return {"ok": False, "error": str(e)}
