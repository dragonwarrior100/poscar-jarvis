"""Build a private, self-contained Voyager pilot from a clean checkout and Vite build."""

import argparse
import base64
import hashlib
import importlib.metadata
import json
import lzma
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
NAME = "poscar-jarvis-test"
# Existing Python 3.12 runtime from main's successful GHCR build (run 45934319004).
IMAGE = "ghcr.io/dragonwarrior100/poscar-jarvis@sha256:af1d9d11687bc986beaa4f4266bb9a9a5bac633886819d4af974166e6d9e47d5"
CHUNK = 150_000  # base64 stays below kubectl's last-applied annotation limit
SECRETS = {
    "materials-project-keys": ("ASU_API_KEY", "MP_API_KEY", "OPENALEX_API_KEY"),
    "s3-workspace": (
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_DEFAULT_REGION",
        "AWS_ENDPOINT_URL",
        "S3_BUCKET",
        "S3_PREFIX",
    ),
}
BOOT = """\
import hashlib, json, lzma, os, sys, tempfile
from pathlib import Path
data = b"".join(p.read_bytes() for p in sorted(Path("/bundle").glob("part-*")))
if hashlib.sha256(data).hexdigest() != os.environ["BUNDLE_SHA256"]:
    raise SystemExit("Preview bundle incomplete or damaged")
root = Path(tempfile.mkdtemp(dir=Path.cwd()))
for name, text in json.loads(lzma.decompress(data, memlimit=64*1024**2)).items():
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise SystemExit("Invalid preview file")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
os.chdir(root)
os.environ["PYTHONPATH"] = str(root)
os.execv(sys.executable, [sys.executable, "-m", "uvicorn", "app.main:app",
    "--host", "0.0.0.0", "--port", "8888", "--workers", "1"])
"""


def payload() -> bytes:
    files: dict[str, str] = {}

    def add(path: Path, name: str) -> None:
        if path.is_symlink() or not path.is_file() or name in files:
            raise ValueError(f"Unexpected file {name}")
        files[name] = path.read_text(encoding="utf-8")

    paths = (
        subprocess.check_output(["git", "ls-files", "-z", "backend/app"], cwd=ROOT)
        .decode()
        .split("\0")
    )
    for item in paths:
        path = ROOT / item
        if path.suffix == ".py" or item in {
            "backend/app/data/registry.yaml",
            "backend/app/data/stiffness.yaml",
            "backend/app/prompts/interpret.md",
            "backend/app/prompts/narrate.md",
        }:
            add(path, path.relative_to(ROOT / "backend").as_posix())
    add(ROOT / "scripts/jarvis_stage.py", "scripts/jarvis_stage.py")
    web = ROOT / "frontend/dist"
    add(web / "index.html", "app/static/index.html")
    for path in sorted((web / "assets").iterdir()):
        if path.suffix not in {".js", ".css"}:
            raise ValueError(f"Check unexpected frontend asset {path.name}")
        add(path, f"app/static/assets/{path.name}")
    # The pinned base image predates the filelock dependency. Include its license.
    dist = importlib.metadata.distribution("filelock")
    for entry in dist.files or []:
        if entry.parts[0] == "filelock" and entry.suffix == ".py":
            add(Path(dist.locate_file(entry)), entry.as_posix())
        elif entry.name == "LICENSE":
            add(Path(dist.locate_file(entry)), "filelock/LICENSE")
    for name in (
        "filelock/LICENSE",
        "filelock/__init__.py",
        "app/workflow_checks.py",
        "app/main.py",
        "app/workflows.py",
    ):
        if not files.get(name):
            raise ValueError(f"Preview is missing {name}")
    raw = json.dumps(files, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return lzma.compress(raw.encode())


def manifest(data: bytes) -> list[dict]:
    digest = hashlib.sha256(data).hexdigest()
    config, deployment, service = yaml.safe_load_all(
        (ROOT / "k8s/deployment.yaml").read_text(encoding="utf-8")
    )
    labels = {"app": NAME}
    maps = []
    for i, start in enumerate(range(0, len(data), CHUNK)):
        maps.append(
            {
                "apiVersion": "v1",
                "kind": "ConfigMap",
                "immutable": True,
                "metadata": {
                    "name": f"{NAME}-{digest[:12]}-{i}",
                    "labels": labels.copy(),
                },
                "binaryData": {
                    f"part-{i:03d}": base64.b64encode(
                        data[start : start + CHUNK]
                    ).decode()
                },
            }
        )
    values = {
        **config["data"],
        "BUNDLE_SHA256": digest,
        "WORKFLOW_DEFAULT_MODE": "off",
        "WORKFLOW_DIR": "/work/runs",
        "DEV_MOCK": "0",
        "LOG_LEVEL": "warning",
        "AWS_EC2_METADATA_DISABLED": "true",
        "S3_REQUIRE_WORKSPACE": "1",
    }
    if set(values).intersection(k for keys in SECRETS.values() for k in keys):
        raise ValueError("Credentials must only come from Secrets")
    env = [{"name": key, "value": value} for key, value in values.items()]
    for secret, keys in SECRETS.items():
        for key in keys:
            ref = {"name": secret, "key": key, "optional": True}
            env.append({"name": key, "valueFrom": {"secretKeyRef": ref}})

    deployment["metadata"] = {"name": NAME, "labels": labels.copy()}
    spec = deployment["spec"]
    spec.update(strategy={"type": "Recreate"}, selector={"matchLabels": labels.copy()})
    spec["template"]["metadata"]["labels"] = labels.copy()
    pod = spec["template"]["spec"]
    pod["securityContext"] = {
        "runAsNonRoot": True,
        "runAsUser": 1000,
        "runAsGroup": 1000,
        "fsGroup": 1000,
        "seccompProfile": {"type": "RuntimeDefault"},
    }
    sources = [{"configMap": {"name": m["metadata"]["name"]}} for m in maps]
    pod["volumes"] = [
        {"name": "bundle", "projected": {"sources": sources}},
        {"name": "work", "emptyDir": {}},
    ]
    app = pod["containers"][0]
    del app["envFrom"]
    app.update(
        image=IMAGE,
        imagePullPolicy="IfNotPresent",
        workingDir="/work",
        command=["python", "-c"],
        args=[BOOT],
        env=env,
        ports=[{"name": "http", "containerPort": 8888}],
        securityContext={
            "allowPrivilegeEscalation": False,
            "capabilities": {"drop": ["ALL"]},
        },
        volumeMounts=[
            {"name": "bundle", "mountPath": "/bundle", "readOnly": True},
            {"name": "work", "mountPath": "/work"},
        ],
    )
    # Keep diagnostics reachable even when the pilot is in the wrong namespace.
    app["readinessProbe"]["httpGet"]["path"] = "/healthz"
    service["metadata"] = {"name": NAME, "labels": labels.copy()}
    service["spec"] = {
        "type": "ClusterIP",
        "selector": labels,
        "ports": [
            {"name": "http", "port": 8888, "targetPort": "http", "appProtocol": "http"}
        ],
    }
    return [*maps, deployment, service]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    docs = manifest(payload())
    header = (
        "# POSCAR-JARVIS pilot. Deploy all documents in your existing private namespace.\n"
        "# Contains application source, no credentials. Leave the production Deployment intact.\n"
        "# Open poscar-jarvis-test on 8888 and choose Workflow > Connection checks.\n"
    )
    args.output.write_text(
        header + yaml.safe_dump_all(docs, sort_keys=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
