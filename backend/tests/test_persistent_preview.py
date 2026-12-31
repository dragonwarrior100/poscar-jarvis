"""Offline checks for the optional, private Voyager storage manifest."""

from pathlib import Path

import yaml

PREVIEW = Path(__file__).resolve().parents[2] / "k8s" / "preview"
PERSISTENT = PREVIEW / "POSCAR-JARVIS-Persistent.yaml"
STANDARD = PREVIEW / "POSCAR-JARVIS-Voyager.yaml"


def test_persistent_preview_only_changes_storage() -> None:
    data = PERSISTENT.read_bytes()
    assert len(data) < 128_000
    claim, deployment, service = yaml.safe_load_all(data)
    standard, standard_service = yaml.safe_load_all(STANDARD.read_bytes())
    assert service == standard_service
    assert claim["apiVersion"] == "v1"
    assert claim["kind"] == "PersistentVolumeClaim"
    assert claim["metadata"] == {"name": "poscar-jarvis-test-data"}
    # Omit storageClassName to use the project's default provisioner.
    assert claim["spec"] == {
        "accessModes": ["ReadWriteOnce"],
        "volumeMode": "Filesystem",
        "resources": {"requests": {"storage": "2Gi"}},
    }

    spec = deployment["spec"]
    assert spec["replicas"] == 1 and spec["strategy"]["type"] == "Recreate"
    pod = spec["template"]["spec"]
    context = pod["securityContext"]
    assert context.pop("fsGroup") == context["runAsGroup"] == 1000
    assert context.pop("fsGroupChangePolicy") == "OnRootMismatch"
    assert pod.pop("volumes") == [
        {
            "name": "data",
            "persistentVolumeClaim": {"claimName": claim["metadata"]["name"]},
        }
    ]
    (app,) = pod["containers"]
    assert app.pop("volumeMounts") == [{"name": "data", "mountPath": "/data"}]
    for name, path in (
        ("POSCAR_DIR", "/data/poscars"),
        ("WORKFLOW_DIR", "/data/workflows"),
    ):
        app["env"].remove({"name": name, "value": path})
    assert deployment == standard


def test_persistent_preview_uses_existing_secret_references_only() -> None:
    _, deployment, _ = yaml.safe_load_all(PERSISTENT.read_bytes())
    (app,) = deployment["spec"]["template"]["spec"]["containers"]
    assert "envFrom" not in app
    env = {entry["name"]: entry for entry in app["env"]}
    assert len(env) == len(app["env"])
    expected = {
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
    for secret, keys in expected.items():
        for key in keys:
            ref = {"name": secret, "key": key, "optional": True}
            assert env[key] == {"name": key, "valueFrom": {"secretKeyRef": ref}}
