"""The Voyager web editor accepts one small manifest, with no app code or credentials."""

from pathlib import Path
from types import ModuleType

import pytest
import yaml


@pytest.fixture
def preview(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import voyager_preview

    return voyager_preview


def test_rolling_preview(preview: ModuleType) -> None:
    text = preview.render()
    assert len(text.encode("utf-8")) < 128_000
    deployment, service = yaml.safe_load_all(text)
    assert [deployment["kind"], service["kind"]] == ["Deployment", "Service"]
    template = deployment["spec"]["template"]
    assert (
        service["spec"]["selector"]
        == template["metadata"]["labels"]
        == {"app": "poscar-jarvis-test"}
    )
    assert service["spec"]["type"] == "ClusterIP"
    pod = template["spec"]
    assert not pod["automountServiceAccountToken"]
    assert not pod.get("initContainers")
    (app,) = pod["containers"]
    assert app["image"] == "ghcr.io/dragonwarrior100/poscar-jarvis-preview:workflow"
    assert app["imagePullPolicy"] == "Always"
    assert app["command"] == ["python", "-m", "uvicorn"]
    assert "8888" in app["args"]
    assert (
        service["spec"]["ports"][0]["port"] == app["ports"][0]["containerPort"] == 8888
    )
    assert service["spec"]["ports"][0]["targetPort"] == app["ports"][0]["name"]
    assert set(app["resources"]["requests"]) == {"cpu", "memory"}
    env = {e["name"]: e for e in app["env"]}
    assert env["WORKFLOW_DEFAULT_MODE"]["value"] == "off"
    for name, entry in env.items():
        if name.endswith("_KEY") or name.startswith("AWS_ACCESS"):
            assert "value" not in entry
            assert entry["valueFrom"]["secretKeyRef"]["key"] == name
    for name in ["ASU_API_KEY", "MP_API_KEY"]:
        assert (
            env[name]["valueFrom"]["secretKeyRef"]["name"] == "materials-project-keys"
        )


def test_pin_and_registry_override(preview: ModuleType) -> None:
    digest = "sha256:" + "c" * 64
    deployment, _ = yaml.safe_load_all(preview.render(digest, "my-registry"))
    pod = deployment["spec"]["template"]["spec"]
    assert pod["containers"][0]["image"] == f"{preview.PACKAGE}@{digest}"
    assert pod["imagePullSecrets"] == [{"name": "my-registry"}]
    with pytest.raises(ValueError):
        preview.render("latest")
    with pytest.raises(ValueError):
        preview.render(pull_secret="bad\nname")


def test_size_guard(
    preview: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    template = tmp_path / "oversize.yaml"
    template.write_text(preview.SOURCE.read_text() + "#" * 128_000)
    monkeypatch.setattr(preview, "SOURCE", template)
    with pytest.raises(ValueError, match="128 KB"):
        preview.render()
