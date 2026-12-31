"""Exercise the live Workflow planner with only Voyager's network call stubbed."""

import json
import zipfile
from pathlib import Path
from unittest.mock import Mock

import pytest
from pymatgen.io.vasp import Poscar

from app import alloy_sweep, interface_requests, llm, workflow_ai, workflows

SCREENSHOT = (
    "make a 2x2x2 Ni FCC base that then is substituted with FeNiZnCrCo "
    "to every possible compositions and 2 arrangements per compositions"
)


@pytest.fixture
def voyager(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Mock:
    """Keep real planning, tool validation, geometry and request serialization."""
    chat = Mock()
    monkeypatch.setattr(llm, "_chat_completion", chat)
    monkeypatch.setattr(workflows, "ROOT", tmp_path)
    monkeypatch.setenv("DEV_MOCK", "0")

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("A live natural-language request entered an offline shortcut")

    monkeypatch.setattr(alloy_sweep, "resolve", forbidden)
    monkeypatch.setattr(interface_requests, "local_intent", forbidden)
    monkeypatch.setattr(workflow_ai, "_demo", forbidden)
    return chat


def _payload(chat: Mock, index: int) -> dict:
    call = chat.call_args_list[index]
    assert call.kwargs["model"] == workflow_ai.PLANNER
    assert call.kwargs["want_json"] is True
    messages = call.args[0]
    assert "enumerate_compositions" in messages[0]["content"]
    return json.loads(messages[-1]["content"])


def test_five_element_grid_uses_one_model_turn_and_measures_the_parent(
    voyager: Mock, tmp_path: Path
) -> None:
    note = (
        "I included all pure endpoints along with the mixed compositions. "
        "There is only one possible arrangement when all sites have the same species."
    )
    # Both schema mismatches in the reported failure occur in the same reply.
    voyager.return_value = json.dumps(
        {
            "calls": [
                {
                    "tool": "build_crystal",
                    "intent": {
                        "source": {
                            "kind": "prototype",
                            "value": "fcc",
                            "elements_for_prototype": {"A": "Ni"},
                        },
                        "cell": "conventional",
                    },
                    "output": {"coords": "direct"},
                },
                {
                    "tool": "apply_operation",
                    "operation": {"op": "supercell", "scaling": [2, 2, 2]},
                },
                {
                    "tool": "enumerate_compositions",
                    "host": "Ni",
                    "elements": ["Fe", "Ni", "Zn", "Cr", "Co"],
                    "replicas": 2,
                },
            ],
            "assumptions": ["Conventional FCC cell", note],
        }
    )
    request = workflows.Request(
        text=SCREENSHOT, seed=3793362799, research=False, mode="off"
    )
    campaign = workflows.Campaign(
        tmp_path, request, {"mock": workflows._mock(), "seed": request.seed}
    )
    plan = campaign.make_plan({}, None, None)
    voyager.assert_called_once()
    assert _payload(voyager, 0)["request"] == SCREENSHOT
    assert plan.assumptions[1] == note
    (series,) = plan.series
    assert series.grid.elements == ("Fe", "Ni", "Zn", "Cr", "Co")
    assert series.grid.sites == 32
    assert series.grid.count() == 58905
    assert not series.compositions and series.count() == 117810
    assert len(plan.model_dump_json()) < 3000
    assert len(next(iter(campaign.source_cache.values())).structure) == 32
    assert any(
        row["tool"] == "Planner" and row["status"] == "ok"
        for row in campaign.state["tool_activity"]
    )
    assert not any(row["status"] == "retry" for row in campaign.state["tool_activity"])


def test_crystal_and_natural_language_revision_both_use_the_model(
    voyager: Mock, tmp_path: Path
) -> None:
    prompt = "Build bulk alpha-quartz silica"
    revision = "Double that cell along the first lattice vector only"
    voyager.side_effect = [
        json.dumps(
            {
                "calls": [
                    {
                        "tool": "build_crystal",
                        "intent": {
                            "source": {"kind": "registry", "value": "alpha-quartz"}
                        },
                    }
                ]
            }
        ),
        json.dumps(
            {
                "calls": [
                    {"tool": "reuse_series", "number": 1},
                    {
                        "tool": "apply_operation",
                        "operation": {"op": "supercell", "scaling": [2, 1, 1]},
                    },
                ]
            }
        ),
    ]

    def run(text: str, parent_id: str | None = None) -> tuple[str, Poscar]:
        req = workflows.Request(
            text=text, parent_id=parent_id, research=False, mode="off"
        )
        uid = workflows.start(req)["id"]
        workflows.RUNS.submit(lambda: None).result(timeout=30)
        state = workflows.status(uid)
        assert state["mock"] is False and state["status"] == "complete", state["notes"]
        assert state["staged"] == 1
        with zipfile.ZipFile(tmp_path / uid / "bundle.zip") as z:
            return uid, Poscar.from_str(z.read("VASP/c0001/POSCAR").decode())

    uid, original = run(prompt)
    _, revised = run(revision, uid)
    assert voyager.call_count == 2
    assert _payload(voyager, 0)["request"] == prompt
    second = _payload(voyager, 1)
    assert second["request"] == revision and second["prior_request"] == prompt
    assert second["previous"][0]["intent"]["source"]["value"] == "alpha-quartz"
    assert original.structure.composition.as_dict() == {"Si": 3, "O": 6}
    assert revised.structure.composition.as_dict() == {"Si": 6, "O": 12}
    a, b, c = original.structure.lattice.abc
    assert revised.structure.lattice.abc == pytest.approx((2 * a, b, c))
    assert workflows.status(uid)["cases"][0]["nsites"] == 9


def test_browser_delta_only_serves_appended_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient
    from filelock import FileLock

    from app.main import app

    monkeypatch.setattr(workflows, "ROOT", tmp_path)
    uid = "c" * 32
    folder = tmp_path / uid
    folder.mkdir()
    cases = [{"id": f"c{i:04}", "status": "built"} for i in range(1, 5)]
    state = {"id": uid, "status": "running", "cases": cases, "append_only": True}
    client = TestClient(app)
    api = f"/api/workflows/status?uid={uid}"
    with FileLock(folder / "worker.lock"):
        workflows._save(folder / "status.json", state)
        assert client.get(api).json() == state
        delta = client.get(api + "&append_after=2").json()
        assert delta["cases"] == cases[2:] and delta["case_offset"] == 2
        assert client.get(api + "&append_after=4").json()["cases"] == []
        assert client.get(api + "&append_after=9").json() == state
        state.pop("append_only")
        cases[0]["status"] = "ready"
        workflows._save(folder / "status.json", state)
        assert client.get(api + "&append_after=4").json() == state
