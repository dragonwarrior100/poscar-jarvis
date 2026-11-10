import os
os.environ.setdefault("DEV_MOCK", "1")
import pytest
from fastapi.testclient import TestClient
from app import mp_client
from app.main import app
client = TestClient(app)
def test_healthz():
    r = client.get("/healthz"); assert r.status_code == 200; assert r.json()["status"] == "ok"
def test_readyz_mock():
    r = client.get("/readyz"); assert r.status_code == 200; assert r.json()["status"] == "ready"
def test_diagnostics_mock():
    r = client.get("/api/diagnostics"); assert r.status_code == 200
    data = r.json(); assert data["ok"] is True
    assert data["checks"]["materials_project"]["ok"] is True
    assert data["checks"]["voyager"]["ok"] is True
    assert data["checks"]["s3"]["ok"] is True
@pytest.mark.parametrize("mp_id", ["mp-test-1", "MP-TEST-1", "Mp-Test-1"])
def test_real_mode_rejects_mock_mp_id(mp_id, monkeypatch):
    """mp-test-* ids must never reach Materials Project outside DEV_MOCK."""
    monkeypatch.setattr(mp_client, "DEV_MOCK", False)
    with pytest.raises(ValueError, match="DEV_MOCK"):
        mp_client.fetch_material(mp_id)

def test_interpret_carbon_returns_clarifying_question():
    r = client.post("/api/interpret", json={"text": "carbon"})
    assert r.status_code == 200
    data = r.json()
    assert data["clarifying_question"] is not None
    assert data["intent"]["confidence"] < 0.6

def test_interpret_make_it_4x4_like_before_returns_clarifying_question():
    # Missing context ("like before"): there is no earlier structure to
    # refer to, so the interpreter must ask instead of guessing.
    r = client.post("/api/interpret", json={"text": "make it 4x4 like before"})
    assert r.status_code == 200
    data = r.json()
    assert data["clarifying_question"] is not None
    assert data["intent"]["confidence"] < 0.6
    assert data["intent"]["operations"] == []

def test_interpret_bare_make_it_bigger_returns_clarifying_question():
    r = client.post("/api/interpret", json={"text": "make it bigger"})
    assert r.status_code == 200
    data = r.json()
    assert data["clarifying_question"] is not None
    assert data["intent"]["confidence"] < 0.6

def test_generate_underspecified_returns_clarifying_not_build():
    r = client.post("/api/generate", json={"text": "same as before"})
    assert r.status_code == 422
    assert "clarifying_question" in r.json()["detail"]

def test_generate_nacl_builds():
    r = client.post("/api/generate", json={"text": "a rocksalt crystal"})
    assert r.status_code == 200
    data = r.json()
    assert data["formula"] == "NaCl"
    assert data["nsites"] == 8
    assert data["poscar"]
    assert "seed" in data

def test_generate_anatase_supercell_vacancy():
    r = client.post("/api/generate", json={"text": "3x3x1 supercell of anatase TiO2 with one oxygen vacancy"})
    assert r.status_code == 200
    data = r.json()
    assert data["formula"] == "Ti36O71"
    assert data["nsites"] == 107
    assert data["assumptions"]

def test_generate_anatase_assumptions_are_not_duplicated():
    r = client.post("/api/generate", json={"text": "3x3x1 supercell of anatase TiO2 with one oxygen vacancy"})
    assert r.status_code == 200
    data = r.json()
    assert data["assumptions"]
    assert len(data["assumptions"]) == len(set(data["assumptions"]))
    assert len(data["warnings"]) == len(set(data["warnings"]))

def test_generate_reports_measured_facts():
    # The response must carry MEASURED numbers (107 atoms after the vacancy),
    # computed from the final structure rather than the LLM intent.
    r = client.post("/api/generate", json={"text": "3x3x1 supercell of anatase TiO2 with one oxygen vacancy"})
    assert r.status_code == 200
    data = r.json()
    assert data["nsites"] == 107
    assert any(
        a.startswith("Measured final structure:") and "107 atoms" in a
        for a in data["assumptions"]
    )

def test_nonsense_fails_cleanly():
    r = client.post("/api/generate", json={"text": "asdfghjkl nonsense"})
    assert r.status_code != 200
    r2 = client.post("/api/interpret", json={"text": "asdfghjkl nonsense"})
    assert r2.status_code != 200

def test_candidates_tio2():
    r = client.get("/api/candidates", params={"formula": "TiO2"})
    assert r.status_code == 200
    data = r.json()
    assert isinstance(data, list) and data
    assert data[0]["mp_id"] == "mp-test-1"
    assert data[0]["spacegroup"] == "I4_1/amd"

def test_build_and_download_roundtrip():
    intent = {"source": {"kind": "formula", "value": "NaCl"}, "cell": "conventional", "confidence": 1.0}
    r = client.post("/api/build", json={"intent": intent})
    assert r.status_code == 200
    data = r.json()
    job_id = data["job_id"]
    poscar = data["poscar"]
    formula = data["formula"]
    dl = client.get(f"/api/download/{job_id}")
    assert dl.status_code == 200
    assert dl.text == poscar
    cd = dl.headers.get("content-disposition", "")
    assert job_id in cd
    assert formula in cd
