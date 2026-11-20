from verify_lib import *
from fastapi.testclient import TestClient
from app.main import app

r = TestClient(app).post("/api/generate", json={"text": "NaCl"})
need(r.status_code == 200, f"/api/generate NaCl returned {r.status_code}")
data = r.json()
need("checks" in data and isinstance(data["checks"], list), "the generate result must contain a checks list")
for c in data["checks"]:
    need("code" in c and "severity" in c and "message" in c, f"malformed check entry: {c}")
print("12c acceptance OK")
