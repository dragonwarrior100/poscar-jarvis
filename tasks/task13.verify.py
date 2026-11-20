"""Acceptance check for task 13 (intent schema v2). Run from backend/:
   DEV_MOCK=1 ../.venv/bin/python ../tasks/task13.verify.py
Contract: root model is IntentV2 in backend/app/intent.py."""
import copy, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_lib import need

try:
    from pydantic import ValidationError
    from app.intent import IntentV2
except Exception as e:
    need(False, f"cannot import IntentV2 from app.intent: {e!r}")

GOOD = {
  "schema_version": 2,
  "components": [
    {"id": "sub", "kind": "slab", "source": {"kind": "formula", "value": "Au"},
     "miller": [1,1,1], "n_layers": 4, "termination": "auto", "passivation": None,
     "fixed_bottom_layers": 2, "periodic": [True, True, False]},
    {"id": "g", "kind": "layer", "source": {"kind": "registry", "value": "graphene"}, "n_layers": 1},
    {"id": "m", "kind": "layer", "source": {"kind": "registry", "value": "MoS2", "phase": "1H"}, "n_layers": 1},
    {"id": "o2", "kind": "molecule", "source": {"kind": "molecule", "value": "O2"},
     "orientation": "search", "site": "search"},
  ],
  "stack": {
    "order": ["sub", "g", "m"],
    "interfaces": [
      {"between": ["sub", "g"], "gap_A": 3.3, "shift_frac": [0, 0], "twist_deg": 0},
      {"between": ["g", "m"], "gap_A": "auto", "shift_frac": "search", "twist_deg": 0},
    ],
    "match": {"max_strain_pct": 3, "max_atoms": 400, "strain_on": ["g"]},
    "vacuum_A": 20,
  },
  "placements": [{"component": "o2", "into": {"interface": ["g", "m"]},
                  "coverage": {"per_cell": 1}, "candidates": 5}],
  "alloys": [{"component": "m", "sublattice": {"element": "Mo"},
              "species": {"Mo": 0.5, "W": 0.5}, "mode": "sqs",
              "n_structures": 10, "seed_base": 100, "shells": 3}],
  "operations": [], "checks": {"min_image_distance_A": 10}, "output": {},
  "assumptions": [], "clarifying_question": None, "confidence": 0.0,
}

def rejects(mut, needle, why):
    d = copy.deepcopy(GOOD); mut(d)
    try:
        IntentV2.model_validate(d)
    except ValidationError as e:
        need(needle in str(e), f"{why}: error should mention {needle!r}, got: {str(e)[:200]}")
        return
    need(False, f"{why}: invalid intent was accepted")

# 1. round trip
a = IntentV2.model_validate(GOOD)
need(a.schema_version == 2, "schema_version should be 2")
b = IntentV2.model_validate(json.loads(a.model_dump_json()))
need(a.model_dump(mode="json") == b.model_dump(mode="json"), "round trip changed the intent")

# 2. bad references are rejected with the offending id in the message
rejects(lambda d: d["stack"]["order"].append("zzz"), "zzz", "unknown id in stack.order")
rejects(lambda d: d["stack"]["interfaces"][0].update(between=["sub", "nope"]), "nope", "unknown id in interface")
rejects(lambda d: d["placements"][0].update(component="ghost"), "ghost", "unknown placement component")
rejects(lambda d: d["alloys"][0].update(component="phantom"), "phantom", "unknown alloy component")
rejects(lambda d: d["components"].append(copy.deepcopy(d["components"][1])), "g", "duplicate component id")

# 3. prompt: at least 12 worked v2 examples, and no coordinates
paths = glob.glob("**/prompts/interpret.md", recursive=True) + glob.glob("../**/prompts/interpret.md", recursive=True)
need(paths, "prompts/interpret.md not found")
txt = open(paths[0], encoding="utf-8").read()
n = txt.count('"schema_version": 2') + txt.count('"schema_version":2')
need(n >= 12, f"interpret.md has {n} worked v2 examples, need at least 12")
for bad in ('"coords"', '"positions"', '"frac_coords"'):
    need(bad not in txt, f"interpret.md must not ask the LLM for coordinates ({bad} found)")
need("clarifying_question" in txt, "prompt should include a clarifying-question example")

print("13 acceptance OK (also run the full pytest: v1 tests must pass unchanged)")
