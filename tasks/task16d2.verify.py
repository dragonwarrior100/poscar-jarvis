"""Acceptance check for task 16d2 (builder pipeline for v2 stacks, tested at build() level). Run from backend/:
   DEV_MOCK=1 ../.venv/bin/python ../tasks/task16d2.verify.py
Contract (backend/app/builder/build.py):
  build(intent_v2, seed=None) -> BuildOutput for an IntentV2 whose components are registry 2D layers
    (source kind "registry"). Pipeline: resolve each component (app.registry.build_monolayer), find_match
    (app.match) using stiffness weights (app.strain.stiffness_for) with components NOT listed in
    stack.match.strain_on treated as rigid when strain_on is non-empty, supercell_inplane + strain_to_target,
    assemble_stack with the intent's interfaces and vacuum, checker with periodic=(True,True,False) and
    intended_layers = number of 2D components.
  BuildOutput gains  strain: list of dict(component, reference_source, principal_pct [e1, e2], area_pct, max_abs_pct,
    rotation_deg, applied_by)  one per component in stack order; reference_source is "mp", "registry-typical" or "estimated";
    applied_by is "mismatch" here. The reported numbers are recomputed from the FINAL structure.
  No match under stack.match limits: build raises StackMatchError (class in app/builder/build.py, subclass of ValueError)
    with .question (non-empty str), .candidate (dict with n_atoms and strain per component) and .options (list of str
    naming strain, atoms, rotation, materials). Nothing is built.
  stack.match.max_atoms defaults to 400 in the schema (was 200).
  Components of other kinds (slab, molecule, ...) still raise an error whose message contains "not implemented yet"."""
import copy, glob, os, pathlib, re, sys
import numpy as np
from pymatgen.core import Structure, Lattice
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_lib import need

try:
    from app.builder.build import build, StackMatchError
    from app.intent import IntentV2
    from app.registry import build_monolayer
except Exception as e:
    need(False, f"import failed: {e!r}")

def stack_intent(**match):
    m = {"max_strain_pct": 5.0, "max_atoms": 400, "strain_on": []}
    m.update(match)
    return {
        "schema_version": 2,
        "components": [
            {"id": "g", "kind": "layer", "source": {"kind": "registry", "value": "graphene"}, "n_layers": 1},
            {"id": "m", "kind": "layer", "source": {"kind": "registry", "value": "MoS2", "phase": "1H"}, "n_layers": 1},
        ],
        "stack": {"order": ["g", "m"],
                  "interfaces": [{"between": ["g", "m"], "gap_A": 3.3, "shift_frac": [0, 0], "twist_deg": 0}],
                  "match": m, "vacuum_A": 20},
        "placements": [], "alloys": [], "operations": [], "checks": {}, "output": {},
        "assumptions": [], "clarifying_question": None, "confidence": 0.9,
    }

def structure_of(out):
    for name in ("structure", "final_structure", "struct"):
        if hasattr(out, name):
            return getattr(out, name)
    if hasattr(out, "poscar"):
        return Structure.from_str(out.poscar, fmt="poscar")
    need(False, f"cannot find the structure on BuildOutput; attributes: {[a for a in dir(out) if not a.startswith('_')]}")

def check_codes(out):
    cs = getattr(out, "checks", None) or []
    return [(c["code"], c.get("severity")) if isinstance(c, dict) else (c.code, c.severity) for c in cs]

def inplane_area(s):
    return float(np.linalg.norm(np.cross(s.lattice.matrix[0], s.lattice.matrix[1])))

def verify_report(out, s):
    rep = {r["component"]: r for r in out.strain}
    need(list(rep) == ["g", "m"], f"strain must list components in stack order, got {list(rep)}")
    nC = sum(1 for x in s if x.specie.symbol == "C"); nMo = sum(1 for x in s if x.specie.symbol == "Mo")
    for cid, n, prim in (("g", nC // 2, build_monolayer("graphene")), ("m", nMo, build_monolayer("MoS2"))):
        r = rep[cid]
        for k in ("component", "reference_source", "principal_pct", "area_pct", "max_abs_pct", "rotation_deg", "applied_by"):
            need(k in r, f"strain entry for {cid} lacks {k!r}")
        need(r["reference_source"] in ("mp", "registry-typical", "estimated"), f"reference_source {r['reference_source']!r}")
        need(r["applied_by"] == "mismatch", f"applied_by {r['applied_by']!r}")
        need(r["rotation_deg"] < 1e-4, f"rotation_deg {r['rotation_deg']}")
        a_prim = float(np.linalg.norm(np.cross(prim.lattice.matrix[0], prim.lattice.matrix[1])))
        area = (inplane_area(s) / (n * a_prim) - 1) * 100
        need(abs(r["area_pct"] - area) < 0.02, f"{cid}: reported area strain {r['area_pct']:.4f} but the final structure gives {area:.4f}")
        need(abs(max(abs(x) for x in r["principal_pct"]) - r["max_abs_pct"]) < 1e-6, f"{cid}: max_abs_pct inconsistent with principal_pct")
    return rep

# 1. graphene on MoS2, defaults
out = build(stack_intent(), seed=7)
s = structure_of(out)
rep = verify_report(out, s)
nC = sum(1 for x in s if x.specie.symbol == "C"); nMo = sum(1 for x in s if x.specie.symbol == "Mo")
nS = sum(1 for x in s if x.specie.symbol == "S")
need(len(s) <= 400 and nS == 2 * nMo and nC % 2 == 0 and nC > 0 and nMo > 0, f"composition C{nC} Mo{nMo} S{nS}, {len(s)} atoms")
need(rep["g"]["max_abs_pct"] < 0.5 and rep["m"]["max_abs_pct"] < 0.5, f"strain {rep['g']['max_abs_pct']:.3f} / {rep['m']['max_abs_pct']:.3f}; a 9x9 / 7x7 match gives about 0.4")
need(rep["g"]["max_abs_pct"] <= rep["m"]["max_abs_pct"] + 1e-9, "stiffer graphene must be strained no more than MoS2")
zC = [x.coords[2] for x in s if x.specie.symbol == "C"]
zM = [x.coords[2] for x in s if x.specie.symbol in ("Mo", "S")]
need(abs((min(zM) - max(zC)) - 3.3) < 1e-6, f"plane-to-plane gap {min(zM) - max(zC):.6f}, expected 3.3")
need(abs(s.lattice.c - ((max(c[2] for c in s.cart_coords) - min(c[2] for c in s.cart_coords)) + 20.0)) < 1e-6, "vacuum 20 A")
errs = [c for c, sev in check_codes(out) if sev == "error"]
need(not errs, f"checker errors on a clean stack: {errs}")
need(not any(c == "E006" for c, _ in check_codes(out)), "E006 must not fire within the limit")

# 2. same seed, same structure
out2 = build(stack_intent(), seed=7)
need(np.allclose(structure_of(out2).frac_coords, s.frac_coords) and len(structure_of(out2)) == len(s), "same seed must give the same structure")

# 3. nothing fits: do not build, ask
try:
    build(stack_intent(max_atoms=8))
except StackMatchError as e:
    need(isinstance(e, ValueError), "StackMatchError must subclass ValueError")
    need(isinstance(e.question, str) and len(e.question) > 20, "question must be a real sentence")
    need(e.candidate and e.candidate.get("n_atoms") and e.candidate.get("strain"), "candidate needs n_atoms and strain")
    txt = " ".join(e.options).lower()
    for w in ("strain", "atom", "rotat", "material"):
        need(w in txt, f"options should mention {w!r}: {e.options}")
else:
    need(False, "max_atoms=8 cannot match graphene to MoS2 under 5 percent; build must raise StackMatchError")

# 4. raised limits build, with W101 (above 2 percent) and no E006
out4 = build(stack_intent(max_atoms=30, max_strain_pct=12.0), seed=1)
s4 = structure_of(out4)
need(len(s4) <= 30, f"atom cap 30 exceeded: {len(s4)}")
codes4 = [c for c, _ in check_codes(out4)]
need("W101" in codes4, f"strain above 2 percent must raise W101, got {codes4}")
need("E006" not in codes4, "E006 must not fire when the user raised the limit")
need(max(r["max_abs_pct"] for r in out4.strain) <= 12.0, "must respect the raised limit")

# 5. strain_on: only the listed layer is strained, the other is rigid
out5 = build(stack_intent(strain_on=["g"]), seed=1)
s5 = structure_of(out5)
r5 = {r["component"]: r for r in out5.strain}
need(r5["m"]["max_abs_pct"] < 1e-6, f"MoS2 is not in strain_on and must stay unstrained, got {r5['m']['max_abs_pct']}")
need(r5["g"]["max_abs_pct"] < 0.6, f"graphene takes all the mismatch, got {r5['g']['max_abs_pct']}")

# 6. schema default is 400 atoms
d = stack_intent(); del d["stack"]["match"]
need(IntentV2.model_validate(d).stack.match.max_atoms == 400, "MatchSpec default max_atoms must be 400")

# 7. unfinished constructors still say so
d = stack_intent()
d["components"].insert(0, {"id": "sub", "kind": "slab", "source": {"kind": "formula", "value": "Au"}, "miller": [1, 1, 1], "n_layers": 4})
d["stack"]["order"] = ["sub", "g", "m"]
d["stack"]["interfaces"] = [{"between": ["sub", "g"], "gap_A": 3.3, "shift_frac": [0, 0], "twist_deg": 0}] + d["stack"]["interfaces"]
try:
    build(d)
except (NotImplementedError, ValueError) as e:
    need("not implemented yet" in str(e).lower(), f"message should say 'not implemented yet': {e}")
else:
    need(False, "a slab component is task 17 and must still say not implemented yet")

nt = sum(len(re.findall(r"^def test_", pathlib.Path(f).read_text(), re.M)) for f in glob.glob("tests/test_stack_build*.py"))
need(nt >= 6, f"found {nt} tests in tests/test_stack_build*.py, need at least 6")
print("16d2 acceptance OK")
