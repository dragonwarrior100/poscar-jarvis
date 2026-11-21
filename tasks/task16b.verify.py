"""Acceptance check for task 16b (2D supercell matching). Run from backend/:
   DEV_MOCK=1 ../.venv/bin/python ../tasks/task16b.verify.py
Contract: backend/app/match.py exposes
    find_match(lattices, atoms_per_cell, *, stiffness=None, rigid=None, max_strain_pct=5.0,
               max_atoms=400, time_budget_s=20.0) -> dict
  lattices: list of 2x2 numpy arrays (COLUMNS are the primitive in-plane vectors), atoms_per_cell: list of int.
  No rotation is searched (rotation 0). Ranking: smallest max_abs strain, then fewest atoms.
  Returned dict keys:
    found (bool); matrices (list of 2x2 int arrays, supercell matrix per component, det > 0) or None;
    target (2x2) or None; reports (list of strain_report dicts, one per component) or None; n_atoms (int) or None;
    candidate: the best candidate overall, dict(matrices, target, reports, n_atoms), present whether or not found;
    options: list of str, empty when found; when not found it names the ways out (strain, atoms, rotation, materials)."""
import glob, os, pathlib, re, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_lib import need

try:
    from app.match import find_match
    from app.strain import strain_report
except Exception as e:
    need(False, f"import failed: {e!r}")

def hexL(a):
    return np.array([[a, -a / 2], [0.0, a * np.sqrt(3) / 2]])

def brute(a1, a2, at1, at2, k1, k2, max_atoms, rigid1=False):
    best = None
    for n1 in range(1, 40):
        for n2 in range(1, 40):
            at = n1 * n1 * at1 + n2 * n2 * at2
            if at > max_atoms:
                continue
            L1, L2 = n1 * a1, n2 * a2
            t = L1 if rigid1 else (k1 * L1 + k2 * L2) / (k1 + k2)
            e = max(abs(t / L1 - 1), abs(t / L2 - 1)) * 100
            if best is None or (round(e, 6), at) < (round(best[0], 6), best[1]):
                best = (e, at, n1, n2)
    return best

def consistent(res, Ls, ats):
    Ms = res["matrices"]
    need(len(Ms) == len(Ls), "one supercell matrix per component")
    n = 0
    for M, L, at, rep in zip(Ms, Ls, ats, res["reports"]):
        M = np.asarray(M)
        need(np.allclose(M, np.round(M)), "supercell matrices must be integers")
        d = int(round(np.linalg.det(M)))
        need(d > 0, f"supercell matrix determinant must be positive, got {d}")
        n += d * at
        again = strain_report(L @ M, res["target"])
        need(np.allclose(again["principal_pct"], rep["principal_pct"], atol=1e-6),
             "reported strain must equal strain recomputed from L @ M and the target")
        need(rep["rotation_deg"] < 1e-6, f"no rotation was requested, got {rep['rotation_deg']} deg")
    need(res["n_atoms"] == n, f"n_atoms {res['n_atoms']} != sum(det * atoms) = {n}")

# 1. identical lattices: trivial match, zero strain
res = find_match([hexL(2.46), hexL(2.46)], [2, 2])
need(res["found"], "graphene on graphene must match")
need(res["n_atoms"] == 4 and max(r["max_abs_pct"] for r in res["reports"]) < 1e-6, "graphene on graphene: 1x1 each, zero strain, 4 atoms")
consistent(res, [hexL(2.46)] * 2, [2, 2])

# 2. graphene on MoS2: must meet or beat the brute-force best under the atom limit
Ls, ats, ks = [hexL(2.46), hexL(3.18)], [2, 3], [340, 130]
res = find_match(Ls, ats, stiffness=ks, max_atoms=400)
need(res["found"], "graphene on MoS2 must be found with 400 atoms and 5 percent")
consistent(res, Ls, ats)
need(res["n_atoms"] <= 400, f"atom limit exceeded: {res['n_atoms']}")
worst = max(r["max_abs_pct"] for r in res["reports"])
bf = brute(2.46, 3.18, 2, 3, 340, 130, 400)
need(worst <= bf[0] + 1e-6, f"search found max strain {worst:.3f} but a 9x9 / 7x7 style match gives {bf[0]:.3f}; ranking is wrong")
need(worst <= 5.0, "result must respect the 5 percent limit")
need(res["options"] == [], "options must be empty when found")

# 3. stiffer layer strains less
rg, rm = res["reports"]
need(rg["max_abs_pct"] <= rm["max_abs_pct"] + 1e-9, "graphene (k=340) must not be strained more than MoS2 (k=130)")

# 4. nothing fits: do not build, return the best candidate and the ways out
res = find_match(Ls, ats, stiffness=ks, max_atoms=10)
need(not res["found"], "10 atoms cannot match graphene to MoS2 under 5 percent; found must be False")
need(res["matrices"] is None and res["n_atoms"] is None, "when not found, matrices and n_atoms must be None")
cand = res["candidate"]
need(cand and cand["n_atoms"] <= 10 and cand["reports"], "a best candidate with its strain must still be returned")
need(max(r["max_abs_pct"] for r in cand["reports"]) > 5.0, "the returned candidate should exceed the limit")
txt = " ".join(res["options"]).lower()
for w in ("strain", "atom", "rotat", "material"):
    need(w in txt, f"options should mention {w!r}; got {res['options']}")

# 5. the strain limit is a parameter
res = find_match(Ls, ats, stiffness=ks, max_atoms=30, max_strain_pct=12)
need(res["found"], "with 12 percent allowed and 30 atoms a 3x3 / 2x2 match (11.6 percent) exists")
need(max(r["max_abs_pct"] for r in res["reports"]) <= 12.0 and res["n_atoms"] <= 30, "must respect both raised limit and atom cap")

# 6. rigid substrate (Au(111) 1x1, 4 atoms) keeps its lattice exactly
Ls, ats = [hexL(2.885), hexL(2.46)], [4, 2]
res = find_match(Ls, ats, rigid=[True, False], max_atoms=400)
need(res["found"], "graphene on rigid Au(111) must match")
consistent(res, Ls, ats)
need(res["reports"][0]["max_abs_pct"] < 1e-6, "rigid component must have zero strain")
bf = brute(2.885, 2.46, 4, 2, 1, 1, 400, rigid1=True)
need(res["reports"][1]["max_abs_pct"] <= bf[0] + 1e-6, f"graphene strain {res['reports'][1]['max_abs_pct']:.3f} worse than the {bf[0]:.3f} that exists")

# 7. deterministic
a = find_match([hexL(2.46), hexL(3.18)], [2, 3], stiffness=[340, 130])
b = find_match([hexL(2.46), hexL(3.18)], [2, 3], stiffness=[340, 130])
need(all(np.array_equal(x, y) for x, y in zip(a["matrices"], b["matrices"])) and np.allclose(a["target"], b["target"]),
     "same inputs must give the same result")

# 8. time budget is respected
t0 = time.time()
r = find_match([hexL(2.46), hexL(3.18)], [2, 3], stiffness=[340, 130], max_atoms=3000, time_budget_s=1.0)
dt = time.time() - t0
need(dt < 6.0, f"time_budget_s=1.0 but the search took {dt:.1f} s")
need("found" in r and "candidate" in r, "a result must still be returned when the budget runs out")

# tests exist
nt = sum(len(re.findall(r"^def test_", pathlib.Path(f).read_text(), re.M)) for f in glob.glob("tests/test_match*.py"))
need(nt >= 8, f"found {nt} tests in tests/test_match*.py, need at least 8")

print("16b acceptance OK")
