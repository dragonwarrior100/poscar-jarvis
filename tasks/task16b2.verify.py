"""Acceptance check for task 16b2: find_match must search general integer supercell matrices,
not only n x n. Run from backend/:  DEV_MOCK=1 ../.venv/bin/python ../tasks/task16b2.verify.py
Same contract as task16b.verify.py. The old checks must still pass (run that script too)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_lib import need
from app.match import find_match

def hexL(a):
    return np.array([[a, -a / 2], [0.0, a * np.sqrt(3) / 2]])

a = 2.5
rect = np.array([[a, 0.0], [0.0, a * np.sqrt(3)]])   # 4-atom rectangular cell of the 2-atom hexagonal lattice a = 2.5
hexl = hexL(a)

# The rectangular cell equals the hexagonal lattice with M = [[1, 1], [0, 2]] (det 2): zero strain, 4 + 2*2 = 8 atoms.
res = find_match([rect, hexl], [4, 2], max_atoms=100)
need(res["found"], "a rectangular cell and a hexagonal lattice that is exactly commensurate must match (needs a non-diagonal matrix)")
worst = max(r["max_abs_pct"] for r in res["reports"])
need(worst < 0.01, f"exact match exists with zero strain, search returned {worst:.3f} percent")
need(res["n_atoms"] == 8, f"expected the 8-atom solution, got {res['n_atoms']}")
Ms = [np.asarray(M) for M in res["matrices"]]
need(any(abs(M[0, 1]) > 0 or abs(M[1, 0]) > 0 for M in Ms), "the solution must use an off-diagonal matrix entry")

# same pair with the rectangle's atoms swapped in order: result must not depend on component order
res2 = find_match([hexl, rect], [2, 4], max_atoms=100)
need(res2["found"] and res2["n_atoms"] == 8, "component order must not matter")

# a rectangular lattice against a mismatched hexagonal one still follows the limits
res3 = find_match([rect, hexL(3.18)], [4, 3], max_atoms=60, max_strain_pct=5.0)
need("found" in res3 and "candidate" in res3, "must return a verdict for rectangular vs hexagonal")
if res3["found"]:
    need(res3["n_atoms"] <= 60 and max(r["max_abs_pct"] for r in res3["reports"]) <= 5.0, "limits must hold")

print("16b2 acceptance OK (now also run task16b.verify.py and the full pytest)")
