"""Acceptance check for task 16d1 (applying strain to structures). Run from backend/:
   DEV_MOCK=1 ../.venv/bin/python ../tasks/task16d1.verify.py
Contract: ADD these functions to backend/app/strain.py (keep every existing function and test unchanged).
Lattices are 2x2 arrays whose COLUMNS are the in-plane vectors, as in 16a. Structures have c along z.
  supercell_inplane(structure, M) -> Structure     M: 2x2 integer matrix, new in-plane lattice L_new = L @ M (columns);
                                                  atoms are replicated with no duplicates; z unchanged; |det M| times the atoms
  strain_to_target(structure, T, expected_report=None) -> (Structure, report)
        deform the in-plane lattice to T (F = T @ inv(L)); fractional coordinates unchanged; every atom keeps its
        Cartesian z; the c vector is unchanged. If the rotation of F exceeds 1e-6 degrees raise ValueError mentioning
        "rotation". The report is RECOMPUTED from the final structure's in-plane lattice against the input structure's
        lattice (strain_report of the two). If expected_report is given and any principal strain differs from the
        recomputed one by more than 0.01 percent, raise RuntimeError mentioning "mismatch". The input is never modified.
  user_strain_matrix(kind, pct, direction=None) -> 2x2 F
        "biaxial" and "hydrostatic": (1 + pct/100) * I. "uniaxial": I + (pct/100) * n n^T for the unit vector n
        given by direction (a Cartesian 2-vector); unknown kind raises ValueError naming it.
  applied_by(mismatch_pct, user_pct) -> "mismatch" | "user" | "both"   (zero means not applied; both zero -> "mismatch")"""
import glob, os, pathlib, re, sys
import numpy as np
from pymatgen.core import Structure, Lattice
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_lib import need

try:
    from app.strain import (supercell_inplane, strain_to_target, user_strain_matrix, applied_by,
                            strain_report, choose_target)
except Exception as e:
    need(False, f"import failed: {e!r}")

close = lambda a, b, tol=1e-6: abs(a - b) <= tol
def inplane(s):
    return s.lattice.matrix[:2, :2].T
def graphene(a=2.46):
    return Structure(Lattice.hexagonal(a, 10.0), ["C", "C"], [[0, 0, .5], [1 / 3, 2 / 3, .5]])
def mos2(a=3.18, h=1.59, c=15.0):
    return Structure(Lattice.hexagonal(a, c), ["Mo", "S", "S"],
                     [[1 / 3, 2 / 3, .5], [2 / 3, 1 / 3, .5 + h / c], [2 / 3, 1 / 3, .5 - h / c]])
def rot(deg):
    r = np.radians(deg); return np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
def min_dist(s):
    d = s.distance_matrix + np.eye(len(s)) * 99
    return float(d.min())

# ---- supercell_inplane
g = graphene()
L = inplane(g)
s2 = supercell_inplane(g, np.array([[2, 0], [0, 2]]))
need(len(s2) == 8 and np.allclose(inplane(s2), L @ np.array([[2, 0], [0, 2]]), atol=1e-8), "2x2 supercell: 8 atoms, lattice L @ M")
need(min_dist(s2) > 1.3, "supercell atoms must be distinct (no duplicates)")
M = np.array([[1, 1], [0, 2]])
sr = supercell_inplane(g, M)
need(len(sr) == 4 and np.allclose(inplane(sr), L @ M, atol=1e-8), "off-diagonal M: 4 atoms, lattice L @ M")
need(abs(sr.lattice.a - 2.46) < 1e-8 and abs(sr.lattice.b - 2.46 * np.sqrt(3)) < 1e-8 and abs(sr.lattice.gamma - 90) < 1e-6,
     "[[1,1],[0,2]] on hexagonal 2.46 gives the 2.46 x 4.26 rectangle")
need(min_dist(sr) > 1.3, "off-diagonal supercell atoms must be distinct")
zs0 = sorted(round(x.coords[2], 6) for x in g)
need(sorted(round(x.coords[2], 6) for x in s2) == sorted(zs0 * 4), "supercell must keep z")
need(abs(s2.lattice.c - g.lattice.c) < 1e-9, "c must be unchanged")
mz = mos2(); smz = supercell_inplane(mz, np.array([[3, 0], [0, 3]]))
need(len(smz) == 27 and smz.composition.reduced_formula == "MoS2", "3x3 MoS2: 27 atoms, MoS2")

# ---- strain_to_target
m = mos2(); before = m.cart_coords.copy(); Lm = inplane(m)
T = 1.02 * Lm
out, rep = strain_to_target(m, T)
need(np.allclose(inplane(out), T, atol=1e-8), "final in-plane lattice must equal the target")
need(np.allclose(out.frac_coords, m.frac_coords, atol=1e-10), "fractional coordinates must be unchanged")
need(np.allclose([x.coords[2] for x in out], [x.coords[2] for x in m], atol=1e-9), "z must not be scaled (no Poisson effect)")
need(abs(out.lattice.c - m.lattice.c) < 1e-9, "c vector unchanged")
need(np.allclose(m.cart_coords, before), "input must not be modified")
need(close(rep["principal_pct"][0], 2.0, 1e-6) and close(rep["principal_pct"][1], 2.0, 1e-6), f"report {rep['principal_pct']}, expected 2.0, 2.0")
# the report is computed from the FINAL structure, not copied from the request
need(np.allclose(rep["principal_pct"], strain_report(Lm, inplane(out))["principal_pct"], atol=1e-9), "report must be recomputed from the final lattice")
# anisotropic
T2 = Lm @ np.diag([1.0, 1.0]); T2 = np.array([[1.03, 0], [0, 0.99]]) @ Lm
out2, rep2 = strain_to_target(m, T2)
need(close(rep2["principal_pct"][0], 3.0, 1e-6) and close(rep2["principal_pct"][1], -1.0, 1e-6), f"anisotropic strain {rep2['principal_pct']}")
# rotation is refused, not silently removed
try:
    strain_to_target(m, rot(5.0) @ Lm)
except ValueError as e:
    need("rotation" in str(e).lower(), f"error should mention rotation: {e}")
else:
    need(False, "a target that needs a rotation must raise ValueError")
# internal consistency check
good = strain_report(Lm, T)
strain_to_target(m, T, expected_report=good)
bad = dict(good); bad["principal_pct"] = [good["principal_pct"][0] + 0.5, good["principal_pct"][1]]
try:
    strain_to_target(m, T, expected_report=bad)
except RuntimeError as e:
    need("mismatch" in str(e).lower(), f"error should mention mismatch: {e}")
else:
    need(False, "expected_report differing by 0.5 percent must raise RuntimeError")

# ---- user strain and composition with mismatch strain
need(np.allclose(user_strain_matrix("biaxial", 2.0), 1.02 * np.eye(2)), "biaxial 2 percent")
need(np.allclose(user_strain_matrix("hydrostatic", -1.0), 0.99 * np.eye(2)), "hydrostatic -1 percent")
need(np.allclose(user_strain_matrix("uniaxial", 3.0, [0, 1]), np.diag([1.0, 1.03])), "uniaxial along y")
need(np.allclose(user_strain_matrix("uniaxial", 3.0, [2, 0]), np.diag([1.03, 1.0])), "direction is normalized")
try:
    user_strain_matrix("shear", 1.0)
except ValueError as e:
    need("shear" in str(e), "error should name the unknown kind")
else:
    need(False, "unknown strain kind must raise ValueError")
Lref = 3.0 * np.eye(2)
T_mis = 1.01 * Lref
total = strain_report(Lref, user_strain_matrix("biaxial", 2.0) @ T_mis)
need(close(total["max_abs_pct"], (1.01 * 1.02 - 1) * 100, 1e-6), f"total strain composes multiplicatively: {total['max_abs_pct']}")
need(applied_by(1.0, 0.0) == "mismatch" and applied_by(0.0, 2.0) == "user" and applied_by(1.0, 2.0) == "both" and applied_by(0.0, 0.0) == "mismatch",
     "applied_by labels")

# ---- end to end with the real pieces: graphene 9x9 on MoS2 7x7 using choose_target
Lg, Lmo = inplane(graphene()), inplane(mos2())
Mg, Mm = 9 * np.eye(2), 7 * np.eye(2)
Ls = [Lg @ Mg, Lmo @ Mm]
T = choose_target(Ls, stiffness=[340, 130])
sg, rg = strain_to_target(supercell_inplane(graphene(), Mg.astype(int)), T)
sm, rm = strain_to_target(supercell_inplane(mos2(), Mm.astype(int)), T)
need(len(sg) == 162 and len(sm) == 147, "9x9 graphene = 162 atoms, 7x7 MoS2 = 147 atoms")
need(np.allclose(inplane(sg), inplane(sm), atol=1e-8), "both components must end on the same lattice")
need(rg["max_abs_pct"] < rm["max_abs_pct"] and rm["max_abs_pct"] < 0.5, f"graphene {rg['max_abs_pct']:.3f} should be strained less than MoS2 {rm['max_abs_pct']:.3f}, both under 0.5")

nt = sum(len(re.findall(r"^def test_", pathlib.Path(f).read_text(), re.M)) for f in glob.glob("tests/test_strain_apply*.py"))
need(nt >= 8, f"found {nt} tests in tests/test_strain_apply*.py, need at least 8")
print("16d1 acceptance OK")
