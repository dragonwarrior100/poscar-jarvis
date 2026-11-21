"""Acceptance check for task 16a (strain math only: backend/app/strain.py + data/stiffness.yaml).
Run from backend/:  DEV_MOCK=1 ../.venv/bin/python ../tasks/task16a.verify.py
Contract. All lattices are 2x2 numpy arrays whose COLUMNS are the in-plane lattice vectors (as in tasks/task16.md).
    deformation(L, T)            -> F = T @ inv(L)
    polar(F)                     -> (R, U) with F = R @ U, R a rotation, U symmetric positive definite
    strain_report(L, T)          -> dict(principal_pct=[e1, e2] sorted descending, area_pct, max_abs_pct, rotation_deg)
                                    e = U - I, tensile positive, all in percent; area_pct = (det U - 1) * 100;
                                    rotation_deg is the absolute rotation angle of R
    choose_target(lattices, stiffness=None, rigid=None) -> 2x2 T minimizing sum_i k_i * A_i * |e_i|^2
                                    (stiffness: list of k in N/m, None entries mean equal weight;
                                     rigid: list of bool, a rigid component is never strained)
    stiffness_for(name)          -> k in N/m from data/stiffness.yaml, or None for unknown materials
No stiffness numbers in strain.py itself."""
import glob, os, pathlib, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_lib import need

try:
    from app.strain import deformation, polar, strain_report, choose_target, stiffness_for
except Exception as e:
    need(False, f"cannot import from app.strain: {e!r}")

need(pathlib.Path("app/data/stiffness.yaml").exists(), "app/data/stiffness.yaml must exist")
close = lambda a, b, tol=1e-4: abs(a - b) <= tol
rot = lambda deg: np.array([[np.cos(np.radians(deg)), -np.sin(np.radians(deg))],
                            [np.sin(np.radians(deg)),  np.cos(np.radians(deg))]])

# deformation and polar decomposition
L = np.array([[3.0, 0.0], [0.0, 3.0]])
T = np.array([[3.03, 0.0], [0.0, 2.97]])
F = deformation(L, T)
need(np.allclose(F, T @ np.linalg.inv(L)), "deformation must be T @ inv(L)")
R, U = polar(F)
need(np.allclose(R @ U, F, atol=1e-9), "polar: R @ U must equal F")
need(np.allclose(R @ R.T, np.eye(2), atol=1e-9) and close(np.linalg.det(R), 1.0, 1e-9), "polar: R must be a rotation")
need(np.allclose(U, U.T, atol=1e-9), "polar: U must be symmetric")

# strain report: tensile positive, sorted descending, rotation separate
r = strain_report(L, T)
need(close(r["principal_pct"][0], 1.0) and close(r["principal_pct"][1], -1.0), f"principal strains {r['principal_pct']}, expected [1.0, -1.0]")
need(close(r["max_abs_pct"], 1.0), "max_abs_pct should be 1.0")
need(close(r["area_pct"], (1.01 * 0.99 - 1) * 100), f"area_pct {r['area_pct']}")
need(close(r["rotation_deg"], 0.0), "rotation_deg should be 0 for a pure stretch")

r = strain_report(L, rot(10.0) @ L)
need(close(r["max_abs_pct"], 0.0, 1e-6), "a pure rotation has no strain")
need(close(r["rotation_deg"], 10.0, 1e-6), f"rotation_deg {r['rotation_deg']}, expected 10")

r = strain_report(L, 1.04 * L)
need(close(r["principal_pct"][0], 4.0) and close(r["principal_pct"][1], 4.0), "biaxial 4 percent tensile")
r = strain_report(L, 0.97 * L)
need(close(r["principal_pct"][1], -3.0) and r["max_abs_pct"] > 2.99, "compressive strain is negative, max_abs is its magnitude")

# a non-square (hexagonal) lattice
a = 2.46
Lh = np.array([[a, -a / 2], [0.0, a * np.sqrt(3) / 2]])
r = strain_report(Lh, 1.02 * Lh)
need(close(r["max_abs_pct"], 2.0), "hexagonal lattice, biaxial 2 percent")

# choose_target: closed form for scalar (isotropic) lattices with A_i = a_i^2:  t = sum(k a) / sum(k)
L1, L2 = 5 * 2.46, 4 * 3.18
Ls = [np.eye(2) * L1, np.eye(2) * L2]
t = choose_target(Ls, stiffness=[340, 130])
need(t.shape == (2, 2), "choose_target must return a 2x2 matrix")
need(close(t[0, 0], (340 * L1 + 130 * L2) / 470, 1e-3) and close(t[1, 1], t[0, 0], 1e-6) and abs(t[0, 1]) < 1e-6,
     f"choose_target gave {t.tolist()}, expected an isotropic t = {(340 * L1 + 130 * L2) / 470:.4f}")
# the stiffer layer must move less
e_g = abs(t[0, 0] / L1 - 1); e_m = abs(t[0, 0] / L2 - 1)
need(e_g < e_m, "the stiffer layer (graphene) must be strained less than the softer one (MoS2)")
# equal weights when stiffness is unknown
t = choose_target(Ls)
need(close(t[0, 0], (L1 + L2) / 2, 1e-3), "unknown stiffness means equal weights")
t = choose_target(Ls, stiffness=[None, 130])
need(close(t[0, 0], (L1 + L2) / 2, 1e-3), "a None stiffness means equal weight for that component")
# rigid components are never strained
t = choose_target(Ls, stiffness=[340, 130], rigid=[True, False])
need(np.allclose(t, Ls[0], atol=1e-9), "a rigid component must keep its own lattice exactly")
need(close(strain_report(Ls[0], t)["max_abs_pct"], 0.0, 1e-9), "rigid component strain must be 0")

# stiffness data
for name, k in (("graphene", 340), ("h-BN", 270), ("MoS2", 130), ("WS2", 140), ("MoSe2", 105)):
    need(stiffness_for(name) == k, f"stiffness_for({name!r}) = {stiffness_for(name)}, expected {k}")
need(stiffness_for("unobtainium") is None, "unknown material must give None, not a guess")

# no data hard-coded in code; tests exist
src = pathlib.Path("app/strain.py").read_text()
for num in ("340", "270", "130", "105"):
    need(not re.search(rf"\b{num}\b", src), f"strain.py contains {num}; stiffness values belong in stiffness.yaml")
nt = sum(len(re.findall(r"^def test_", pathlib.Path(f).read_text(), re.M)) for f in glob.glob("tests/test_strain*.py"))
need(nt >= 8, f"found {nt} tests in tests/test_strain*.py, need at least 8")

print("16a acceptance OK")
