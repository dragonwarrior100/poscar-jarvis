"""Acceptance check for task 16c (assemble_stack: ordering, gaps, shifts, vacuum). Run from backend/:
   DEV_MOCK=1 ../.venv/bin/python ../tasks/task16c.verify.py
Contract: backend/app/stack.py exposes
    assemble_stack(components, order, interfaces=None, vacuum_A=20.0) -> pymatgen Structure
  components: dict id -> Structure (c axis along z). All components must already share the same in-plane lattice
              (within 1e-6); otherwise ValueError mentioning "lattice". (Matching and strain are task 16d.)
  order: ids from bottom to top.
  interfaces: optional list of dicts {"between": [lower_id, upper_id], "gap_A": float | "auto",
              "shift_frac": [x, y] | "AA" | "AB" | "BA", "twist_deg": 0}. Missing interface: gap 3.3, shift AA.
  gap_A is the plane-to-plane distance: lowest z of the upper component minus highest z of the lower one.
  "auto": the smallest gap in steps of 0.05 A at which every cross-interface atom pair is at least
          0.85 x (sum of pymatgen van_der_waals_radius) apart.
  Presets as shifts of the UPPER component in fractional in-plane coordinates: AA = [0,0], AB = [1/3,2/3], BA = [2/3,1/3]
  (cell with gamma = 120). Presets 2H, AA' and 3R are NOT implemented in 16c: raise ValueError naming the preset.
  shift "search" raises ValueError whose message lists the named stackings (AA, AB, BA). twist_deg != 0 raises
  ValueError mentioning "twist" (twist comes later).
  vacuum_A is the total vacuum between periodic images: c = (zmax - zmin) + vacuum_A.
  The returned structure has site_properties["component"] = id per site. Inputs are never modified."""
import glob, os, pathlib, re, sys
import numpy as np
from pymatgen.core import Structure, Lattice, Element
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_lib import need

try:
    from app.stack import assemble_stack
    from app.validate import run_checks
except Exception as e:
    need(False, f"import failed: {e!r}")

A = 2.46
def graphene(a=A):
    return Structure(Lattice.hexagonal(a, 10.0), ["C", "C"], [[0, 0, .5], [1 / 3, 2 / 3, .5]])
def hbn(a=A):
    return Structure(Lattice.hexagonal(a, 10.0), ["B", "N"], [[0, 0, .5], [1 / 3, 2 / 3, .5]])
def mos2(a=3.18, h=1.59, c=15.0):
    return Structure(Lattice.hexagonal(a, c), ["Mo", "S", "S"],
                     [[1 / 3, 2 / 3, .5], [2 / 3, 1 / 3, .5 + h / c], [2 / 3, 1 / 3, .5 - h / c]])

def comp_idx(s, cid):
    return [i for i, c in enumerate(s.site_properties["component"]) if c == cid]
def zs(s, cid):
    return [s[i].coords[2] for i in comp_idx(s, cid)]
def gap(s, lo, up):
    return min(zs(s, up)) - max(zs(s, lo))
def vertical_pairs(s, lo, up, tol=0.05):
    n = 0
    for i in comp_idx(s, lo):
        for j in comp_idx(s, up):
            d = (s.frac_coords[i][:2] - s.frac_coords[j][:2] + 0.5) % 1.0 - 0.5
            if np.linalg.norm(s.lattice.matrix[:2, :2].T @ d) < tol:
                n += 1
    return n
def iface(lo, up, gap_A=3.35, shift="AA", twist=0):
    return {"between": [lo, up], "gap_A": gap_A, "shift_frac": shift, "twist_deg": twist}

# 1. AA graphene bilayer: gap, vacuum, labels, aligned atoms, lower layer untouched
g, g2 = graphene(), graphene()
before = g.cart_coords.copy()
s = assemble_stack({"a": g, "b": g2}, ["a", "b"], [iface("a", "b", 3.35, "AA")], vacuum_A=20.0)
need(len(s) == 4 and sorted(s.site_properties["component"]) == ["a", "a", "b", "b"], "bilayer must have 4 labelled atoms")
need(abs(gap(s, "a", "b") - 3.35) < 1e-6, f"plane-to-plane gap {gap(s, 'a', 'b'):.6f}, expected 3.35")
need(abs(s.lattice.c - ((max(c[2] for c in s.cart_coords) - min(c[2] for c in s.cart_coords)) + 20.0)) < 1e-6, "c must be thickness + vacuum_A")
need(abs(s.lattice.a - A) < 1e-6 and abs(s.lattice.b - A) < 1e-6 and abs(s.lattice.gamma - 120) < 1e-6, "in-plane lattice must be unchanged")
need(abs(s.lattice.matrix[2][0]) < 1e-9 and abs(s.lattice.matrix[2][1]) < 1e-9, "c axis must stay along z")
need(vertical_pairs(s, "a", "b") == 2, "AA: both atoms of the upper layer sit directly above the lower ones")
need(np.allclose(g.cart_coords, before), "inputs must not be modified")

# 2. AB: exactly one dimer pair; preset equals the explicit shift
s_ab = assemble_stack({"a": graphene(), "b": graphene()}, ["a", "b"], [iface("a", "b", 3.35, "AB")])
need(vertical_pairs(s_ab, "a", "b") == 1, f"AB (Bernal): exactly one vertically aligned pair, got {vertical_pairs(s_ab, 'a', 'b')}")
s_x = assemble_stack({"a": graphene(), "b": graphene()}, ["a", "b"], [iface("a", "b", 3.35, [1 / 3, 2 / 3])])
d = (s_ab.frac_coords[:, :2] - s_x.frac_coords[:, :2] + 0.5) % 1.0 - 0.5
need(np.abs(d).max() < 1e-6, "preset AB must equal the explicit shift [1/3, 2/3]")
s_ba = assemble_stack({"a": graphene(), "b": graphene()}, ["a", "b"], [iface("a", "b", 3.35, "BA")])
need(vertical_pairs(s_ba, "a", "b") == 1, "BA also has exactly one aligned pair")

# 3. auto gap: smallest 0.05 A step meeting 0.85 x vdW sum
s_auto = assemble_stack({"a": graphene(), "b": graphene()}, ["a", "b"], [iface("a", "b", "auto", "AA")])
rc = Element("C").van_der_waals_radius
limit = 0.85 * 2 * rc
dmin = min(s_auto.get_distance(i, j) for i in comp_idx(s_auto, "a") for j in comp_idx(s_auto, "b"))
need(dmin >= limit - 1e-9, f"auto gap: nearest cross distance {dmin:.3f} is below 0.85 x vdW sum = {limit:.3f}")
need(dmin <= limit + 0.0501, f"auto gap should be the smallest valid step, got {dmin:.3f} for limit {limit:.3f}")

# 4. MoS2 bilayer: plane-to-plane means outer S plane to outer S plane
sm = assemble_stack({"m1": mos2(), "m2": mos2()}, ["m1", "m2"], [iface("m1", "m2", 3.3, "AA")])
need(len(sm) == 6 and abs(gap(sm, "m1", "m2") - 3.3) < 1e-6, f"MoS2 bilayer gap {gap(sm, 'm1', 'm2'):.4f}, expected 3.3 between outer S planes")

# 5. three components, order bottom to top, default interfaces (gap 3.3, AA)
s3 = assemble_stack({"g": graphene(), "h": hbn(), "g2": graphene()}, ["g", "h", "g2"])
order = []
for i in np.argsort([c[2] for c in s3.cart_coords]):
    c = s3.site_properties["component"][i]
    if not order or order[-1] != c:
        order.append(c)
need(order == ["g", "h", "g2"], f"components must stack in the given order, got {order}")
need(abs(gap(s3, "g", "h") - 3.3) < 1e-6 and abs(gap(s3, "h", "g2") - 3.3) < 1e-6, "missing interfaces default to a 3.3 A gap")
sr = assemble_stack({"g": graphene(), "h": hbn(), "g2": graphene()}, ["g2", "h", "g"])
need(sr.site_properties["component"][int(np.argmin([c[2] for c in sr.cart_coords]))] == "g2", "reversing the order reverses the stack")

# 6. errors are clear and nothing is guessed
def raises(f, needle, why):
    try:
        f()
    except ValueError as e:
        need(needle.lower() in str(e).lower(), f"{why}: message should mention {needle!r}, got: {e}")
        return
    need(False, f"{why}: expected ValueError")
raises(lambda: assemble_stack({"a": graphene(), "b": graphene(2.60)}, ["a", "b"]), "lattice", "mismatched in-plane lattices")
raises(lambda: assemble_stack({"a": graphene()}, ["a", "zzz"]), "zzz", "unknown id in order")
raises(lambda: assemble_stack({"a": graphene(), "b": graphene()}, ["a", "b"], [iface("a", "b", 3.35, "search")]), "AB", "shift 'search'")
raises(lambda: assemble_stack({"a": graphene(), "b": graphene()}, ["a", "b"], [iface("a", "b", 3.35, "AA", 5.0)]), "twist", "nonzero twist")
for p in ("2H", "AA'", "3R"):
    raises(lambda p=p: assemble_stack({"a": graphene(), "b": graphene()}, ["a", "b"], [iface("a", "b", 3.35, p)]), p, f"preset {p}")

# 7. the checker accepts a clean two-layer stack
chk = run_checks(s_ab, periodic=(True, True, False), intended_layers=2)
errs = [c.code for c in chk if c.severity == "error"]
need(not errs, f"clean AB bilayer should have no checker errors, got {errs}")

# tests exist
nt = sum(len(re.findall(r"^def test_", pathlib.Path(f).read_text(), re.M)) for f in glob.glob("tests/test_stack*.py"))
need(nt >= 8, f"found {nt} tests in tests/test_stack*.py, need at least 8")
print("16c acceptance OK")
