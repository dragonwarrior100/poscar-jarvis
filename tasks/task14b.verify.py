"""Acceptance check for task 14b (substitute_plane, Janus entries, functionalize, graphane/fluorographene).
Run from backend/:  DEV_MOCK=1 ../.venv/bin/python ../tasks/task14b.verify.py
Contract: backend/app/registry.py additionally exposes
    substitute_plane(structure, plane, from_element, to_element) -> (Structure, notes: list[str])
        plane is "top", "bottom" or an int (n-th plane along the normal, 0 = lowest);
        raises ValueError naming the element if from_element is not in that plane;
        notes is non-empty and says the lattice is an estimated Vegard average.
    functionalize(structure, species, coverage, pattern) -> Structure
        pattern "chair" with coverage 1.0 on graphene gives graphane (CH) / fluorographene (CF);
        raises ValueError for coverage outside (0, 1].
Registry names that must build_monolayer: MoSSe MoSTe MoSeTe WSSe WSTe WSeTe graphane fluorographene.
Bond lengths for functionalization come from registry.yaml, not Python."""
import glob, os, pathlib, re, sys
from pymatgen.core import Composition
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_lib import need, codes

try:
    from app.registry import build_monolayer, lookup, substitute_plane, functionalize
    from app.validate import run_checks as _run_checks
except Exception as e:
    need(False, f"import failed: {e!r}")

def run_checks(s, **kw):
    # call the checker the way build() does: 2D sheet, periodic in-plane only
    kw.setdefault("periodic", (True, True, False))
    return _run_checks(s, **kw)

def pair_dist(s, sym_a, sym_b):
    ds = []
    for i, a in enumerate(s):
        if a.specie.symbol != sym_a:
            continue
        for j, b in enumerate(s):
            if b.specie.symbol == sym_b and j != i:
                ds.append(s.get_distance(i, j))
    return min(ds)

def species_by_z(s):
    return [x.specie.symbol for x in sorted(s, key=lambda x: x.coords[2])]

# ---- Janus registry entries: 3 atoms, a = Vegard average of the parents (3 percent), polar W103
JANUS = {"MoSSe": 3.25, "MoSTe": 3.365, "MoSeTe": 3.435,
         "WSSe": 3.25, "WSTe": 3.365, "WSeTe": 3.435}
for name, a_ref in JANUS.items():
    need(lookup(name) is not None, f"lookup({name!r}) returned None")
    s = build_monolayer(name)
    need(len(s) == 3, f"{name}: {len(s)} atoms, expected 3")
    a = min(s.lattice.a, s.lattice.b)
    need(abs(a - a_ref) / a_ref <= 0.03, f"{name}: a = {a:.3f}, expected {a_ref} within 3 percent")
    order = species_by_z(s)
    need(order[0] != order[-1] and order[1] in ("Mo", "W"),
         f"{name}: expected X-M-Y with different outer atoms, got {order}")
    c = run_checks(s)
    need("W103" in codes(c), f"{name}: a Janus layer is polar, W103 must fire (got {codes(c)})")
    need(not [x.code for x in c if x.severity == "error"], f"{name}: checker errors {[x.code for x in c if x.severity == 'error']}")

need("W103" not in codes(run_checks(build_monolayer("MoS2"))), "plain MoS2 must not trigger W103")

# ---- substitute_plane directly
mos2 = build_monolayer("MoS2")
a_parent = min(mos2.lattice.a, mos2.lattice.b)
for plane in ("bottom", "top", 0):
    out, notes = substitute_plane(mos2, plane, "S", "Se")
    need(out.composition.reduced_formula == Composition("MoSSe").reduced_formula, f"substitute_plane({plane!r}): composition {out.composition.reduced_formula}")
    need(notes and any("estimat" in n.lower() for n in notes), f"substitute_plane({plane!r}): notes must flag the estimated lattice")
    a = min(out.lattice.a, out.lattice.b)
    need(a_parent < a < 3.32, f"substitute_plane({plane!r}): a = {a:.3f} should lie between the MoS2 and MoSe2 values")
out, _ = substitute_plane(mos2, "top", "S", "Se")
need(species_by_z(out)[-1] == "Se", "substitute_plane('top') must put Se on the top plane")
out, _ = substitute_plane(mos2, "bottom", "S", "Se")
need(species_by_z(out)[0] == "Se", "substitute_plane('bottom') must put Se on the bottom plane")
need(len(mos2) == 3 and mos2.composition.reduced_formula == Composition("MoS2").reduced_formula, "substitute_plane must not modify its input")
try:
    substitute_plane(mos2, "top", "Cl", "Se")
except ValueError as e:
    need("Cl" in str(e), "ValueError should name the missing element")
else:
    need(False, "substitute_plane must raise ValueError when from_element is not in the plane")

# ---- graphane and fluorographene
for name, X, lo, hi in (("graphane", "H", 1.0, 1.2), ("fluorographene", "F", 1.3, 1.45)):
    need(lookup(name) is not None, f"lookup({name!r}) returned None")
    s = build_monolayer(name)
    need(len(s) == 4, f"{name}: {len(s)} atoms, expected 4")
    need(s.composition.reduced_formula == Composition("C" + X).reduced_formula, f"{name}: composition {s.composition.reduced_formula}")
    d = pair_dist(s, "C", X)
    need(lo <= d <= hi, f"{name}: C-{X} bond {d:.2f} outside {lo} to {hi}")
    cc = pair_dist(s, "C", "C")
    need(1.45 <= cc <= 1.62, f"{name}: C-C bond {cc:.2f} should be sp3-like (1.45 to 1.62)")
    zc = [x.coords[2] for x in s if x.specie.symbol == "C"]
    zx = [x.coords[2] for x in s if x.specie.symbol == X]
    need(max(zx) > max(zc) and min(zx) < min(zc), f"{name}: chair pattern needs {X} above one C and below the other")
    need(abs(min(s.lattice.a, s.lattice.b) - 2.5) < 0.2, f"{name}: a = {min(s.lattice.a, s.lattice.b):.2f}, expected about 2.5")
    need(not [x.code for x in run_checks(s) if x.severity == "error"], f"{name}: checker errors")

# functionalize directly on graphene
g = build_monolayer("graphene")
out = functionalize(g, "H", 1.0, "chair")
need(len(out) == 4 and out.composition.reduced_formula == Composition("CH").reduced_formula, "functionalize(graphene, H, 1.0, chair) should give 4 atoms CH")
need(len(g) == 2, "functionalize must not modify its input")
for bad in (0.0, 1.5, -0.2):
    try:
        functionalize(g, "H", bad, "chair")
    except ValueError:
        pass
    else:
        need(False, f"functionalize must reject coverage {bad}")

# ---- no hard-coded numbers in Python; tests exist
src = pathlib.Path("app/registry.py").read_text()
for num in ("1.09", "1.37", "1.10"):
    need(num not in src, f"registry.py contains {num}; bond lengths belong in registry.yaml")
nt = sum(len(re.findall(r"^def test_", pathlib.Path(f).read_text(), re.M))
         for f in glob.glob("tests/test_registry_14b*.py"))
need(nt >= 8, f"found {nt} tests in tests/test_registry_14b*.py, need at least 8")

print("14b acceptance OK")
