"""Acceptance check for task 14a (family templates + registry entries + lookup).
Run from backend/:  DEV_MOCK=1 ../.venv/bin/python ../tasks/task14a.verify.py
Contract (tell the agent): backend/app/registry.py exposes
    lookup(name) -> entry or None        (case-insensitive, aliases; unknown -> None)
    build_monolayer(name, phase=None) -> pymatgen Structure, c axis along z, vacuum >= 10 A
and the data lives in backend/app/data/registry.yaml. No per-material numbers in Python."""
import glob, math, os, pathlib, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_lib import need

try:
    from app.registry import lookup, build_monolayer
except Exception as e:
    need(False, f"cannot import lookup/build_monolayer from app.registry: {e!r}")

need(pathlib.Path("app/data/registry.yaml").exists(), "app/data/registry.yaml must exist")

# name, atoms, in-plane a (SPEC section 8); tolerance 3 percent
CASES = [
    ("MoS2", 3, 3.18), ("WS2", 3, 3.18), ("MoSe2", 3, 3.32), ("WSe2", 3, 3.32),
    ("MoTe2", 3, 3.55), ("graphene", 2, 2.46), ("h-BN", 2, 2.51),
    ("GaS", 4, 3.64), ("GaSe", 4, 3.82), ("InSe", 4, 4.09),
    ("SnS2", 3, 3.70), ("HfS2", 3, 3.65), ("ZrSe2", 3, 3.79), ("PtSe2", 3, 3.75),
    ("Bi2Se3", 5, 4.19), ("Bi2Te3", 5, 4.40), ("Sb2Te3", 5, 4.28),
    ("silicene", 2, 3.87), ("germanene", 2, 4.06),
]
def inplane_a(s):
    return min(s.lattice.a, s.lattice.b)

built = {}
for name, n, a_ref in CASES:
    need(lookup(name) is not None, f"lookup({name!r}) returned None")
    s = build_monolayer(name)
    built[name] = s
    need(len(s) == n, f"{name}: {len(s)} atoms, expected {n}")
    a = inplane_a(s)
    need(abs(a - a_ref) / a_ref <= 0.03, f"{name}: a = {a:.3f}, expected {a_ref} within 3 percent")
    zs = [site.coords[2] for site in s]
    vac = s.lattice.c - (max(zs) - min(zs))
    need(vac >= 10.0, f"{name}: vacuum {vac:.1f} A along c is below 10 A")

# hexagonal entries: gamma = 120 degrees
for name in ("MoS2", "graphene", "h-BN", "GaSe", "Bi2Se3"):
    g = built[name].lattice.gamma
    need(abs(g - 120.0) < 1.0, f"{name}: gamma {g:.1f}, expected 120")

# phosphorene (rectangular, 4 atoms): a ~ 3.30, b in a sensible range
p = build_monolayer("phosphorene")
need(len(p) == 4, f"phosphorene: {len(p)} atoms, expected 4")
ab = sorted([p.lattice.a, p.lattice.b])
need(abs(ab[0] - 3.30) / 3.30 <= 0.03, f"phosphorene short axis {ab[0]:.3f}, expected 3.30")
need(4.3 <= ab[1] <= 4.7, f"phosphorene long axis {ab[1]:.3f}, expected 4.3 to 4.7")

# composition
need(built["MoS2"].composition.reduced_formula == "MoS2", "MoS2 composition")
need(built["GaSe"].composition.reduced_formula == "GaSe", "GaSe composition")
need(built["Bi2Se3"].composition.reduced_formula == "Bi2Se3", "Bi2Se3 composition")

# graphene is flat, silicene and germanene are buckled
def zspread(s):
    zs = [site.coords[2] for site in s]
    return max(zs) - min(zs)
need(zspread(built["graphene"]) < 0.05, "graphene should be flat")
need(0.3 <= zspread(built["silicene"]) <= 0.6, f"silicene buckling {zspread(built['silicene']):.2f}, expected ~0.45")
need(0.5 <= zspread(built["germanene"]) <= 0.9, f"germanene buckling {zspread(built['germanene']):.2f}, expected ~0.69")

# phases: 1H has the two S atoms stacked in projection, 1T does not
def s_offset(s):
    idx = [i for i, x in enumerate(s) if x.specie.symbol == "S"]
    d = (s.frac_coords[idx[0]][:2] - s.frac_coords[idx[1]][:2]) % 1.0
    d = [min(x, 1 - x) for x in d]
    return math.hypot(*d)
h = build_monolayer("MoS2", phase="1H")
t = build_monolayer("MoS2", phase="1T")
need(len(t) == 3, "MoS2 1T should have 3 atoms")
need(s_offset(h) < 0.02, "MoS2 1H: the two S atoms should sit on top of each other in projection")
need(s_offset(t) > 0.2, "MoS2 1T: the two S atoms should be offset in projection")

# aliases and unknown names
need(lookup("hBN") is not None and lookup("boron nitride") is not None, "h-BN aliases (hBN, boron nitride) not resolved")
need(lookup("mos2") is not None, "lookup must be case-insensitive")
need(lookup("unobtainium3") is None, "unknown material must return None, not a guess")

# the checker must find no errors on a clean registry monolayer (Bi2O2Se excluded: electrostatic layers)
try:
    from app.validate import run_checks
    for name in ("MoS2", "graphene", "GaSe", "Bi2Se3"):
        bad = [c.code for c in run_checks(built[name]) if c.severity == "error"]
        need(not bad, f"{name}: checker reports errors {bad}")
except ImportError:
    need(False, "cannot import run_checks from app.validate")

# no per-material numbers hard-coded in Python
src = pathlib.Path("app/registry.py").read_text()
for num in ("3.18", "2.46", "3.82", "4.19", "3.87"):
    need(num not in src, f"registry.py contains the hard-coded value {num}; it belongs in registry.yaml")

# tests exist
nt = sum(len(__import__("re").findall(r"^def test_", pathlib.Path(f).read_text(), __import__("re").M))
         for f in glob.glob("tests/test_registry*.py"))
need(nt >= 8, f"found {nt} tests in tests/test_registry*.py, need at least 8")

print("14a acceptance OK")
