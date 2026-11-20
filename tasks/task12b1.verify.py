from verify_lib import *
import app.validate as V

mono = with_vacuum(load("mos2_monolayer"), 20.0)
P = dict(periodic=[True, True, False])

def run(pct=None, **kw):
    if pct is not None:
        kw["strain_report"] = [{"component": "A", "max_abs_pct": pct}]
    return V.run_checks(mono, **P, **kw)

c1 = codes(run(1.0))
need("W101" not in c1 and "E006" not in c1, f"1% strain must fire neither W101 nor E006: {c1}")
c3 = codes(run(3.0))
need("W101" in c3 and "E006" not in c3, f"3% strain must fire W101 only: {c3}")
c6 = codes(run(6.0))
need("W101" in c6 and "E006" in c6, f"6% strain must fire W101 and E006: {c6}")
ca = codes(run(6.0, strain_authorized=True))
need("W101" in ca and "E006" not in ca, f"authorized 6% strain: W101 but no E006: {ca}")
cm = codes(run(6.0, max_strain_pct=8))
need("W101" in cm and "E006" not in cm, f"limit 8% with 6% strain: W101 but no E006: {cm}")

skew = Structure(Lattice.from_parameters(3.16, 3.16, mono.lattice.c, 90, 90, 20), mono.species, mono.frac_coords)
need("W102" in codes(V.run_checks(skew, **P)), "gamma = 20 degrees must fire W102")
need("W102" not in codes(run()), "a 120 degree hexagonal cell must not fire W102")
need("W106" in codes(run(geometry_estimated=True)), "geometry_estimated=True must fire W106")
need("W106" not in codes(run()), "W106 must not fire by default")

n, text = count_tests("tests/test_checks_b1.py")
need(n >= 5, f"tests/test_checks_b1.py has only {n} tests")
print("12b1 acceptance OK")
