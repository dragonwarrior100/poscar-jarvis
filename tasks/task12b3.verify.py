from verify_lib import *
import app.validate as V

P = dict(periodic=[True, True, False])
need("W104" not in codes(V.run_checks(bilayer_with_gap(3.0), **P)), "a natural 3.0 A van der Waals gap must not fire W104")
need("W104" in codes(V.run_checks(bilayer_with_gap(1.5), **P)), "a 1.5 A gap must fire W104 (overlap)")
need("W104" in codes(V.run_checks(bilayer_with_gap(6.0), **P)), "a 6.0 A gap must fire W104 (detached)")

ref = {"O-O": 1.21}
nb = dict(periodic=[False, False, False], molecule_reference=ref)
need("W105" not in codes(V.run_checks(o2_box(1.21), **nb)), "bond 1.21 must not fire W105")
need("W105" not in codes(V.run_checks(o2_box(1.22), **nb)), "bond 1.22 (0.8 percent) must not fire W105")
need("W105" in codes(V.run_checks(o2_box(1.30), **nb)), "bond 1.30 (7 percent) must fire W105")

n, text = count_tests("tests/test_checks_b3.py")
need(n >= 5, f"tests/test_checks_b3.py has only {n} tests")
print("12b3 acceptance OK")
