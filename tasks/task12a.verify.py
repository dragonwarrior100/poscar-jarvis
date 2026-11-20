import dataclasses
from verify_lib import *
import app.validate as V

need(hasattr(V, "run_checks") and hasattr(V, "Check"), "app.validate must define run_checks and Check")
need(hasattr(V, "validate_structure"), "validate_structure must still exist")
names = {f.name for f in dataclasses.fields(V.Check)} if dataclasses.is_dataclass(V.Check) else set()
need({"code", "severity", "message", "measured", "threshold", "atoms"} <= names, f"Check fields wrong: {names}")

P = dict(periodic=[True, True, False])
mono = load("mos2_monolayer")
good = V.run_checks(with_vacuum(mono, 20.0), **P)
need(not any(c.severity == "error" for c in good), f"clean monolayer fired errors: {codes(good)}")
need("E002" not in codes(good), "20 A of vacuum must not fire E002")
need("E002" in codes(V.run_checks(with_vacuum(mono, 3.0), **P)), "3 A of vacuum must fire E002")

bad = mono.copy()
mo = [i for i, x in enumerate(bad) if x.specie.symbol == "Mo"][0]
si = [i for i, x in enumerate(bad) if x.specie.symbol == "S"][0]
bad.translate_sites([si], (bad[mo].coords - bad[si].coords) + [0.3, 0.0, 0.0], frac_coords=False, to_unit_cell=False)
need("E001" in codes(V.run_checks(bad, **P)), "overlapping atoms must fire E001")

need("E003" in codes(V.run_checks(mono, intended_layers=2, **P)), "intended_layers=2 on one layer must fire E003")
need("E003" not in codes(V.run_checks(mono, intended_layers=1, **P)), "intended_layers=1 on one layer must not fire E003")
need("E004" in codes(V.run_checks(mono, expected_counts={"Mo": 2, "S": 4}, **P)), "wrong expected_counts must fire E004")
need("E004" not in codes(V.run_checks(mono, expected_counts={"Mo": 1, "S": 2}, **P)), "right expected_counts must not fire E004")

tiny = Structure(Lattice.cubic(0.5), ["Si"], [[0, 0, 0]])
res = V.run_checks(tiny)
need("E005" in codes(res), "a lattice vector below 1 A must fire E005")
need(hasattr(res[0], "as_dict"), "Check needs an as_dict() method")

n, text = count_tests("tests/test_checks.py")
need(n >= 8, f"tests/test_checks.py has only {n} tests")
for c in ["E001", "E002", "E003", "E004", "E005"]:
    need(c in text, f"tests/test_checks.py never mentions {c}")
print("12a acceptance OK")
