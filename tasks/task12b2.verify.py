from verify_lib import *
import app.validate as V

P = dict(periodic=[True, True, False])
plain = with_vacuum(load("mos2_monolayer"), 20.0)
jan = janus(plain)
need("W103" not in codes(V.run_checks(plain, **P)), "plain MoS2 must not fire W103")
w = V.run_checks(jan, **P)
need("W103" in codes(w), f"Janus must fire W103, got {codes(w)}")
txt = " ".join(messages(w, "W103"))
need("LDIPOL" in txt and "IDIPOL" in txt, "the W103 message must mention LDIPOL and IDIPOL")
need("W103" in codes(V.run_checks(h_on_top(plain), **P)), "MoS2 with H on one side must fire W103")
need("W103" not in codes(V.run_checks(load("mos2_bulk"), periodic=[True, True, True])), "bulk must not fire W103")

need("E002" in codes(V.run_checks(with_vacuum(janus(load("mos2_monolayer")), 12.0), **P)), "polar slab with 12 A vacuum must fire E002 (limit 15)")
need("E002" not in codes(V.run_checks(with_vacuum(load("mos2_monolayer"), 12.0), **P)), "plain slab with 12 A vacuum must not fire E002 (limit 10)")

o2 = V.run_checks(o2_box(), periodic=[False, False, False])
need("W107" in codes(o2), f"O2 must fire W107, got {codes(o2)}")
need("W107" not in codes(V.run_checks(plain, **P)), "plain MoS2 must not fire W107")
fe = plain.copy()
fe.replace([i for i, x in enumerate(fe) if x.specie.symbol == "Mo"][0], "Fe")
need("W107" in codes(V.run_checks(fe, **P)), "a structure containing Fe must fire W107")

mono_i = " ".join(messages(V.run_checks(plain, **P), "I201")).lower()
need("k-point" in mono_i or "kpoint" in mono_i, "I201 for a monolayer must mention k-points")
o2_i = " ".join(messages(o2, "I201"))
need("ISPIN" in o2_i and "MAGMOM" in o2_i, "I201 for O2 must mention ISPIN and MAGMOM")

n, text = count_tests("tests/test_checks_b2.py")
need(n >= 6, f"tests/test_checks_b2.py has only {n} tests")
print("12b2 acceptance OK")
