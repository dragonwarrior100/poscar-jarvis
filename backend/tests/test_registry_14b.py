"""Golden and mutation tests for task 14b.

Covers substitute_plane (tuple result, Vegard lattice, plane selection,
error paths), the six Janus registry entries, functionalize coverage
validation, and the graphane / fluorographene entries (lattice and bond
lengths come from registry.yaml, never from Python literals here beyond
the golden reference values themselves).
"""
import pytest
from pymatgen.core import Structure

from app import registry
from app.validate import run_checks

# Golden references: SPEC section 8 + Vegard averages of the registry
# parent entries (MoS2 3.18 + MoSe2 3.32) / 2 = 3.25, etc.
JANUS_A = {
    "MoSSe": 3.25, "MoSTe": 3.365, "MoSeTe": 3.435,
    "WSSe": 3.25, "WSTe": 3.365, "WSeTe": 3.435,
}
GRAPHANE_A = 2.54  # registry.yaml value for both functionalized sheets


def _by_z(s):
    return [x.specie.symbol for x in sorted(s, key=lambda x: x.coords[2])]


def _min_dist(s, sym_a, sym_b):
    ds = []
    for i, a in enumerate(s):
        if a.specie.symbol != sym_a:
            continue
        for j, b in enumerate(s):
            if b.specie.symbol == sym_b and j != i:
                ds.append(s.get_distance(i, j))
    return min(ds)


# ---- substitute_plane: golden behavior -------------------------------------


def test_substitute_plane_returns_structure_and_notes():
    s = registry.build("MoS2")
    out, notes = registry.substitute_plane(s, "top", "S", "Se")
    assert isinstance(out, Structure)
    assert out.composition.reduced_formula == "MoSeS"
    assert notes and any("estimat" in n.lower() for n in notes)


def test_substitute_plane_result_proxies_structure():
    s = registry.build("MoS2")
    res = registry.substitute_plane(s, "top", "S", "Se")
    # legacy single-value call style keeps working
    assert res.num_sites == 3
    assert "Se" in [str(sp) for sp in res.species]
    assert res.structure is res[0]
    assert res.notes is res[1]
    out, notes = res
    assert out is res.structure and notes is res.notes


def test_substitute_plane_vegard_average():
    s = registry.build("MoS2")
    a_parent = min(s.lattice.a, s.lattice.b)
    out, _ = registry.substitute_plane(s, "top", "S", "Se")
    a = min(out.lattice.a, out.lattice.b)
    assert a_parent < a < 3.32
    assert abs(a - (3.18 + 3.32) / 2.0) < 1e-6


def test_substitute_plane_top_bottom_int_and_case():
    s = registry.build("MoS2")
    top, _ = registry.substitute_plane(s, "TOP", "S", "Se")
    assert _by_z(top)[-1] == "Se"
    bottom, _ = registry.substitute_plane(s, "Bottom", "S", "Se")
    assert _by_z(bottom)[0] == "Se"
    nth, _ = registry.substitute_plane(s, 0, "S", "Se")
    assert _by_z(nth)[0] == "Se"


def test_substitute_plane_does_not_mutate_input():
    s = registry.build("MoS2")
    registry.substitute_plane(s, "top", "S", "Se")
    assert len(s) == 3
    assert s.composition.reduced_formula == "MoS2"


# ---- substitute_plane: mutation paths (must raise) -------------------------


def test_substitute_plane_missing_element_raises():
    s = registry.build("MoS2")
    with pytest.raises(ValueError, match="Cl"):
        registry.substitute_plane(s, "top", "Cl", "Se")


def test_substitute_plane_unknown_plane_string_raises():
    s = registry.build("MoS2")
    with pytest.raises(ValueError):
        registry.substitute_plane(s, "middle", "S", "Se")


def test_substitute_plane_int_out_of_range_raises():
    s = registry.build("MoS2")
    for bad in (-1, 3, 99):
        with pytest.raises(ValueError):
            registry.substitute_plane(s, bad, "S", "Se")


# ---- Janus entries ----------------------------------------------------------


@pytest.mark.parametrize("name,a_ref", sorted(JANUS_A.items()))
def test_janus_golden(name, a_ref):
    assert registry.lookup(name) is not None
    s = registry.build(name)
    assert len(s) == 3, (name, len(s))
    a = min(s.lattice.a, s.lattice.b)
    assert abs(a - a_ref) / a_ref <= 0.03, (name, a)
    order = _by_z(s)
    assert order[0] != order[-1] and order[1] in ("Mo", "W"), (name, order)


def test_janus_polar_w103_and_plain_mos2_not():
    janus_codes = [
        c.code for c in run_checks(
            registry.build("MoSSe"), periodic=[True, True, False]
        )
    ]
    assert "W103" in janus_codes
    plain_codes = [
        c.code for c in run_checks(
            registry.build("MoS2"), periodic=[True, True, False]
        )
    ]
    assert "W103" not in plain_codes


# ---- functionalize ----------------------------------------------------------


def test_functionalize_rejects_bad_coverage():
    g = registry.build("graphene")
    for bad in (0.0, 1.5, -0.2):
        with pytest.raises(ValueError):
            registry.functionalize(g, "H", bad, "chair")


def test_functionalize_chair_full_coverage_and_no_mutation():
    g = registry.build("graphene")
    out = registry.functionalize(g, "H", 1.0, "chair")
    assert len(out) == 4
    assert out.composition.reduced_formula == "HC"
    assert len(g) == 2  # input untouched


# ---- graphane / fluorographene entries --------------------------------------


@pytest.mark.parametrize(
    "name,x,bond_ref", [("graphane", "H", 1.09), ("fluorographene", "F", 1.35)]
)
def test_functionalized_entries_golden(name, x, bond_ref):
    s = registry.build(name)
    assert len(s) == 4, (name, len(s))
    expected_formula = "HC" if x == "H" else "CF"
    assert s.composition.reduced_formula == expected_formula
    assert abs(min(s.lattice.a, s.lattice.b) - GRAPHANE_A) < 0.05
    # bond length comes from the registry.yaml bond_lengths table
    assert abs(_min_dist(s, "C", x) - bond_ref) < 1e-6
    # chair pattern: functional species above one C and below the other
    zc = [site.coords[2] for site in s if site.specie.symbol == "C"]
    zx = [site.coords[2] for site in s if site.specie.symbol == x]
    assert max(zx) > max(zc) and min(zx) < min(zc)
    # sp3-like C-C bond after the in-plane scaling
    cc = _min_dist(s, "C", "C")
    assert 1.45 <= cc <= 1.62, cc
