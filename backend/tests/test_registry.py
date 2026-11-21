"""Registry tests (task 14). Run with DEV_MOCK=1."""
import os
os.environ.setdefault("DEV_MOCK", "1")

import pytest

from app import registry, validate
from app.intent import Source


def test_list_entries_nonempty():
    ids = registry.list_entries()
    assert isinstance(ids, list)
    assert len(ids) > 0
    assert "MoS2" in ids
    assert "graphene" in ids


def test_get_entry_unknown_none():
    assert registry.get_entry("definitely-not-a-material") is None


def test_build_unknown_raises_clarifying():
    with pytest.raises(ValueError) as exc:
        registry.build("definitely-not-a-material")
    assert "clarifying_question" in str(exc.value)


def test_mx2_atom_count():
    for name in ("MoS2", "WS2", "MoSe2", "WSe2", "SnS2", "HfS2", "ZrS2", "PtS2"):
        s = registry.build(name)
        assert s.num_sites == 3, (name, s.num_sites)


def test_graphene_hbn_atom_count():
    for name in ("graphene", "hBN", "BN"):
        s = registry.build(name)
        assert s.num_sites == 2, (name, s.num_sites)


def test_phosphorene_atom_count():
    s = registry.build("phosphorene")
    assert s.num_sites == 4


def test_gase_atom_count():
    for name in ("GaS", "GaSe", "GaTe", "InS", "InSe", "InTe"):
        s = registry.build(name)
        assert s.num_sites == 4, (name, s.num_sites)


def test_quintuple_atom_count():
    for name in ("Bi2Se3", "Bi2Te3", "Sb2Te3"):
        s = registry.build(name)
        assert s.num_sites == 5, (name, s.num_sites)


def test_bi2o2x_atom_count():
    for name in ("Bi2O2S", "Bi2O2Se", "Bi2O2Te"):
        s = registry.build(name)
        assert s.num_sites == 5, (name, s.num_sites)


def test_janus_atom_count():
    for name in ("MoSSe", "MoSTe", "MoSeTe", "WSSe", "WSTe", "WSeTe"):
        s = registry.build(name)
        assert s.num_sites == 3, (name, s.num_sites)


def test_janus_polar():
    for name in ("MoSSe", "WSSe"):
        s = registry.build(name)
        checks = validate.run_checks(s, periodic=[True, True, False])
        codes = [c.code for c in checks]
        assert "W103" in codes, (name, codes)


def test_graphane_atom_count():
    s = registry.build("graphane")
    assert s.num_sites == 4


def test_fluorographene_atom_count():
    s = registry.build("fluorographene")
    assert s.num_sites == 4


def test_a_within_3_percent():
    expected = {
        "MoS2": 3.18, "graphene": 2.46, "phosphorene": 3.30,
        "GaSe": 3.82, "Bi2Se3": 4.19, "Bi2O2Se": 3.90, "hBN": 2.51,
        "silicene": 3.87, "germanene": 4.06,
    }
    for name, a in expected.items():
        s = registry.build(name)
        assert abs(s.lattice.a - a) / a < 0.03, (name, s.lattice.a, a)


def test_phases():
    for ph in ("1H", "1T", "1T'", "2H"):
        s = registry.build("MoS2", phase=ph)
        assert s.num_sites == 3


def test_substitute_plane():
    s = registry.build("MoS2")
    s2 = registry.substitute_plane(s, "top", "S", "Se")
    assert s2.num_sites == 3
    assert "Se" in [str(sp) for sp in s2.species]


def test_functionalize():
    s = registry.build("graphene")
    s2 = registry.functionalize(s, "H", coverage=1.0, pattern="chair")
    assert s2.num_sites == 4


def test_resolve_registry():
    s, mp_id, assumptions = registry.resolve_registry(
        Source(kind="registry", value="graphene"), cell="as_is"
    )
    assert s.num_sites == 2
    assert mp_id is None
    assert isinstance(assumptions, list)


def test_quintuple_species():
    from collections import Counter
    s = registry.build("Bi2Te3")
    assert Counter(str(sp) for sp in s.species) == Counter({"Te": 3, "Bi": 2})


def test_bi2o2x_species():
    from collections import Counter
    s = registry.build("Bi2O2Te")
    assert Counter(str(sp) for sp in s.species) == Counter({"Bi": 2, "O": 2, "Te": 1})
