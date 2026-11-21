"""Additional tests for registry contract coverage.
Covers edge cases for substitute_plane, functionalize, Janus, and graphane.
"""
import pytest
from pymatgen.core import Structure

from app import registry
from app.validate import run_checks


def test_substitute_plane_returns_tuple():
    """substitute_plane must return a tuple of (Structure, list of notes)."""
    s = registry.build("MoS2")
    result = registry.substitute_plane(s, "top", "S", "Se")
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert isinstance(result[0], Structure)
    assert isinstance(result[1], list)


def test_substitute_plane_notes_nonempty_estimated():
    """Notes must be non-empty and mention 'estimated' or 'Vegard'."""
    s = registry.build("MoS2")
    _, notes = registry.substitute_plane(s, "top", "S", "Se")
    assert len(notes) > 0
    combined = " ".join(notes).lower()
    assert "estimat" in combined or "vegard" in combined


def test_substitute_plane_no_mutation():
    """Input structure must not be mutated by substitute_plane."""
    s = registry.build("MoS2")
    original_len = len(s)
    original_composition = s.composition.reduced_formula
    registry.substitute_plane(s, "top", "S", "Se")
    assert len(s) == original_len
    assert s.composition.reduced_formula == original_composition


def test_substitute_plane_missing_element_raises_naming():
    """substitute_plane must raise ValueError naming the missing element."""
    s = registry.build("MoS2")
    with pytest.raises(ValueError) as exc_info:
        registry.substitute_plane(s, "top", "Cl", "Se")
    assert "Cl" in str(exc_info.value)


def test_substitute_plane_unknown_plane_raises():
    """substitute_plane must raise for unknown plane strings."""
    s = registry.build("MoS2")
    with pytest.raises(ValueError):
        registry.substitute_plane(s, "middle", "S", "Se")


def test_substitute_plane_int_out_of_range_raises():
    """substitute_plane must raise for out-of-range integer plane indices."""
    s = registry.build("MoS2")
    for bad in (-1, 3, 99):
        with pytest.raises(ValueError):
            registry.substitute_plane(s, bad, "S", "Se")


def test_functionalize_rejects_zero_coverage():
    """functionalize must reject coverage = 0."""
    g = registry.build("graphene")
    with pytest.raises(ValueError):
        registry.functionalize(g, "H", 0.0, "chair")


def test_functionalize_rejects_above_one():
    """functionalize must reject coverage > 1."""
    g = registry.build("graphene")
    with pytest.raises(ValueError):
        registry.functionalize(g, "H", 1.5, "chair")


def test_functionalize_rejects_negative():
    """functionalize must reject negative coverage."""
    g = registry.build("graphene")
    with pytest.raises(ValueError):
        registry.functionalize(g, "H", -0.1, "chair")


def test_functionalize_no_mutation():
    """Input structure must not be mutated by functionalize."""
    g = registry.build("graphene")
    original_len = len(g)
    registry.functionalize(g, "H", 1.0, "chair")
    assert len(g) == original_len


def test_janus_builds():
    """Janus entries must build and produce 3-atom structures."""
    janus_names = ["MoSSe", "MoSTe", "MoSeTe", "WSSe", "WSTe", "WSeTe"]
    # pymatgen reduced_formula sorting is based on element symbols
    expected = {
        "MoSSe": "MoSeS",  # Mo, Se, S (atomic number order)
        "MoSTe": "TeMoS",  # Te, Mo, S
        "MoSeTe": "TeMoSe",  # Te, Mo, Se
        "WSSe": "WSeS",  # W, Se, S
        "WSTe": "TeWS",  # Te, W, S
        "WSeTe": "TeWSe",  # Te, W, Se
    }
    for name in janus_names:
        s = registry.build(name)
        assert len(s) == 3, f"{name} should have 3 atoms, got {len(s)}"
        assert s.composition.reduced_formula == expected[name], f"{name}: got {s.composition.reduced_formula}, expected {expected[name]}"


def test_graphane_fluorographene_build():
    """Graphane and fluorographene must build with 4 atoms and correct formulas."""
    graphane = registry.build("graphane")
    assert len(graphane) == 4
    assert graphane.composition.reduced_formula == "HC"

    fluorographene = registry.build("fluorographene")
    assert len(fluorographene) == 4
    assert fluorographene.composition.reduced_formula == "CF"


def test_bond_lengths_not_hardcoded():
    """registry.py must not contain hardcoded bond length literals."""
    import pathlib
    src = pathlib.Path(__file__).parent.parent / "app" / "registry.py"
    content = src.read_text()
    assert "1.09" not in content
    assert "1.37" not in content
    assert "1.10" not in content


def test_substitute_plane_top_puts_to_element_on_top():
    """Using plane='top' must place to_element on the highest z plane."""
    s = registry.build("MoS2")
    out, _ = registry.substitute_plane(s, "top", "S", "Se")
    z_coords = [site.coords[2] for site in out]
    se_sites = [site for site in out if site.specie.symbol == "Se"]
    # Se should be on the top (highest z)
    assert len(se_sites) == 1
    se_z = se_sites[0].coords[2]
    other_z = [site.coords[2] for site in out if site.specie.symbol != "Se"]
    assert se_z > max(other_z)
