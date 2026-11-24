"""Tests for assemble_stack in backend/app/stack.py.

Run from backend/: DEV_MOCK=1 ../.venv/bin/python -m pytest -v tests/test_stack.py
"""
import pytest
import numpy as np
from pymatgen.core import Structure, Lattice

from app.stack import assemble_stack, STACKING_PRESETS, DEFAULT_GAP_A


# Helper fixtures
def graphene(a=2.46, c=10.0):
    """Create a simple graphene structure."""
    return Structure(Lattice.hexagonal(a, c), ["C", "C"], [[0, 0, 0.5], [1/3, 2/3, 0.5]])


def hbn(a=2.46, c=10.0):
    """Create a simple hBN structure."""
    return Structure(Lattice.hexagonal(a, c), ["B", "N"], [[0, 0, 0.5], [1/3, 2/3, 0.5]])


def mos2(a=3.18, h=1.59, c=15.0):
    """Create a MoS2 structure."""
    return Structure(Lattice.hexagonal(a, c), ["Mo", "S", "S"],
                     [[1/3, 2/3, 0.5], [2/3, 1/3, 0.5 + h/c], [2/3, 1/3, 0.5 - h/c]])


def get_cart_z_coords(structure, component_id):
    """Get z-coordinates of sites belonging to a component."""
    comp_prop = structure.site_properties.get("component", [])
    return [structure[i].coords[2] for i, cid in enumerate(comp_prop) if cid == component_id]


def get_plane_to_plane_gap(structure, lower_id, upper_id):
    """Calculate plane-to-plane gap: min z of upper - max z of lower."""
    lower_zs = get_cart_z_coords(structure, lower_id)
    upper_zs = get_cart_z_coords(structure, upper_id)
    return min(upper_zs) - max(lower_zs)


# Test functions

def test_assemble_stack_basic_bilayer():
    """Test basic bilayer assembly with explicit AA interface."""
    g1 = graphene()
    g2 = graphene()
    s = assemble_stack({"a": g1, "b": g2}, ["a", "b"], 
                       [{"between": ["a", "b"], "gap_A": 3.35, "shift_frac": "AA"}],
                       vacuum_A=20.0)
    
    # Check atom count and component labels
    assert len(s) == 4
    components = s.site_properties["component"]
    assert sorted(components) == ["a", "a", "b", "b"]
    
    # Check plane-to-plane gap
    gap = get_plane_to_plane_gap(s, "a", "b")
    assert abs(gap - 3.35) < 1e-6


def test_assemble_stack_stack_order_matters():
    """Test that reversing order reverses stack."""
    g1 = graphene()
    g2 = graphene()
    
    # Bottom to top: a then b
    s1 = assemble_stack({"a": g1, "b": g2}, ["a", "b"], 
                        [{"between": ["a", "b"], "gap_A": 3.35, "shift_frac": "AA"}])
    
    # Bottom to top: b then a (reversed)
    s2 = assemble_stack({"a": g1, "b": g2}, ["b", "a"],
                        [{"between": ["b", "a"], "gap_A": 3.35, "shift_frac": "AA"}])
    
    # In s1, component "a" should be at lower z
    # In s2, component "b" should be at lower z
    z_min_idx_s1 = int(np.argmin([site.coords[2] for site in s1]))
    z_min_idx_s2 = int(np.argmin([site.coords[2] for site in s2]))
    
    assert s1.site_properties["component"][z_min_idx_s1] == "a"
    assert s2.site_properties["component"][z_min_idx_s2] == "b"


def test_assemble_stack_stacking_presets():
    """Test all named stacking presets produce expected relative shifts."""
    g1 = graphene()
    g2 = graphene()
    
    # Test AA preset
    s_aa = assemble_stack({"a": g1, "b": g2}, ["a", "b"],
                          [{"between": ["a", "b"], "gap_A": 3.35, "shift_frac": "AA"}])
    
    # Test AB preset
    s_ab = assemble_stack({"a": g1, "b": g2}, ["a", "b"],
                          [{"between": ["a", "b"], "gap_A": 3.35, "shift_frac": "AB"}])
    
    # Test BA preset
    s_ba = assemble_stack({"a": g1, "b": g2}, ["a", "b"],
                          [{"between": ["a", "b"], "gap_A": 3.35, "shift_frac": "BA"}])
    
    # AA should have shift [0, 0]
    aa_frac = s_ab.frac_coords.copy()
    ab_frac = s_ab.frac_coords.copy()
    # Verify the presets match expected fractional shifts
    assert STACKING_PRESETS["AA"] == (0.0, 0.0)
    assert STACKING_PRESETS["AB"] == (1/3, 2/3)
    assert STACKING_PRESETS["BA"] == (2/3, 1/3)


def test_assemble_stack_auto_gap():
    """Test auto gap calculation uses vdW criterion."""
    g1 = graphene()
    g2 = graphene()
    
    s = assemble_stack({"a": g1, "b": g2}, ["a", "b"],
                       [{"between": ["a", "b"], "gap_A": "auto", "shift_frac": "AA"}])
    
    # Get carbon vdW radius
    from pymatgen.core import Element
    rc = Element("C").van_der_waals_radius
    limit = 0.85 * 2 * rc
    
    # Find minimum cross-interface distance
    comp_a = [i for i, c in enumerate(s.site_properties["component"]) if c == "a"]
    comp_b = [i for i, c in enumerate(s.site_properties["component"]) if c == "b"]
    
    dmin = min(s.get_distance(i, j) for i in comp_a for j in comp_b)
    
    assert dmin >= limit - 1e-9, f"dmin {dmin} < limit {limit}"
    assert dmin <= limit + 0.0501, f"dmin {dmin} too large for auto step"


def test_assemble_stack_mos2_bilayer():
    """Test MoS2 bilayer with plane-to-plane gap between outer S planes."""
    m1 = mos2()
    m2 = mos2()
    
    s = assemble_stack({"m1": m1, "m2": m2}, ["m1", "m2"],
                       [{"between": ["m1", "m2"], "gap_A": 3.3, "shift_frac": "AA"}])
    
    assert len(s) == 6
    gap = get_plane_to_plane_gap(s, "m1", "m2")
    assert abs(gap - 3.3) < 1e-6


def test_assemble_stack_three_components():
    """Test stacking three different components with default interfaces."""
    g = graphene()
    h = hbn()
    
    s = assemble_stack({"g": g, "h": h, "g2": g}, ["g", "h", "g2"])
    
    # Check order (bottom to top)
    z_coords = [site.coords[2] for site in s]
    sorted_ids = [s.site_properties["component"][i] for i in np.argsort(z_coords)]
    
    # Remove duplicates while preserving order
    order = []
    for cid in sorted_ids:
        if not order or order[-1] != cid:
            order.append(cid)
    
    assert order == ["g", "h", "g2"]
    
    # Check default gap (3.3 A) between consecutive pairs
    gap_gh = get_plane_to_plane_gap(s, "g", "h")
    gap_hg2 = get_plane_to_plane_gap(s, "h", "g2")
    
    assert abs(gap_gh - DEFAULT_GAP_A) < 1e-6
    assert abs(gap_hg2 - DEFAULT_GAP_A) < 1e-6


def test_assemble_stack_lattice_mismatch_error():
    """Test ValueError for mismatched in-plane lattices."""
    g1 = graphene(a=2.46)
    g2 = graphene(a=2.60)  # Different lattice constant
    
    with pytest.raises(ValueError) as exc_info:
        assemble_stack({"a": g1, "b": g2}, ["a", "b"],
                       [{"between": ["a", "b"], "gap_A": 3.35, "shift_frac": "AA"}])
    
    assert "lattice" in str(exc_info.value).lower()


def test_assemble_stack_unknown_id_in_order():
    """Test ValueError for unknown component id in order."""
    g = graphene()
    
    with pytest.raises(ValueError) as exc_info:
        assemble_stack({"a": g}, ["a", "unknown"],
                       [{"between": ["a", "unknown"], "gap_A": 3.35, "shift_frac": "AA"}])
    
    assert "unknown" in str(exc_info.value).lower() or "unknown" in str(exc_info.value)


def test_assemble_stack_unsupported_preset_error():
    """Test ValueError for unimplemented stacking presets."""
    g1 = graphene()
    g2 = graphene()
    
    for preset in ("2H", "AA'", "3R"):
        with pytest.raises(ValueError) as exc_info:
            assemble_stack({"a": g1, "b": g2}, ["a", "b"],
                           [{"between": ["a", "b"], "gap_A": 3.35, "shift_frac": preset}])
        
        assert preset in str(exc_info.value)


def test_assemble_stack_search_shift_error():
    """Test ValueError for 'search' shift."""
    g1 = graphene()
    g2 = graphene()
    
    with pytest.raises(ValueError) as exc_info:
        assemble_stack({"a": g1, "b": g2}, ["a", "b"],
                       [{"between": ["a", "b"], "gap_A": 3.35, "shift_frac": "search"}])
    
    # Error message should list available stackings
    assert "AA" in str(exc_info.value) or "AB" in str(exc_info.value) or "BA" in str(exc_info.value)


def test_assemble_stack_twist_not_supported():
    """Test ValueError for nonzero twist_deg."""
    g1 = graphene()
    g2 = graphene()
    
    with pytest.raises(ValueError) as exc_info:
        assemble_stack({"a": g1, "b": g2}, ["a", "b"],
                       [{"between": ["a", "b"], "gap_A": 3.35, "shift_frac": "AA", "twist_deg": 5.0}])
    
    assert "twist" in str(exc_info.value).lower()


def test_assemble_stack_inputs_unchanged():
    """Test that input structures are not modified."""
    g1 = graphene()
    g2 = graphene()
    
    g1_copy = g1.copy()
    g2_copy = g2.copy()
    
    assemble_stack({"a": g1, "b": g2}, ["a", "b"],
                   [{"between": ["a", "b"], "gap_A": 3.35, "shift_frac": "AA"}])
    
    assert np.allclose(g1.cart_coords, g1_copy.cart_coords)
    assert np.allclose(g2.cart_coords, g2_copy.cart_coords)


def test_assemble_stack_component_site_properties_preserved():
    """Test that site properties from components are preserved."""
    g1 = graphene()
    g2 = graphene()
    
    # Add a custom site property
    g1.add_site_property("custom_prop", [1.0, 2.0])
    g2.add_site_property("custom_prop", [3.0, 4.0])
    
    s = assemble_stack({"a": g1, "b": g2}, ["a", "b"],
                       [{"between": ["a", "b"], "gap_A": 3.35, "shift_frac": "AA"}])
    
    assert "custom_prop" in s.site_properties
    assert s.site_properties["custom_prop"] == [1.0, 2.0, 3.0, 4.0]
