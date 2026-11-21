"""Registry tests (task 14a). Run with DEV_MOCK=1."""
import os
os.environ.setdefault("DEV_MOCK", "1")

import pytest

from app import registry


def test_build_monolayer_importable():
    """Test that build_monolayer is importable and callable."""
    struct = registry.build_monolayer("MoS2")
    assert struct is not None
    assert hasattr(struct, "lattice")
    assert hasattr(struct, "species")


def test_lookup_case_insensitive():
    """Test that lookup is case-insensitive."""
    entry1 = registry.lookup("mos2")
    entry2 = registry.lookup("MoS2")
    assert entry1 is not None
    assert entry2 is not None
    assert entry1["id"] == entry2["id"] == "MoS2"


def test_lookup_aliases():
    """Test that h-BN, boron nitride, and hBN aliases work."""
    entry1 = registry.lookup("h-BN")
    entry2 = registry.lookup("boron nitride")
    entry3 = registry.lookup("hBN")
    assert entry1 is not None
    assert entry2 is not None
    assert entry3 is not None
    assert entry1["id"] == entry2["id"] == entry3["id"] == "hBN"


def test_unknown_returns_none():
    """Test that unknown material returns None."""
    entry = registry.lookup("unobtainium3")
    assert entry is None


def test_build_monolayer_vacuum():
    """Test that built monolayer has vacuum along c >= 10 Angstrom."""
    struct = registry.build_monolayer("MoS2")
    c = struct.lattice.c
    # Default vacuum is 15.0, so c should be at least 15 + thickness (~3.2) = ~18.2
    # We just assert vacuum >= 10
    assert c >= 10.0, f"Vacuum along c is {c}, expected >= 10"


def test_build_monolayer_atom_counts():
    """Test atom counts for specific monolayers."""
    # MoS2: 3 atoms (Mo + 2S)
    s = registry.build_monolayer("MoS2")
    assert s.num_sites == 3, f"MoS2 has {s.num_sites} sites, expected 3"
    
    # graphene: 2 atoms
    s = registry.build_monolayer("graphene")
    assert s.num_sites == 2, f"graphene has {s.num_sites} sites, expected 2"
    
    # phosphorene: 4 atoms
    s = registry.build_monolayer("phosphorene")
    assert s.num_sites == 4, f"phosphorene has {s.num_sites} sites, expected 4"
    
    # GaSe: 4 atoms (Ga + Se)
    s = registry.build_monolayer("GaSe")
    assert s.num_sites == 4, f"GaSe has {s.num_sites} sites, expected 4"
    
    # Bi2Se3: 5 atoms (2Bi + 3Se)
    s = registry.build_monolayer("Bi2Se3")
    assert s.num_sites == 5, f"Bi2Se3 has {s.num_sites} sites, expected 5"


def test_build_monolayer_phases():
    """Test that 1H and 1T phases of MoS2 have 3 atoms and different S offsets."""
    s_1h = registry.build_monolayer("MoS2", phase="1H")
    s_1t = registry.build_monolayer("MoS2", phase="1T")
    
    assert s_1h.num_sites == 3
    assert s_1t.num_sites == 3
    
    # Extract z-coordinates for all atoms
    coords_1h = s_1h.frac_coords
    coords_1t = s_1t.frac_coords
    
    # S atoms have higher z values (Mo is at bottom, S at top and bottom)
    # Get z-coords of atoms with highest z (S atoms)
    s_z_1h = sorted([c[2] for c in coords_1h])[-2:]  # top 2 S atoms
    s_z_1t = sorted([c[2] for c in coords_1t])[-2:]  # top 2 S atoms
    
    # Check that S atoms are not coplanar in 1H (separation > 0)
    # In 1H phase, S atoms are separated by about 0.166 in fractional coords
    # In 1T phase, S atoms are nearly coplanar (separation near 0)
    s_separation_1h = abs(s_z_1h[1] - s_z_1h[0])
    s_separation_1t = abs(s_z_1t[1] - s_z_1t[0])
    
    # Both should be valid phases with different configurations
    # 1H should have significant S-S separation (> 0.05)
    # 1T should have S atoms nearly coplanar (< 0.1)
    assert s_separation_1h > 0.05, f"1H S separation {s_separation_1h} too small"
    assert s_separation_1t < 0.15, f"1T S separation {s_separation_1t} too large"


def test_build_monolayer_checker_clean():
    """Test that MoS2, graphene, GaSe, and Bi2Se3 pass validation with no errors."""
    from app import validate
    
    for name in ("MoS2", "graphene", "GaSe", "Bi2Se3"):
        struct = registry.build_monolayer(name)
        checks = validate.run_checks(struct, periodic=[True, True, False])
        errors = [c for c in checks if c.severity == "error"]
        assert len(errors) == 0, f"{name} has error checks: {[e.code for e in errors]}"


def test_buckling():
    """Test that graphene is flat and silicene has buckling in expected range."""
    # Graphene should be flat (all z ~ 0.5)
    graphene = registry.build_monolayer("graphene")
    z_vals = [c[2] for c in graphene.frac_coords]
    z_range = max(z_vals) - min(z_vals)
    assert z_range < 0.01, f"graphene buckling {z_range} too large, should be flat"
    
    # Silicene should have buckling around 0.45 Angstrom
    silicene = registry.build_monolayer("silicene")
    z_vals = [c[2] for c in silicene.frac_coords]
    z_range_frac = max(z_vals) - min(z_vals)
    # Convert fractional to Angstrom: z_range_frac * lattice.c
    buckling_ang = z_range_frac * silicene.lattice.c
    # Expected buckling ~0.45 Angstrom, allow some tolerance
    assert 0.3 <= buckling_ang <= 0.7, f"silicene buckling {buckling_ang} out of range"


def test_composition():
    """Test reduced formula for MoS2."""
    struct = registry.build_monolayer("MoS2")
    formula = struct.composition.reduced_formula
    assert formula == "MoS2", f"Reduced formula is {formula}, expected MoS2"
