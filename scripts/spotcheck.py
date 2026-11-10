#!/usr/bin/env python3
"""Spot-check script for builder operations."""

import sys
import os

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

# Set mock mode before importing app
os.environ["DEV_MOCK"] = "1"

from app.builder import build
from app.intent import (
    Source,
    Intent,
    SupercellOp,
    VacancyOp,
    SlabOp,
)


def min_distance(structure):
    """Compute minimum interatomic distance from distance matrix (off-diagonal)."""
    dist_mat = structure.distance_matrix
    n = len(structure)
    min_dist = float("inf")
    for i in range(n):
        for j in range(n):
            if i != j and dist_mat[i, j] < min_dist:
                min_dist = dist_mat[i, j]
    return min_dist


def fmt(val, decimals=3):
    return f"{val:.{decimals}f}"


def print_case(name, result):
    s = result.structure
    lat = s.lattice
    min_d = min_distance(s)
    
    # Check if this is a slab case by looking for SlabOp in intent
    is_slab = False
    slab_thickness = None
    vacuum_thickness = None
    
    for case_name, intent in cases:
        if case_name == name:
            for op in intent.operations:
                if op.op == "slab":
                    is_slab = True
                    # Slab thickness = max_z - min_z of atomic Cartesian z
                    coords = s.cart_coords
                    z_coords = coords[:, 2]
                    slab_thickness = float(max(z_coords) - min(z_coords))
                    # Vacuum thickness = lattice.c - slab_thickness
                    vacuum_thickness = float(lat.c) - slab_thickness
                    break
            break
    
    # Basic info
    parts = [
        f"{name}:",
        f"{s.composition.reduced_formula}",
        f"({s.num_sites} atoms)",
        f"a={fmt(lat.a)}",
        f"b={fmt(lat.b)}",
        f"c={fmt(lat.c)}",
        f"alpha={fmt(lat.alpha)}",
        f"beta={fmt(lat.beta)}",
        f"gamma={fmt(lat.gamma)}",
        f"min_dist={fmt(min_d)}"
    ]
    
    # Add slab-specific info if applicable
    if is_slab:
        parts.append(f"slab_thick={fmt(slab_thickness)}")
        parts.append(f"vacuum_thick={fmt(vacuum_thickness)}")
    
    print(" ".join(parts))


# Cases
cases = []

# 1. rocksalt NaCl conventional
cases.append(
    (
        "rocksalt NaCl conventional",
        Intent(
            source=Source(
                kind="prototype",
                value="rocksalt",  # will be normalized
                polymorph_hint=None,
                spacegroup=None,
                elements_for_prototype={"A": "Na", "B": "Cl"},
                lattice_constant_ang=None,
                selection="ground_state",
            ),
            cell="conventional",
            operations=[],
            output={"selective_dynamics": "none", "fix_fraction": None, "coords": "direct", "comment": ""},
            assumptions=[],
            clarifying_question=None,
            confidence=1.0,
        ),
    )
)

# 2. rocksalt NaCl primitive
cases.append(
    (
        "rocksalt NaCl primitive",
        Intent(
            source=Source(
                kind="prototype",
                value="rocksalt",  # will be normalized
                polymorph_hint=None,
                spacegroup=None,
                elements_for_prototype={"A": "Na", "B": "Cl"},
                lattice_constant_ang=None,
                selection="ground_state",
            ),
            cell="primitive",
            operations=[],
            output={"selective_dynamics": "none", "fix_fraction": None, "coords": "direct", "comment": ""},
            assumptions=[],
            clarifying_question=None,
            confidence=1.0,
        ),
    )
)

# 3. diamond Si conventional
cases.append(
    (
        "diamond Si conventional",
        Intent(
            source=Source(
                kind="prototype",
                value="diamond",  # will be normalized
                polymorph_hint=None,
                spacegroup=None,
                elements_for_prototype={"A": "Si"},
                lattice_constant_ang=None,
                selection="ground_state",
            ),
            cell="conventional",
            operations=[],
            output={"selective_dynamics": "none", "fix_fraction": None, "coords": "direct", "comment": ""},
            assumptions=[],
            clarifying_question=None,
            confidence=1.0,
        ),
    )
)

# 4. anatase TiO2 conventional
cases.append(
    (
        "anatase TiO2 conventional",
        Intent(
            source=Source(
                kind="formula",
                value="TiO2",
                polymorph_hint="anatase",
                spacegroup=None,
                elements_for_prototype=None,
                lattice_constant_ang=None,
                selection="ground_state",
            ),
            cell="conventional",
            operations=[],
            output={"selective_dynamics": "none", "fix_fraction": None, "coords": "direct", "comment": ""},
            assumptions=[],
            clarifying_question=None,
            confidence=1.0,
        ),
    )
)

# 5. anatase TiO2 3x3x1 supercell + 1 O vacancy

# 5. anatase TiO2 3x3x1 supercell + 1 O vacancy
cases.append(
    (
        "anatase TiO2 3x3x1 + O vacancy",
        Intent(
            source=Source(
                kind="formula",
                value="TiO2",
                polymorph_hint="anatase",
                spacegroup=None,
                elements_for_prototype=None,
                lattice_constant_ang=None,
                selection="ground_state",
            ),
            cell="conventional",
            operations=[
                SupercellOp(op="supercell", scaling=[3, 3, 1]),
                VacancyOp(op="vacancy", element="O", count=1),
            ],
            output={"selective_dynamics": "none", "fix_fraction": None, "coords": "direct", "comment": ""},
            assumptions=[],
            clarifying_question=None,
            confidence=1.0,
        ),
    )
)

# 6. graphene monolayer, cell as_is
cases.append(
    (
        "graphene monolayer",
        Intent(
            source=Source(
                kind="formula",
                value="graphene",
                polymorph_hint=None,
                spacegroup=None,
                elements_for_prototype=None,
                lattice_constant_ang=None,
                selection="ground_state",
            ),
            cell="as_is",
            operations=[],
            output={"selective_dynamics": "none", "fix_fraction": None, "coords": "direct", "comment": ""},
            assumptions=[],
            clarifying_question=None,
            confidence=1.0,
        ),
    )
)

# 7. MoS2 monolayer, cell as_is
cases.append(
    (
        "MoS2 monolayer",
        Intent(
            source=Source(
                kind="formula",
                value="MoS2 monolayer",
                polymorph_hint=None,
                spacegroup=None,
                elements_for_prototype=None,
                lattice_constant_ang=None,
                selection="ground_state",
            ),
            cell="as_is",
            operations=[],
            output={"selective_dynamics": "none", "fix_fraction": None, "coords": "direct", "comment": ""},
            assumptions=[],
            clarifying_question=None,
            confidence=1.0,
        ),
    )
)

# 8. rocksalt NaCl (001) slab, 15 Å vacuum
# 8. rocksalt NaCl (001) slab, 15 Å vacuum
cases.append(
    (
        "rocksalt NaCl (001) slab",
        Intent(
            source=Source(
                kind="prototype",
                value="rocksalt",  # will be normalized
                polymorph_hint=None,
                spacegroup=None,
                elements_for_prototype={"A": "Na", "B": "Cl"},
                lattice_constant_ang=None,
                selection="ground_state",
            ),
            cell="conventional",
            operations=[
                SlabOp(
                    op="slab",
                    miller=[0, 0, 1],
                    min_thickness_ang=12,
                    vacuum_ang=15,
                    symmetric=True,
                    termination_hint=None,
                )
            ],
            output={"selective_dynamics": "none", "fix_fraction": None, "coords": "direct", "comment": ""},
            assumptions=[],
            clarifying_question=None,
            confidence=1.0,
        ),
    )
)

# Prototype regression cases
# 9. SrTiO3 (perovskite A Sr B Ti X O) conventional
cases.append(
    (
        "perovskite SrTiO3 conventional",
        Intent(
            source=Source(
                kind="prototype",
                value="perovskite",
                polymorph_hint=None,
                spacegroup=None,
                elements_for_prototype={"A": "Sr", "B": "Ti", "X": "O"},
                lattice_constant_ang=None,
                selection="ground_state",
            ),
            cell="conventional",
            operations=[],
            output={"selective_dynamics": "none", "fix_fraction": None, "coords": "direct", "comment": ""},
            assumptions=[],
            clarifying_question=None,
            confidence=1.0,
        ),
    )
)

# 10. ZnO (wurtzite A Zn B O) conventional
cases.append(
    (
        "wurtzite ZnO conventional",
        Intent(
            source=Source(
                kind="prototype",
                value="wurtzite",
                polymorph_hint=None,
                spacegroup=None,
                elements_for_prototype={"A": "Zn", "B": "O"},
                lattice_constant_ang=None,
                selection="ground_state",
            ),
            cell="conventional",
            operations=[],
            output={"selective_dynamics": "none", "fix_fraction": None, "coords": "direct", "comment": ""},
            assumptions=[],
            clarifying_question=None,
            confidence=1.0,
        ),
    )
)

# 11. CaF2 (fluorite A Ca X F) conventional
cases.append(
    (
        "fluorite CaF2 conventional",
        Intent(
            source=Source(
                kind="prototype",
                value="fluorite",
                polymorph_hint=None,
                spacegroup=None,
                elements_for_prototype={"A": "Ca", "X": "F"},
                lattice_constant_ang=None,
                selection="ground_state",
            ),
            cell="conventional",
            operations=[],
            output={"selective_dynamics": "none", "fix_fraction": None, "coords": "direct", "comment": ""},
            assumptions=[],
            clarifying_question=None,
            confidence=1.0,
        ),
    )
)

# 12. rutile TiO2 (rutile A Ti X O) conventional
cases.append(
    (
        "rutile TiO2 conventional",
        Intent(
            source=Source(
                kind="prototype",
                value="rutile",
                polymorph_hint=None,
                spacegroup=None,
                elements_for_prototype={"A": "Ti", "X": "O"},
                lattice_constant_ang=None,
                selection="ground_state",
            ),
            cell="conventional",
            operations=[],
            output={"selective_dynamics": "none", "fix_fraction": None, "coords": "direct", "comment": ""},
            assumptions=[],
            clarifying_question=None,
            confidence=1.0,
        ),
    )
)

# 13. MgAl2O4 (spinel A Mg B Al X O) conventional
cases.append(
    (
        "spinel MgAl2O4 conventional",
        Intent(
            source=Source(
                kind="prototype",
                value="spinel",
                polymorph_hint=None,
                spacegroup=None,
                elements_for_prototype={"A": "Mg", "B": "Al", "X": "O"},
                lattice_constant_ang=None,
                selection="ground_state",
            ),
            cell="conventional",
            operations=[],
            output={"selective_dynamics": "none", "fix_fraction": None, "coords": "direct", "comment": ""},
            assumptions=[],
            clarifying_question=None,
            confidence=1.0,
        ),
    )
)

# 14. GaAs (zincblende A Ga B As) conventional
cases.append(
    (
        "zincblende GaAs conventional",
        Intent(
            source=Source(
                kind="prototype",
                value="zincblende",
                polymorph_hint=None,
                spacegroup=None,
                elements_for_prototype={"A": "Ga", "B": "As"},
                lattice_constant_ang=None,
                selection="ground_state",
            ),
            cell="conventional",
            operations=[],
            output={"selective_dynamics": "none", "fix_fraction": None, "coords": "direct", "comment": ""},
            assumptions=[],
            clarifying_question=None,
            confidence=1.0,
        ),
    )
)

# 15. CsCl (cscl A Cs B Cl) conventional
cases.append(
    (
        "cscl CsCl conventional",
        Intent(
            source=Source(
                kind="prototype",
                value="cscl",
                polymorph_hint=None,
                spacegroup=None,
                elements_for_prototype={"A": "Cs", "B": "Cl"},
                lattice_constant_ang=None,
                selection="ground_state",
            ),
            cell="conventional",
            operations=[],
            output={"selective_dynamics": "none", "fix_fraction": None, "coords": "direct", "comment": ""},
            assumptions=[],
            clarifying_question=None,
            confidence=1.0,
        ),
    )
)

# 16. Mg (hcp A Mg) conventional
cases.append(
    (
        "hcp Mg conventional",
        Intent(
            source=Source(
                kind="prototype",
                value="hcp",
                polymorph_hint=None,
                spacegroup=None,
                elements_for_prototype={"A": "Mg"},
                lattice_constant_ang=None,
                selection="ground_state",
            ),
            cell="conventional",
            operations=[],
            output={"selective_dynamics": "none", "fix_fraction": None, "coords": "direct", "comment": ""},
            assumptions=[],
            clarifying_question=None,
            confidence=1.0,
        ),
    )
)

print("=" * 80)
print("POSCAR-JARVIS SPOTCHECK")
print("=" * 80)
print()

for name, intent in cases:
    result = build(intent)
    print_case(name, result)

print()
print("=" * 80)
