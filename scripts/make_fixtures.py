#!/usr/bin/env python
"""Build the geometry test fixtures (task 10, SPEC_STRUCTURES_V2 section 3).

Every structure is built from spacegroup + Wyckoff-like basis with
``Structure.from_spacegroup`` — deterministic, no network, no Materials
Project. The task pins the expected atom counts; if a count differs the
*setting* is wrong, never the expectation, so the script refuses to write
mismatched fixtures.

Run from the repository root (or anywhere; paths are resolved from this
file's location):

    ../.venv/bin/python scripts/make_fixtures.py

Writes pymatgen JSON structures to ``backend/tests/fixtures/``:

* ``geom_mos2_bulk.json``     2H-MoS2, P6_3/mmc, a=3.16 c=12.29 (6 atoms)
* ``geom_graphite.json``      graphite, P6_3/mmc, a=2.464 c=6.711 (4 atoms)
* ``geom_bi2se3.json``        Bi2Se3, R-3m hexagonal, a=4.138 c=28.64 (15 atoms)
* ``geom_black_p.json``       black phosphorus, Cmce, a=3.3136 b=10.478
                              c=4.3763 (8 atoms; layers stack along b)
* ``geom_mos2_monolayer.json`` 1H-MoS2 monolayer in a 30 A cell along c
                               (3 atoms; S-Mo-S vertical span 3.172 A)
"""

from __future__ import annotations

import sys
from pathlib import Path

from pymatgen.core import Lattice, Structure

#: Repository root (parent of this script's directory).
ROOT = Path(__file__).resolve().parent.parent

#: Fixture destination directory.
FIXTURES = ROOT / "backend" / "tests" / "fixtures"

#: (filename, structure, expected site count) — the counts come from the task.
EXPECTED: list[tuple[str, Structure, int]] = []


def mos2_bulk() -> Structure:
    """2H-MoS2: P6_3/mmc, a=3.16, c=12.29, Mo 2c, S 4f (z=0.621)."""
    return Structure.from_spacegroup(
        "P6_3/mmc",
        Lattice.hexagonal(3.16, 12.29),
        ["Mo", "S"],
        [[1 / 3, 2 / 3, 0.25], [1 / 3, 2 / 3, 0.621]],
    )


def graphite() -> Structure:
    """Graphite AB stacking: P6_3/mmc, a=2.464, c=6.711, C 2b + 2c."""
    return Structure.from_spacegroup(
        "P6_3/mmc",
        Lattice.hexagonal(2.464, 6.711),
        ["C", "C"],
        [[0, 0, 0.25], [1 / 3, 2 / 3, 0.25]],
    )


def bi2se3() -> Structure:
    """Bi2Se3, R-3m hexagonal setting: a=4.138, c=28.64."""
    return Structure.from_spacegroup(
        "R-3m",
        Lattice.hexagonal(4.138, 28.64),
        ["Bi", "Se", "Se"],
        [[0, 0, 0.4008], [0, 0, 0.0], [0, 0, 0.2117]],
    )


def black_p() -> Structure:
    """Black phosphorus, Cmce: layers stack along b, not c."""
    return Structure.from_spacegroup(
        "Cmce",
        Lattice.orthorhombic(3.3136, 10.478, 4.3763),
        ["P"],
        [[0, 0.1017, 0.0806]],
    )


def mos2_monolayer() -> Structure:
    """1H-MoS2 monolayer, hand-built: hexagonal a=3.16, c=30 A.

    Coordinates are the *true* 1H positions — one layer extracted from the
    2H cell above: Mo at (1/3, 2/3), S at (2/3, 1/3) with a 1.5855 A
    vertical offset from the Mo plane (Mo-S bond 2.42 A, in-plane offset
    a/sqrt(3) = 1.83 A). S planes sit at Mo_z +- 1.5855 A, so the layer
    thickness is 3.171 A and the empty gap along c is 30 - 3.171 = 26.829 A.
    """
    c = 30.0
    s_mo_dz = 1.5855
    return Structure(
        Lattice.hexagonal(3.16, c),
        ["Mo", "S", "S"],
        [
            [1 / 3, 2 / 3, 0.5],
            [2 / 3, 1 / 3, 0.5 - s_mo_dz / c],
            [2 / 3, 1 / 3, 0.5 + s_mo_dz / c],
        ],
    )


def main() -> int:
    structures = [
        ("geom_mos2_bulk.json", mos2_bulk(), 6),
        ("geom_graphite.json", graphite(), 4),
        ("geom_bi2se3.json", bi2se3(), 15),
        ("geom_black_p.json", black_p(), 8),
        ("geom_mos2_monolayer.json", mos2_monolayer(), 3),
    ]
    failures = []
    for name, structure, expected in structures:
        if structure.num_sites != expected:
            failures.append(
                f"{name}: {structure.num_sites} sites, expected {expected} "
                "(fix the crystallographic setting, not the expectation)"
            )
            continue
        target = FIXTURES / name
        target.parent.mkdir(parents=True, exist_ok=True)
        structure.to(filename=str(target))
        print(
            f"wrote {target.relative_to(ROOT)}: "
            f"{structure.composition.reduced_formula}, "
            f"{structure.num_sites} sites, "
            f"abc={tuple(round(x, 4) for x in structure.lattice.abc)}"
        )
    for failure in failures:
        print(f"ERROR: {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
