"""Mutation tests for task 12b3: W104, W105."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pymatgen.core import Lattice, Structure

from app import geom
from app.validate import run_checks

FIXTURES = Path(__file__).parent / "fixtures"


def load(name):
    path = FIXTURES / f"geom_{name}.json"
    return Structure.from_dict(json.loads(path.read_text()))


def with_vacuum(s, vac):
    m = s.lattice.matrix.copy()
    zs = [site.coords[2] for site in s]
    zmin, zmax = min(zs), max(zs)
    h = (zmax - zmin) + vac
    m[2] = [0.0, 0.0, h]
    frac = s.frac_coords.copy()
    for i, site in enumerate(s):
        frac[i][2] = (site.coords[2] - zmin + vac / 2.0) / h
    return Structure(Lattice(m), s.species, frac)


def bilayer_with_gap(plane_gap):
    r = geom.extract_layers(load("mos2_bulk"), n=2, vacuum=20.0)
    t = r.structure if hasattr(r, "structure") else r
    t = t.copy()
    order = sorted(range(len(t)), key=lambda i: t[i].coords[2])
    half = len(order) // 2
    lower, upper = order[:half], order[half:]
    cur = t[upper[0]].coords[2] - t[lower[-1]].coords[2]
    t.translate_sites(upper, [0.0, 0.0, plane_gap - cur], frac_coords=False, to_unit_cell=False)
    return t


def o2_box(bond=1.21, box=15.0):
    return Structure(Lattice.cubic(box), ["O", "O"],
                     [[0.5, 0.5, 0.5 - bond / 2 / box],
                      [0.5, 0.5, 0.5 + bond / 2 / box]])


def _codes(structure, **kw):
    return [c.code for c in run_checks(structure, **kw)]


def test_w104_natural_gap_does_not_fire():
    bs = bilayer_with_gap(3.0)
    assert "W104" not in _codes(bs, periodic=[True, True, False])


def test_w104_small_gap_fires():
    bs = bilayer_with_gap(1.5)
    assert "W104" in _codes(bs, periodic=[True, True, False])


def test_w104_large_gap_fires():
    bs = bilayer_with_gap(6.0)
    assert "W104" in _codes(bs, periodic=[True, True, False])


def test_w105_reference_bond_no_fire():
    o2 = o2_box(1.21)
    assert "W105" not in _codes(o2, periodic=[False, False, False],
                                 molecule_reference={"O-O": 1.21})


def test_w105_small_deviation_no_fire():
    o2 = o2_box(1.22)
    assert "W105" not in _codes(o2, periodic=[False, False, False],
                                 molecule_reference={"O-O": 1.21})


def test_w105_large_deviation_fires():
    o2 = o2_box(1.30)
    assert "W105" in _codes(o2, periodic=[False, False, False],
                             molecule_reference={"O-O": 1.21})