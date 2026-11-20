"""Mutation tests for task 12b2: W103, E002 polar limit, W107, I201."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pymatgen.core import Lattice, Structure

from app.validate import run_checks

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def mono() -> Structure:
    path = FIXTURES / "geom_mos2_monolayer.json"
    return Structure.from_dict(json.loads(path.read_text()))


def _codes(structure, **kw):
    return [c.code for c in run_checks(structure, **kw)]


def _messages(structure, code, **kw):
    return [c.message for c in run_checks(structure, **kw) if c.code == code]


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


def janus(s):
    s = s.copy()
    sidx = [i for i, x in enumerate(s) if x.specie.symbol == "S"]
    low = min(sidx, key=lambda i: s[i].coords[2])
    s.replace(low, "Se")
    return s


def h_on_top(s, height=1.4):
    s = s.copy()
    top = max(range(len(s)), key=lambda i: s[i].coords[2])
    s.append("H", s[top].coords + [0.0, 0.0, height], coords_are_cartesian=True)
    return s


def o2_box(bond=1.21, box=15.0):
    return Structure(Lattice.cubic(box), ["O", "O"],
                     [[0.5, 0.5, 0.5 - bond / 2 / box],
                      [0.5, 0.5, 0.5 + bond / 2 / box]])


def test_w103_plain_does_not_fire(mono):
    s = with_vacuum(mono, 20.0)
    assert "W103" not in _codes(s, periodic=[True, True, False])


def test_w103_janus_fires(mono):
    s = janus(with_vacuum(mono, 20.0))
    codes = _codes(s, periodic=[True, True, False])
    assert "W103" in codes
    text = " ".join(_messages(s, "W103", periodic=[True, True, False]))
    assert "LDIPOL" in text and "IDIPOL" in text


def test_w103_h_on_top_fires(mono):
    s = h_on_top(with_vacuum(mono, 20.0))
    assert "W103" in _codes(s, periodic=[True, True, False])


def test_w103_bulk_does_not_fire():
    bulk = Structure.from_dict(json.loads((FIXTURES / "geom_mos2_bulk.json").read_text()))
    assert "W103" not in _codes(bulk, periodic=[True, True, True])


def test_e002_polar_12A_fires(mono):
    s = with_vacuum(janus(mono), 12.0)
    assert "E002" in _codes(s, periodic=[True, True, False])


def test_e002_plain_12A_does_not_fire(mono):
    s = with_vacuum(mono, 12.0)
    assert "E002" not in _codes(s, periodic=[True, True, False])


def test_w107_o2_fires():
    o2 = o2_box()
    assert "W107" in _codes(o2, periodic=[False, False, False])


def test_w107_plain_does_not_fire(mono):
    s = with_vacuum(mono, 20.0)
    assert "W107" not in _codes(s, periodic=[True, True, False])


def test_w107_fe_fires(mono):
    s = with_vacuum(mono, 20.0).copy()
    idx = [i for i, x in enumerate(s) if x.specie.symbol == "Mo"][0]
    s.replace(idx, "Fe")
    assert "W107" in _codes(s, periodic=[True, True, False])


def test_i201_monolayer_mentions_kpoint(mono):
    s = with_vacuum(mono, 20.0)
    text = " ".join(_messages(s, "I201", periodic=[True, True, False])).lower()
    assert "k-point" in text or "kpoint" in text


def test_i201_o2_mentions_ispin_magmom():
    o2 = o2_box()
    text = " ".join(_messages(o2, "I201", periodic=[False, False, False]))
    assert "ISPIN" in text and "MAGMOM" in text