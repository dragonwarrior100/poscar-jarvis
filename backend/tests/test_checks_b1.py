"""Mutation tests for task 12b1: strain (E006/W101), W102, W106."""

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


def test_strain_1_percent_fires_nothing(mono):
    codes = _codes(mono, periodic=[True, True, False],
                   strain_report=[{"component": "A", "max_abs_pct": 1.0}])
    assert "W101" not in codes
    assert "E006" not in codes


def test_strain_3_percent_fires_w101_only(mono):
    codes = _codes(mono, periodic=[True, True, False],
                   strain_report=[{"component": "A", "max_abs_pct": 3.0}])
    assert "W101" in codes
    assert "E006" not in codes


def test_strain_6_percent_fires_both(mono):
    codes = _codes(mono, periodic=[True, True, False],
                   strain_report=[{"component": "A", "max_abs_pct": 6.0}])
    assert "W101" in codes
    assert "E006" in codes


def test_strain_authorized_suppresses_e006(mono):
    codes = _codes(mono, periodic=[True, True, False],
                   strain_report=[{"component": "A", "max_abs_pct": 6.0}],
                   strain_authorized=True)
    assert "W101" in codes
    assert "E006" not in codes


def test_strain_raised_limit_suppresses_e006(mono):
    codes = _codes(mono, periodic=[True, True, False],
                   strain_report=[{"component": "A", "max_abs_pct": 6.0}],
                   max_strain_pct=8.0)
    assert "W101" in codes
    assert "E006" not in codes


def test_w102_skewed_cell_fires(mono):
    skew = Structure(Lattice.from_parameters(3.16, 3.16, mono.lattice.c, 90, 90, 20),
                     mono.species, mono.frac_coords)
    codes = _codes(skew, periodic=[True, True, False])
    assert "W102" in codes


def test_w102_hexagonal_cell_does_not_fire(mono):
    codes = _codes(mono, periodic=[True, True, False])
    assert "W102" not in codes


def test_w106_fires_when_estimated(mono):
    codes = _codes(mono, periodic=[True, True, False], geometry_estimated=True)
    assert "W106" in codes


def test_w106_default_does_not_fire(mono):
    codes = _codes(mono, periodic=[True, True, False])
    assert "W106" not in codes