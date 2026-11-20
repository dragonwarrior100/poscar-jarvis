"""Extra tests for the W107 magnetic-metal hint (task follow-up): V.

The mos2_monolayer fixture is transformed into a VSe2 monolayer
(replace Mo with V, S with Se, add vacuum) to assert that V —
recently added to _COMMONLY_MAGNETIC_3D_METALS — fires W107.
Existing tests in test_checks_b2.py / test_checks.py are untouched.
"""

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


def _replace_all(s, from_symbol, to_symbol):
    """Replace every ``from_symbol`` site with ``to_symbol`` (in place)."""
    for i, x in enumerate(s):
        if x.specie.symbol == from_symbol:
            s.replace(i, to_symbol)
    return s


def vse2_monolayer(mono, vac=20.0):
    """MoS2 monolayer fixture turned into a VSe2 monolayer."""
    s = mono.copy()
    _replace_all(s, "Mo", "V")
    _replace_all(s, "S", "Se")
    return with_vacuum(s, vac)


def test_w107_vse2_fires(mono):
    s = vse2_monolayer(mono)
    assert "W107" in _codes(s, periodic=[True, True, False])


def test_w107_vse2_warning_message_mentions_v(mono):
    s = vse2_monolayer(mono)
    w107 = [
        c for c in run_checks(s, periodic=[True, True, False])
        if c.code == "W107"
    ]
    assert len(w107) == 1
    check = w107[0]
    assert check.severity == "warning"
    assert "magnetic metal(s) present" in check.message
    assert "V" in check.message


def test_w107_mose2_control_does_not_fire(mono):
    """Se alone is not magnetic: MoSe2 must stay quiet (V is the trigger)."""
    s = mono.copy()
    _replace_all(s, "S", "Se")
    s = with_vacuum(s, 20.0)
    assert "W107" not in _codes(s, periodic=[True, True, False])
