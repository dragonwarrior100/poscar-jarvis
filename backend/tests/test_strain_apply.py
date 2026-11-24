"""Tests for applying strain and supercells to Structures (task 16d1)."""

from __future__ import annotations

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from app.strain import (
    applied_by,
    choose_target,
    strain_report,
    strain_to_target,
    supercell_inplane,
    user_strain_matrix,
)

close = lambda a, b, tol=1e-6: abs(a - b) <= tol


def inplane(s: Structure) -> np.ndarray:
    return s.lattice.matrix[:2, :2].T


def graphene(a: float = 2.46) -> Structure:
    return Structure(
        Lattice.hexagonal(a, 10.0), ["C", "C"], [[0, 0, 0.5], [1 / 3, 2 / 3, 0.5]]
    )


def mos2(a: float = 3.18, h: float = 1.59, c: float = 15.0) -> Structure:
    return Structure(
        Lattice.hexagonal(a, c),
        ["Mo", "S", "S"],
        [[1 / 3, 2 / 3, 0.5], [2 / 3, 1 / 3, 0.5 + h / c], [2 / 3, 1 / 3, 0.5 - h / c]],
    )


def rot(deg: float) -> np.ndarray:
    r = np.radians(deg)
    return np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])


def min_dist(s: Structure) -> float:
    d = s.distance_matrix + np.eye(len(s)) * 99
    return float(d.min())


# ---- supercell_inplane


def test_supercell_counts_and_lattice():
    g = graphene()
    L = inplane(g)
    s2 = supercell_inplane(g, np.array([[2, 0], [0, 2]]))
    assert len(s2) == 4 * len(g)
    assert np.allclose(inplane(s2), L @ np.array([[2, 0], [0, 2]]), atol=1e-8)
    assert min_dist(s2) > 1.3  # no duplicated atoms


def test_supercell_off_diagonal():
    g = graphene()
    L = inplane(g)
    M = np.array([[1, 1], [0, 2]])
    sr = supercell_inplane(g, M)
    assert len(sr) == 4
    assert np.allclose(inplane(sr), L @ M, atol=1e-8)
    # [[1,1],[0,2]] on hexagonal a=2.46 gives the 2.46 x 4.26 rectangle
    assert close(sr.lattice.a, 2.46, 1e-8)
    assert close(sr.lattice.b, 2.46 * np.sqrt(3), 1e-6)
    assert close(sr.lattice.gamma, 90.0, 1e-6)
    assert min_dist(sr) > 1.3


def test_supercell_keeps_z_c_and_input():
    g = graphene()
    before = g.cart_coords.copy()
    s2 = supercell_inplane(g, np.array([[2, 0], [0, 2]]))
    zs0 = sorted(round(x.coords[2], 6) for x in g)
    assert sorted(round(x.coords[2], 6) for x in s2) == zs0 * 4
    assert close(s2.lattice.c, g.lattice.c, 1e-9)
    assert np.allclose(g.cart_coords, before)  # input unmodified


def test_supercell_mos2_composition():
    smz = supercell_inplane(mos2(), np.array([[3, 0], [0, 3]]))
    assert len(smz) == 27
    assert smz.composition.reduced_formula == "MoS2"


# ---- strain_to_target


def test_strain_to_target_basics():
    m = mos2()
    before = m.cart_coords.copy()
    Lm = inplane(m)
    T = 1.02 * Lm
    out, rep = strain_to_target(m, T)
    assert np.allclose(inplane(out), T, atol=1e-8)
    assert np.allclose(out.frac_coords, m.frac_coords, atol=1e-10)
    assert np.allclose([x.coords[2] for x in out], [x.coords[2] for x in m], atol=1e-9)
    assert close(out.lattice.c, m.lattice.c, 1e-9)
    assert np.allclose(m.cart_coords, before)  # input unmodified
    assert close(rep["principal_pct"][0], 2.0, 1e-6)
    assert close(rep["principal_pct"][1], 2.0, 1e-6)
    # the report is recomputed from the FINAL structure, not copied
    recomputed = strain_report(Lm, inplane(out))["principal_pct"]
    assert np.allclose(rep["principal_pct"], recomputed, atol=1e-9)


def test_strain_to_target_anisotropic():
    m = mos2()
    Lm = inplane(m)
    T2 = np.array([[1.03, 0.0], [0.0, 0.99]]) @ Lm
    _out2, rep2 = strain_to_target(m, T2)
    assert close(rep2["principal_pct"][0], 3.0, 1e-6)
    assert close(rep2["principal_pct"][1], -1.0, 1e-6)


def test_strain_to_target_rejects_rotation():
    m = mos2()
    Lm = inplane(m)
    with pytest.raises(ValueError, match="(?i)rotation"):
        strain_to_target(m, rot(5.0) @ Lm)


def test_strain_to_target_expected_report():
    m = mos2()
    Lm = inplane(m)
    T = 1.02 * Lm
    good = strain_report(Lm, T)
    strain_to_target(m, T, expected_report=good)  # consistent: no raise
    bad = dict(good)
    bad["principal_pct"] = [good["principal_pct"][0] + 0.5, good["principal_pct"][1]]
    with pytest.raises(RuntimeError, match="(?i)mismatch"):
        strain_to_target(m, T, expected_report=bad)


# ---- user_strain_matrix and applied_by


def test_user_strain_matrix_kinds():
    assert np.allclose(user_strain_matrix("biaxial", 2.0), 1.02 * np.eye(2))
    assert np.allclose(user_strain_matrix("hydrostatic", -1.0), 0.99 * np.eye(2))
    assert np.allclose(user_strain_matrix("uniaxial", 3.0, [0, 1]), np.diag([1.0, 1.03]))
    assert np.allclose(user_strain_matrix("uniaxial", 3.0, [2, 0]), np.diag([1.03, 1.0]))
    with pytest.raises(ValueError, match="shear"):
        user_strain_matrix("shear", 1.0)


def test_applied_by_labels():
    assert applied_by(1.0, 0.0) == "mismatch"
    assert applied_by(0.0, 2.0) == "user"
    assert applied_by(1.0, 2.0) == "both"
    assert applied_by(0.0, 0.0) == "mismatch"


def test_user_and_mismatch_strain_compose():
    Lref = 3.0 * np.eye(2)
    T_mis = 1.01 * Lref
    total = strain_report(Lref, user_strain_matrix("biaxial", 2.0) @ T_mis)
    assert close(total["max_abs_pct"], (1.01 * 1.02 - 1) * 100, 1e-6)


# ---- end to end: graphene 9x9 on MoS2 7x7


def test_end_to_end_graphene_on_mos2():
    Lg, Lmo = inplane(graphene()), inplane(mos2())
    Mg, Mm = 9 * np.eye(2), 7 * np.eye(2)
    T = choose_target([Lg @ Mg, Lmo @ Mm], stiffness=[340, 130])
    sg, rg = strain_to_target(supercell_inplane(graphene(), Mg.astype(int)), T)
    sm, rm = strain_to_target(supercell_inplane(mos2(), Mm.astype(int)), T)
    assert len(sg) == 162
    assert len(sm) == 147
    assert np.allclose(inplane(sg), inplane(sm), atol=1e-8)
    assert rg["max_abs_pct"] < rm["max_abs_pct"]
    assert rm["max_abs_pct"] < 0.5
