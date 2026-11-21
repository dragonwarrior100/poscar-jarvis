"""Tests for app.strain (task 16a)."""

from __future__ import annotations

import numpy as np
import pytest

from app.strain import deformation, polar, strain_report, choose_target, stiffness_for

close = lambda a, b, tol=1e-4: abs(a - b) <= tol
rot = lambda deg: np.array([[np.cos(np.radians(deg)), -np.sin(np.radians(deg))],
                            [np.sin(np.radians(deg)), np.cos(np.radians(deg))]])


def test_deformation():
    L = np.array([[3.0, 0.0], [0.0, 3.0]])
    T = np.array([[3.03, 0.0], [0.0, 2.97]])
    F = deformation(L, T)
    assert np.allclose(F, T @ np.linalg.inv(L))


def test_polar():
    L = np.array([[3.0, 0.0], [0.0, 3.0]])
    T = np.array([[3.03, 0.0], [0.0, 2.97]])
    F = deformation(L, T)
    R, U = polar(F)
    assert np.allclose(R @ U, F, atol=1e-9)
    assert np.allclose(R @ R.T, np.eye(2), atol=1e-9)
    assert close(np.linalg.det(R), 1.0, 1e-9)
    assert np.allclose(U, U.T, atol=1e-9)


def test_strain_report_principal():
    L = np.array([[3.0, 0.0], [0.0, 3.0]])
    T = np.array([[3.03, 0.0], [0.0, 2.97]])
    r = strain_report(L, T)
    assert close(r["principal_pct"][0], 1.0)
    assert close(r["principal_pct"][1], -1.0)
    assert close(r["max_abs_pct"], 1.0)
    assert close(r["area_pct"], (1.01 * 0.99 - 1) * 100)
    assert close(r["rotation_deg"], 0.0)


def test_strain_report_rotation():
    L = np.array([[3.0, 0.0], [0.0, 3.0]])
    r = strain_report(L, rot(10.0) @ L)
    assert close(r["max_abs_pct"], 0.0, 1e-6)
    assert close(r["rotation_deg"], 10.0, 1e-6)


def test_strain_report_biaxial():
    L = np.array([[3.0, 0.0], [0.0, 3.0]])
    r = strain_report(L, 1.04 * L)
    assert close(r["principal_pct"][0], 4.0)
    assert close(r["principal_pct"][1], 4.0)
    r2 = strain_report(L, 0.97 * L)
    assert close(r2["principal_pct"][1], -3.0)
    assert r2["max_abs_pct"] > 2.99


def test_strain_report_hexagonal():
    a = 2.46
    Lh = np.array([[a, -a / 2], [0.0, a * np.sqrt(3) / 2]])
    r = strain_report(Lh, 1.02 * Lh)
    assert close(r["max_abs_pct"], 2.0)


def test_choose_target_weighted():
    L1, L2 = 5 * 2.46, 4 * 3.18
    Ls = [np.eye(2) * L1, np.eye(2) * L2]
    t = choose_target(Ls, stiffness=[340, 130])
    assert t.shape == (2, 2)
    assert close(t[0, 0], (340 * L1 + 130 * L2) / 470, 1e-3)
    assert close(t[1, 1], t[0, 0], 1e-6)
    assert abs(t[0, 1]) < 1e-6
    e_g = abs(t[0, 0] / L1 - 1)
    e_m = abs(t[0, 0] / L2 - 1)
    assert e_g < e_m


def test_choose_target_equal_and_none():
    L1, L2 = 5 * 2.46, 4 * 3.18
    Ls = [np.eye(2) * L1, np.eye(2) * L2]
    t = choose_target(Ls)
    assert close(t[0, 0], (L1 + L2) / 2, 1e-3)
    t = choose_target(Ls, stiffness=[None, 130])
    assert close(t[0, 0], (L1 + L2) / 2, 1e-3)


def test_choose_target_rigid():
    L1, L2 = 5 * 2.46, 4 * 3.18
    Ls = [np.eye(2) * L1, np.eye(2) * L2]
    t = choose_target(Ls, stiffness=[340, 130], rigid=[True, False])
    assert np.allclose(t, Ls[0], atol=1e-9)
    assert close(strain_report(Ls[0], t)["max_abs_pct"], 0.0, 1e-9)


def test_stiffness_for():
    for name, k in (("graphene", 340), ("h-BN", 270), ("MoS2", 130), ("WS2", 140), ("MoSe2", 105)):
        assert stiffness_for(name) == k
    assert stiffness_for("unobtainium") is None
    assert stiffness_for("hBN") == 270


def test_no_hardcoded_stiffness():
    import pathlib, re
    src = pathlib.Path("app/strain.py").read_text()
    for num in ("340", "270", "130", "105"):
        assert not re.search(rf"\b{num}\b", src), num