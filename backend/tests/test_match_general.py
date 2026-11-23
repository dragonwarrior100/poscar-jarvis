import numpy as np

from app.match import find_match


def hexL(a):
    return np.array([[a, -a / 2.0], [0.0, a * np.sqrt(3) / 2.0]])


def test_rect_hex_exact_match():
    a = 2.5
    rect = np.array([[a, 0.0], [0.0, a * np.sqrt(3)]])
    hexl = hexL(a)
    res = find_match([rect, hexl], [4, 2], max_atoms=100)
    assert res["found"] is True
    assert res["n_atoms"] == 8
    worst = max(r["max_abs_pct"] for r in res["reports"])
    assert worst < 0.01
    Ms = [np.asarray(M) for M in res["matrices"]]
    assert any(abs(M[0, 1]) > 0 or abs(M[1, 0]) > 0 for M in Ms)


def test_rect_hex_reversed_order():
    a = 2.5
    rect = np.array([[a, 0.0], [0.0, a * np.sqrt(3)]])
    hexl = hexL(a)
    res = find_match([hexl, rect], [2, 4], max_atoms=100)
    assert res["found"] is True
    assert res["n_atoms"] == 8


def test_rect_hex_mismatched_limits():
    a = 2.5
    rect = np.array([[a, 0.0], [0.0, a * np.sqrt(3)]])
    res = find_match([rect, hexL(3.18)], [4, 3], max_atoms=60, max_strain_pct=5.0)
    assert "found" in res and "candidate" in res
    if res["found"]:
        assert res["n_atoms"] <= 60
        assert max(r["max_abs_pct"] for r in res["reports"]) <= 5.0


def test_general_matrix_integer_det_positive():
    a = 2.5
    rect = np.array([[a, 0.0], [0.0, a * np.sqrt(3)]])
    hexl = hexL(a)
    res = find_match([rect, hexl], [4, 2], max_atoms=100)
    assert res["found"] is True
    Ls = [rect, hexl]
    ats = [4, 2]
    total = 0
    for M, L, at in zip(res["matrices"], Ls, ats):
        M = np.asarray(M)
        assert M.shape == (2, 2)
        assert np.allclose(M, np.round(M))
        det = int(round(np.linalg.det(M)))
        assert det > 0
        total += det * at
    assert res["n_atoms"] == total


def test_diagonal_regression():
    L = hexL(2.46)
    res = find_match([L, L], [4, 4], max_atoms=100)
    assert res["found"] is True
    assert res["n_atoms"] == 8
    for r in res["reports"]:
        assert r["max_abs_pct"] == 0.0
