"""Tests for backend/app/match.py."""
from __future__ import annotations

import numpy as np

from app.match import find_match


def hexL(a: float) -> np.ndarray:
    """Return 2x2 in-plane lattice with 60° angle and side a (columns are vectors)."""
    return np.array([[a, a * 0.5], [0.0, a * np.sqrt(3) / 2]], dtype=float)


def test_identical_zero_strain() -> None:
    """Identical lattices should match with zero strain."""
    a = 2.5
    L = hexL(a)
    result = find_match([L, L], [4, 4], max_atoms=100)
    assert result["found"] is True
    assert result["n_atoms"] == 8
    assert result["matrices"][0] == [[1, 0], [0, 1]]
    assert result["matrices"][1] == [[1, 0], [0, 1]]
    assert len(result["reports"]) == 2
    for r in result["reports"]:
        assert r["max_abs_pct"] == 0.0
    assert result["options"] == []


def test_graphene_mos2_small_strain() -> None:
    """Graphene and MoS2 should match within 5% strain."""
    L_gr = hexL(2.46)  # graphene
    L_mos2 = hexL(3.18)  # MoS2
    result = find_match([L_gr, L_mos2], [2, 3], max_atoms=200)
    assert result["found"] is True
    assert result["n_atoms"] <= 200
    for r in result["reports"]:
        assert r["max_abs_pct"] <= 5.0


def test_stiffer_strains_less() -> None:
    """Raising max_strain_pct should allow more matches."""
    a = 2.5
    # Make two lattices with ~7% mismatch
    L1 = hexL(a)
    L2 = hexL(a * 1.07)
    result_strict = find_match([L1, L2], [4, 4], max_strain_pct=3.0, max_atoms=100)
    result_loose = find_match([L1, L2], [4, 4], max_strain_pct=10.0, max_atoms=100)
    assert result_strict["found"] is False
    assert result_loose["found"] is True


def test_no_fit_candidate() -> None:
    """Very dissimilar lattices should return no fit."""
    L1 = hexL(2.0)
    L2 = hexL(5.0)  # 150% larger
    result = find_match([L1, L2], [4, 4], max_strain_pct=5.0, max_atoms=100)
    assert result["found"] is False
    assert result["matrices"] is None
    assert result["target"] is None
    assert result["reports"] is None
    assert result["n_atoms"] is None
    assert len(result["options"]) > 0
    # Options must mention allowed ways out
    options_text = " ".join(result["options"]).lower()
    assert any(word in options_text for word in ["strain", "atom", "rotat", "material"])


def test_options_words() -> None:
    """Options list contains required keywords."""
    L = hexL(2.5)
    result = find_match([L, L], [4, 4], max_strain_pct=0.1, max_atoms=4)
    # Very tight constraints -> no fit
    assert result["found"] is False
    options_text = " ".join(result["options"]).lower()
    assert "strain" in options_text or "atom" in options_text


def test_rigid_zero() -> None:
    """A rigid component's supercell is used as the target (zero strain for that one)."""
    L1 = hexL(2.5)
    L2 = hexL(2.6)
    result = find_match([L1, L2], [4, 4], rigid=[True, False], max_atoms=100)
    assert result["found"] is True
    # First component has zero strain because it's rigid
    assert result["reports"][0]["max_abs_pct"] == 0.0
    # Target should be L1 scaled by its supercell factor
    target = result["target"]
    # Target should be a scaled version of L1 (same orientation)
    ratio = np.linalg.norm(target[:, 0]) / np.linalg.norm(L1[:, 0])
    assert abs(np.linalg.norm(target[:, 1]) / np.linalg.norm(L1[:, 1]) - ratio) < 1e-6


def test_deterministic() -> None:
    """Same inputs produce same outputs (no randomness)."""
    L1 = hexL(2.5)
    L2 = hexL(2.55)
    results = [find_match([L1, L2], [4, 4], max_atoms=200) for _ in range(3)]
    for r1, r2 in zip(results[:-1], results[1:]):
        assert r1["found"] == r2["found"]
        if r1["found"]:
            assert r1["n_atoms"] == r2["n_atoms"]
            assert np.allclose(r1["target"], r2["target"])
            assert r1["matrices"] == r2["matrices"]


def test_time_budget() -> None:
    """Very small time_budget_s returns best found (may be incomplete)."""
    L = hexL(2.5)
    # Many components -> long search
    many_lats = [L] * 5
    result = find_match(many_lats, [4] * 5, max_atoms=400, time_budget_s=0.001)
    # Should return something (best found before timeout)
    assert "found" in result
    assert "matrices" in result
    assert "candidate" in result
    assert result["n_atoms"] is not None


def test_limit_param() -> None:
    """max_atoms restricts the search space with 2D materials."""
    L_gr = hexL(2.46)  # graphene
    L_mos2 = hexL(3.18)  # MoS2
    # With low max_atoms, smaller supercells are selected
    result_low = find_match([L_gr, L_mos2], [1, 1], max_strain_pct=20.0, max_atoms=30)
    result_high = find_match([L_gr, L_mos2], [1, 1], max_strain_pct=20.0, max_atoms=400)
    assert result_low["found"] is True
    assert result_high["found"] is True
    # High max_atoms allows larger supercells (more atoms)
    assert result_low["n_atoms"] <= 30
    assert result_high["n_atoms"] >= result_low["n_atoms"]
