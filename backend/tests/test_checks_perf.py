"""Performance regression for run_checks on large 2D supercells (fix-checker-perf).

run_checks must finish in under 5 seconds even on 7x7 MoS2 (147 atoms),
9x9 graphene (162 atoms) and a 9x9 graphene / 7x7 MoS2 heterostack
(309 atoms). The oxidation-state guesser is the historical culprit
(pymatgen oxi_state_guesses is combinatorial in the coefficients).
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from app.registry import build
from app.stack import assemble_stack
from app.strain import choose_target, strain_to_target, supercell_inplane
from app.validate import run_checks


def _elapsed(structure) -> float:
    start = time.perf_counter()
    run_checks(structure, periodic=(True, True, False))
    return time.perf_counter() - start


def test_run_checks_fast_mos2_7x7():
    base = build("MoS2")
    sheet = supercell_inplane(base, np.array([[7, 0], [0, 7]]))
    assert len(sheet) == 147
    assert _elapsed(sheet) < 5.0


def test_run_checks_fast_graphene_9x9():
    base = build("graphene")
    sheet = supercell_inplane(base, np.array([[9, 0], [0, 9]]))
    assert len(sheet) == 162
    assert _elapsed(sheet) < 5.0


def test_run_checks_fast_graphene_mos2_stack():
    graphene = build("graphene")
    mos2 = build("MoS2")
    mg = np.array([[9, 0], [0, 9]])
    mm = np.array([[7, 0], [0, 7]])
    lg = graphene.lattice.matrix[:2, :2].T
    lm = mos2.lattice.matrix[:2, :2].T
    target = choose_target([lg @ mg, lm @ mm], stiffness=[340.0, 130.0])
    sg = strain_to_target(supercell_inplane(graphene, mg), target)[0]
    sm = strain_to_target(supercell_inplane(mos2, mm), target)[0]
    stack = assemble_stack({"g": sg, "m": sm}, ["g", "m"])
    assert len(stack) == 309
    assert _elapsed(stack) < 5.0
