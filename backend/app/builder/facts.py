"""Measured facts and intent-vs-measurement warnings.

Moved verbatim from ``app.builder`` (task 11c pure refactor). Facts are
MEASURED from the final structure (SPEC_STRUCTURES_V2 §3); the LLM intent is
never the source of a reported number — intent assumptions that contradict
the measurement become warnings.
"""

from __future__ import annotations

import re

from pymatgen.core import Structure

from app import geom


#: Vacuum along c above which the measured-facts note reports the slab
#: geometry (layer count + vacuum) even without an explicit slab op — 2D
#: monolayers and boxed molecules also carry vacuum along c.
_REPORT_VACUUM_ABOVE_ANG = 5.0


#: Tolerance (Å) between a vacuum value stated in an intent assumption and
#: the measured vacuum before the mismatch becomes a warning.
_VACUUM_MISMATCH_TOL_ANG = 0.5


#: A number immediately followed by "atom(s)" / "site(s)" in an assumption.
_ATOMS_IN_NOTE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:atoms?|sites?)\b")


#: A number immediately followed by "layer(s)" in an assumption.
_LAYERS_IN_NOTE_RE = re.compile(r"(\d+)\s*layers?\b")


#: A number immediately followed by an angstrom unit (Å / å / angstrom(s) /
#: bare capital A) in an assumption.
_VACUUM_IN_NOTE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:Å|å|[Aa]ngstroms?|A\b)")


def _measured_facts(
    structure: Structure, *, is_slab: bool
) -> tuple[list[str], dict[str, float]]:
    """Measured geometry of the final structure.

    Returns ``(assumption notes, measured numbers)``. The notes are appended
    to the build's resolved assumptions; the numbers feed
    :func:`_measured_fact_warnings` so intent claims that contradict the
    measurement can be flagged. Everything is computed from ``structure``
    itself — the LLM intent is never the source of a reported number.

    ``is_slab`` is true when a slab op was applied; slab geometry (layer
    count, vacuum along c) is additionally reported when the measured vacuum
    exceeds :data:`_REPORT_VACUUM_ABOVE_ANG` even without a slab op (2D
    monolayers, boxed molecules).
    """
    a, b, c = structure.lattice.abc
    alpha, beta, gamma = structure.lattice.angles
    formula = structure.composition.reduced_formula
    n = structure.num_sites
    notes = [
        (
            f"Measured final structure: {formula}, {n} atoms; "
            f"lattice a={a:.3f} b={b:.3f} c={c:.3f} Å, "
            f"alpha={alpha:.2f} beta={beta:.2f} gamma={gamma:.2f}°."
        )
    ]
    measured: dict[str, float] = {"nsites": float(n)}
    # Slab vacuum along c* (the surface normal for every slab this app cuts),
    # wrap-around included — the same measurement validate.py uses.
    vacuum = geom.measure_vacuum(structure, geom.c_star_normal(structure.lattice))
    if is_slab or vacuum > _REPORT_VACUUM_ABOVE_ANG:
        # 2D bonded components, never a clustering of atom heights: a slab
        # is one connected sheet even though its atoms span many planes.
        layers = geom.layer_stats(structure).n_layers
        notes.append(
            f"Measured slab: {layers} connected sheet, {vacuum:.2f} Å vacuum along c."
        )
        measured["layers"] = float(layers)
        measured["vacuum"] = vacuum
    return notes, measured


def _measured_fact_warnings(
    intent_assumptions: list[str],
    *,
    is_slab: bool,
    measured: dict[str, float],
) -> list[str]:
    """Warnings for intent assumptions that contradict the measured structure.

    Only the intent's own assumptions are scanned (the builder's resolved
    notes state measurements, not claims). Patterns checked:

    * a number before "atoms"/"sites" that differs from the measured count;
    * when a slab was applied: a number before "layers" that differs from the
      measured layer count, and a number before an angstrom unit that differs
      from the measured vacuum by more than 0.5 Å.

    Ordinary prose assumptions without such number patterns produce nothing.
    """
    nsites = int(measured["nsites"])
    warnings: list[str] = []
    for note in intent_assumptions:
        match = _ATOMS_IN_NOTE_RE.search(note)
        if match and float(match.group(1)) != float(nsites):
            warnings.append(
                f"Intent assumption stated {match.group(1)} atoms but measured "
                f"structure has {nsites} atoms; using measured value."
            )
        if is_slab and "layers" in measured:
            match = _LAYERS_IN_NOTE_RE.search(note)
            if match and int(match.group(1)) != int(measured["layers"]):
                warnings.append(
                    f"Intent assumption stated {match.group(1)} layers but "
                    f"measured structure has {int(measured['layers'])} layers; "
                    "using measured value."
                )
            match = _VACUUM_IN_NOTE_RE.search(note)
            if (
                match
                and "vacuum" in measured
                and abs(float(match.group(1)) - measured["vacuum"])
                > _VACUUM_MISMATCH_TOL_ANG
            ):
                warnings.append(
                    f"Intent assumption stated {match.group(1)} Å vacuum but "
                    f"measured structure has {measured['vacuum']:.2f} Å; "
                    "using measured value."
                )
    return warnings
