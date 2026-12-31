"""Deterministic commensurate stacks of periodic films and cleaved substrates."""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Callable
from itertools import pairwise, product

import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.core.surface import SlabGenerator

from app import geom, match, registry, stack, strain, validate
from app.builder.cell_ops import _apply_supercell
from app.builder.resolve import resolve_source
from app.builder.terminations import (
    cleavage_note,
    select_slab,
    termination_request,
    verify_faces,
)
from app.intent import Component, IntentV2, Stack, SupercellOp

_MATCH_SECONDS = 20.0
_MAX_ATOMS = 400


def _check_request(intent: IntentV2) -> tuple[Stack, list[Component], int]:
    spec = intent.stack
    if spec is None or not 2 <= len(spec.order) <= 4:
        raise ValueError(
            "The v2 component pipeline requires an ordered stack of 2–4 components. "
            "Unstacked v2 components are not implemented."
        )
    if intent.placements or intent.alloys:
        raise ValueError("Placements and alloys are unsupported in a matched stack")
    if intent.checks.keys() - {"min_image_distance_A"}:
        raise ValueError("Only min_image_distance_A is supported for stack checks")
    components = {part.id: part for part in intent.components}
    if Counter(spec.order) != Counter(components.keys()):
        raise ValueError("List every component exactly once in stack.order")
    parts = [components[cid] for cid in spec.order]
    for part in parts:
        if part.kind not in {"slab", "layer"} or part.source.kind in {
            "molecule",
            "chemsys",
        }:
            raise ValueError(
                f"{part.id}: specify a crystalline layer or Miller-index slab"
            )
        if (part.kind == "slab") != (part.miller is not None):
            raise ValueError(f"{part.id}: specify Miller indices for slabs only")
        if part.periodic is not None and part.periodic != [True, True, False]:
            raise ValueError(f"{part.id}: stacks require in-plane periodicity only")
        if part.fixed_bottom_layers is not None:
            raise ValueError(
                "Use output.selective_dynamics=fix_bottom_fraction for a stack"
            )
        for key in ("orientation", "site", "passivation"):
            if getattr(part, key) is not None:
                raise ValueError(f"{part.id}: {key} is unsupported")
        if termination_request(part.termination) and part.kind != "slab":
            raise ValueError(
                f"{part.id}: provide Miller indices and a slab to select a termination"
            )
        if part.source.phase and part.source.kind != "registry":
            raise ValueError(
                f"{part.id}: use a registry phase or pin a Materials Project ID"
            )
    adjacent = set(pairwise(spec.order))
    for interface in spec.interfaces:
        pair = tuple(interface.between)
        if pair not in adjacent:
            raise ValueError("Use each adjacent, bottom-to-top interface at most once")
        adjacent.remove(pair)
        if interface.twist_deg != 0:
            raise ValueError("Only untwisted interfaces are supported")
    repeats = 1
    for op in intent.operations:
        if not isinstance(op, SupercellOp) or op.scaling[2] != 1:
            raise ValueError(
                "After matching, only [nx, ny, 1] supercell repeats are supported"
            )
        repeats *= math.prod(op.scaling)
    return spec, parts, repeats


def _xy_frame(s: Structure) -> Structure:
    """Rigidly align a to x and the surface normal to z, leaving Cartesian bonds intact."""
    # Layer extraction may return a left-handed basis. Flip a *translation*
    # while retaining the original Cartesian positions and the exposed +c face.
    basis = s.lattice.matrix.copy()
    if np.linalg.det(basis) < 0:
        basis[1] *= -1
    a, b, c = basis
    x = a / np.linalg.norm(a)
    z = np.cross(a, b)
    z /= np.linalg.norm(z)
    frame = np.column_stack((x, np.cross(z, x), z))
    lattice = basis @ frame
    # Discard the lateral component of the vacuum translation, not of site positions.
    lattice[2, :2] = 0
    lattice[:2, 2] = 0
    # Equivalent primitive hexagonal settings must agree for an untwisted search.
    if np.isclose(Lattice(basis).gamma, 60, atol=1e-6, rtol=0) and np.isclose(
        s.lattice.a, s.lattice.b, atol=1e-6, rtol=0
    ):
        lattice[1] -= lattice[0]
    if np.dot(z, c) <= 0:
        raise ValueError("Expected a right-handed component lattice")
    return Structure(
        Lattice(lattice), s.species, s.cart_coords @ frame, coords_are_cartesian=True
    )


def _cleave(s: Structure, part: Component, cap: int, notes: list[str]) -> Structure:
    """Cut complete oriented repeats. Automatic cleavage uses the widest interval."""
    n = part.n_layers or 1
    generator = SlabGenerator(
        s.copy(),
        tuple(part.miller),
        min_slab_size=1,
        min_vacuum_size=10,
        primitive=False,
        center_slab=False,
        reorient_lattice=False,
    )
    cell = generator.oriented_unit_cell
    if n * len(cell) > cap:
        raise ValueError(f"{part.id}: oriented slab exceeds the {cap} atom budget")
    # get_slab rounds up to whole oriented cells. Use a half-cell margin to avoid
    # roundoff producing an extra repeat, including high-index cuts.
    a, b = cell.lattice.matrix[:2]
    height = cell.volume / np.linalg.norm(np.cross(a, b))
    generator.min_slab_size = (n - 0.5) * height
    request = termination_request(part.termination)
    if request:
        slab = select_slab(generator, request)
    else:
        planes = np.sort(cell.frac_coords[:, 2] % 1)
        gaps = np.diff(planes, append=planes[0] + 1)
        i = int(np.argmax(np.round(gaps, 10)))
        shift = float((planes[i] + gaps[i] / 2) % 1)
        slab = generator.get_slab(shift=shift)
    if len(slab) != n * len(cell):
        raise ValueError(f"{part.id}: unexpected oriented slab repeat count")
    aligned = _xy_frame(slab)
    notes.append(
        f"{part.id}: Miller {part.miller}, {len(slab) // len(cell)} oriented unit-cell "
        f"repeat(s), thickness {np.ptp(aligned.cart_coords[:, 2]):.3f} Å. "
        f"{cleavage_note(slab)}"
    )
    return aligned


def _piece(
    part: Component,
    cap: int,
    notes: list[str],
    uploads: dict[int, Structure] | None = None,
) -> Structure:
    slab = part.kind == "slab"
    source = part.source
    n = part.n_layers or 1
    repeat = part.repeat or [1, 1]
    cap //= math.prod(repeat)
    if n > cap:
        raise ValueError(f"{part.id}: repeats exceed the atom cap")
    if source.kind == "registry" and registry.is_bulk(source.value) != slab:
        raise ValueError(
            f"{part.id}: use a bulk registry source for slab and a sheet for layer"
        )
    if source.kind == "registry" and not slab:
        entry = registry.get_entry(source.value) or {}
        if source.lattice_constant_ang or source.spacegroup or source.polymorph_hint:
            raise ValueError(
                f"{part.id}: select a registry sheet by name and phase only"
            )
        if (
            source.phase
            and source.phase != entry.get("phase")
            and not (
                entry.get("family") == "mx2" and source.phase in {"1H", "2H", "1T"}
            )
        ):
            raise ValueError(f"{part.id}: unsupported registry sheet phase")
    cell = "conventional" if slab and source.kind != "registry" else "as_is"
    if source.kind == "upload":
        index = int(source.value)
        if not uploads or index not in uploads:
            raise ValueError(f"{part.id}: attach POSCAR {index} in Workflow first")
        s = uploads[index].copy()
        if "selective_dynamics" in s.site_properties and not np.all(
            s.site_properties["selective_dynamics"]
        ):
            raise ValueError(
                f"{part.id}: use an unconstrained parent for cleavage or sheet extraction"
            )
        mp_id = None
        provenance = [f"POSCAR {index} in its supplied lattice setting."]
    else:
        s, mp_id, provenance = resolve_source(source, cell)
    if not s.is_ordered:
        raise ValueError(f"{part.id}: resolve partial occupancies before stacking")
    notes.append(f"{part.id}: {source.value} from {mp_id or source.kind}.")
    notes.extend(f"{part.id}: {note}" for note in provenance)
    if slab:
        s = _cleave(s, part, cap, notes)
    elif source.kind == "registry":
        s = _xy_frame(s)
        if n * len(s) > cap:
            raise ValueError(f"{part.id}: sheet repeats exceed the atom cap")
        if n > 1:
            sheets = {str(i): s for i in range(n)}
            sheet_thickness = np.ptp(s.cart_coords[:, 2])
            s = stack.assemble_stack(sheets, list(sheets), layer_ids=frozenset(sheets))
            spacing = (np.ptp(s.cart_coords[:, 2]) - n * sheet_thickness) / (n - 1)
            notes.append(f"{part.id}: registry sheets stacked AA at {spacing:g} Å.")
    else:
        # A layered bulk may need more than one original period. Only extend
        # an unambiguous stacking axis, never repeat an existing vacuum gap.
        if n > 1:
            stats = geom.layer_stats(s)
            if 0 < stats.n_layers < n:
                axes = np.flatnonzero(np.abs(s.lattice.matrix @ stats.normal) > 1e-6)
                if len(axes) != 1 or geom.measure_vacuum(s, stats.normal) >= 10:
                    raise ValueError(
                        f"{part.id}: supply an aligned layered bulk for {n} sheets"
                    )
                multiples = [1, 1, 1]
                multiples[axes[0]] = math.ceil(n / stats.n_layers)
                if len(s) * math.prod(multiples) > 2 * cap:
                    raise ValueError(f"{part.id}: layer repeats exceed the atom cap")
                s = s * multiples
        s = _xy_frame(geom.extract_layers(s, n=n).structure)
    if len(s) > cap:
        raise ValueError(f"{part.id}: repeats exceed the atom cap")
    if repeat != [1, 1]:
        notes.append(f"{part.id}: pre-match repeat {repeat}.")
        s = strain.supercell_inplane(s, np.diag(repeat))
    return s


def _shift(lower: Structure, upper: Structure, gap: float | str) -> list[float]:
    """Maximize closest cross-interface contact distance on a fixed 5 by 5 grid."""
    df = lower.frac_coords[:, None, :2] - upper.frac_coords[None, :, :2]
    lo, hi = lower.cart_coords[:, 2], upper.cart_coords[:, 2]
    distance = stack.DEFAULT_GAP_A if gap == "auto" else gap
    dz2 = (lo.max() - lo[:, None] + hi[None, :] - hi.min() + distance) ** 2

    def clearance(shift: tuple[float, float]) -> float:
        dxy = stack._min_image_dxy(df - shift, lower.lattice.matrix[:2, :2])
        return round(float((dxy**2 + dz2).min()), 9)

    return list(max(product((i / 5 for i in range(5)), repeat=2), key=clearance))


def _join(
    spec: Stack,
    tiles: dict[str, Structure],
    notes: list[str],
    layer_ids: frozenset[str],
) -> Structure:
    overrides = {tuple(row.between): row for row in spec.interfaces}
    interfaces = []
    offset = np.zeros(2)
    for lo, hi in pairwise(spec.order):
        row = overrides.get((lo, hi))
        gap = row.gap_A if row else stack.DEFAULT_GAP_A
        shift = row.shift_frac if row else [0.0, 0.0]
        if shift == "search":
            shift = _shift(tiles[lo], tiles[hi], gap)
            notes.append(
                f"{lo}/{hi}: searched a 5×5 shift grid for geometric clearance "
                f"at {stack.DEFAULT_GAP_A if gap == 'auto' else gap:g} Å, without energy ranking."
            )
        if lo in layer_ids and hi in layer_ids and (row is None or gap == "auto"):
            notes.append(
                f"{lo}/{hi}: automatic spacing checks van der Waals distances "
                "and keeps the sheets separate under the bond cutoff."
            )
        # User shifts are relative to each lower sheet. assemble_stack takes absolute shifts.
        offset = (offset + shift) % 1
        interfaces.append(
            {
                "between": [lo, hi],
                "gap_A": gap if row else None,
                "shift_frac": offset.tolist(),
            }
        )
        notes.append(
            f"{lo}/{hi}: relative fractional shift {shift} in the matched cell."
        )
    return stack.assemble_stack(
        tiles, spec.order, interfaces, spec.vacuum_A, layer_ids=layer_ids
    )


def assemble(
    intent: IntentV2,
    progress: Callable[[str], None] | None = None,
    uploads: dict[int, Structure] | None = None,
) -> tuple[Structure, list[str], list[validate.Check]]:
    spec, parts, repeats = _check_request(intent)
    cap = min(spec.match.max_atoms, _MAX_ATOMS)
    exact = spec.match.exact_atoms
    if exact is not None and (exact > cap or exact % repeats):
        raise ValueError(
            f"Exactly {exact} atoms conflicts with the {cap} atom cap or requested repeats"
        )
    budget = (exact or cap) // repeats
    notes = list(intent.assumptions)
    if progress:
        progress("querying_materials_project")
    pieces = [_piece(part, budget, notes, uploads) for part in parts]
    if exact and sum(map(len, pieces)) > budget:
        raise ValueError(
            f"Requested tiles already need {sum(map(len, pieces)) * repeats} atoms, above the exact target of {exact}"
        )
    if sum(map(len, pieces)) > budget:
        raise ValueError(f"Requested stack and repeats exceed the {cap} atom cap")
    free = spec.match.strain_on
    rigid = [p.id not in free if free else p.kind == "slab" for p in parts]
    if progress:
        progress("building_lattice")
        progress("matching")
    start = time.monotonic()
    result = match.find_match(
        [s.lattice.matrix[:2, :2].T for s in pieces],
        list(map(len, pieces)),
        stiffness=[strain.stiffness_for(p.source.value) for p in parts],
        rigid=rigid,
        max_strain_pct=spec.match.max_strain_pct,
        max_atoms=budget,
        exact_atoms=budget if exact else None,
        time_budget_s=_MATCH_SECONDS,
    )
    timed_out = time.monotonic() - start >= _MATCH_SECONDS
    if not result["found"]:
        reason = " Reached the matching time limit." if timed_out else ""
        if exact:
            reason += f" Required exactly {exact} atoms in the final cell."
        if candidate := result.get("candidate"):
            worst = max(r["max_abs_pct"] for r in candidate["reports"])
            reason += f" Best trial had {worst:.4f}% maximum principal strain."
        raise ValueError(
            f"No untwisted match found within {spec.match.max_strain_pct:g}% strain "
            f"and {budget} atoms before final repeats.{reason} "
            "Allow more strain, share it across components or change the atom cap."
        )
    if timed_out:
        notes.append(
            "Reached the matching time limit. Using the best valid candidate found."
        )
    if progress:
        progress("applying_operations")
    tiles = {}
    reports = []
    counts = Counter()
    for i, part in enumerate(parts):
        matrix = np.asarray(result["matrices"][i], dtype=int)
        tile = strain.supercell_inplane(pieces[i], matrix)
        tile, report = strain.strain_to_target(
            tile, result["target"], result["reports"][i]
        )
        if rigid[i] and report["max_abs_pct"] > 1e-8:
            raise ValueError(f"Match would strain rigid component {part.id}")
        if part.kind == "layer" and geom.layer_stats(tile).n_layers != (
            part.n_layers or 1
        ):
            raise ValueError(f"E003: {part.id} lost its requested bonded layer count")
        tiles[part.id] = tile
        reports.append(dict(report, component=part.id))
        factor = round(np.linalg.det(matrix)) * repeats
        for site in pieces[i]:
            counts[site.specie.symbol] += factor
        e1, e2 = report["principal_pct"]
        notes.append(
            f"{part.id}: matched matrix {matrix.tolist()} (columns), "
            f"{len(tile)} atoms before final repeats, {'rigid' if rigid[i] else 'strain allowed'}. "
            f"Measured principal strains {e1:+.5f}% and {e2:+.5f}%."
        )
    layer_ids = frozenset(part.id for part in parts if part.kind == "layer")
    final = _join(spec, tiles, notes, layer_ids)
    for op in intent.operations:
        final = _apply_supercell(final, op)
        notes.append(f"Applied post-match supercell {op.scaling}.")
    if progress:
        progress("validating")
    if exact and len(final) != exact:
        raise ValueError(f"Expected exactly {exact} atoms, measured {len(final)}")
    labels = np.asarray(final.site_properties["component"])
    z = final.cart_coords[:, 2]
    for part in parts:
        request = termination_request(part.termination)
        if request:
            mask = labels == part.id
            symbols = [final[i].specie.symbol for i in np.flatnonzero(mask)]
            top, bottom = verify_faces(z[mask], symbols, request)
            notes.append(
                f"{part.id}: verified final top {top}, bottom {bottom} after stacking."
            )
    for lower, upper in pairwise(spec.order):
        gap = z[labels == upper].min() - z[labels == lower].max()
        notes.append(f"Measured {lower}/{upper} plane-to-plane gap {gap:.4f} Å.")
    vacuum = final.lattice.c - np.ptp(z)
    minimum = intent.checks.get("min_image_distance_A", 0)
    if (
        not isinstance(minimum, (float, int))
        or not math.isfinite(minimum)
        or minimum < 0
    ):
        raise ValueError("Invalid min_image_distance_A")
    if vacuum + 1e-6 < max(spec.vacuum_A, minimum):
        raise ValueError("E002: insufficient external vacuum along c")
    intended = (
        None
        if any(p.kind == "slab" for p in parts)
        else sum(p.n_layers or 1 for p in parts)
    )
    checks = validate.run_checks(
        final,
        periodic=[True, True, False],
        intended_layers=intended,
        max_atoms=cap,
        expected_counts=counts,
        slab_vacuum_ang=spec.vacuum_A,
        geometry_estimated=True,
        strain_report=reports,
        max_strain_pct=spec.match.max_strain_pct,
    )
    for check in checks:
        if check.severity == "error":
            raise ValueError(f"{check.code}: {check.message}")
    a, b, c = final.lattice.abc
    notes.append(
        f"Measured unrelaxed stack {final.composition.reduced_formula}, {len(final)} atoms, "
        f"a={a:.4f} b={b:.4f} c={c:.4f} Å, γ={final.lattice.gamma:.3f}°, "
        f"{vacuum:.4f} Å external vacuum along c."
    )
    return final, notes, checks
