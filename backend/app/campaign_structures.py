"""Build and check one candidate at a time. No LLM is involved in geometry."""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from collections.abc import Iterator
from copy import copy
from dataclasses import dataclass

import numpy as np
from ase import build as ase_build
from pymatgen.analysis.adsorption import AdsorbateSiteFinder
from pymatgen.core import PeriodicSite, Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp import Poscar

from app import alloy_sweep, builder, match, registry, stack, strain, validate
from app.intent import (
    ELEMENTS,
    Intent,
    IntentV2,
    InterstitialOp,
    PerturbOp,
    SubstituteOp,
    VacancyOp,
)
from app.workflow_ai import Adsorbate, Layers, Plan, Series, Surface


@dataclass(frozen=True)
class Candidate:
    id: str
    label: str
    series: int
    family: str
    fractions: dict[str, float]
    guest: Adsorbate | None
    seed: int


def expand(plan: Plan, seed: int) -> Iterator[Candidate]:
    number = 0
    for i, s in enumerate(plan.series):
        mixes = (
            alloy_sweep.composition_rows(s.grid.elements, s.grid.units())
            if s.grid
            else s.compositions or [{}]
        )
        for mix in mixes:
            ratio = " ".join(f"{k} {100 * v:g}%" for k, v in sorted(mix.items()) if v)
            for rep in range(s.replicas):
                # The same ordering under every adsorption alternative, including clean.
                local_seed = (seed + rep) % 2**32
                for guest in s.adsorbates or [None]:
                    number += 1
                    site = (
                        f"{guest.species} {guest.site} {guest.index}"
                        if guest
                        else ("clean" if s.adsorbates else "")
                    )
                    label = " · ".join(
                        filter(
                            None,
                            [
                                s.label,
                                ratio,
                                f"#{rep + 1}" if s.replicas > 1 else "",
                                site,
                            ],
                        )
                    )
                    yield Candidate(
                        f"c{number:04}",
                        label,
                        i,
                        s.family or f"series-{i + 1}",
                        mix,
                        guest,
                        local_seed,
                    )


def parse_poscar(raw: str) -> Structure:
    return parse_verified(raw).parsed.structure


def parse_verified(raw: str) -> validate.VerifiedPoscar:
    """Validate an input and retain its exact text for the next VASP check."""
    rows = raw.strip().splitlines()
    if len(rows) < 9 or any(x not in ELEMENTS for x in rows[5].split()):
        raise ValueError("Use a VASP 5/6 POSCAR with a species line")
    counts = [int(v) for v in rows[6].split()]
    if len(counts) != len(rows[5].split()) or min(counts) < 1 or sum(counts) > 2000:
        raise ValueError("Invalid POSCAR counts or above 2000 atoms")
    sel = rows[7].strip().lower().startswith("s")
    start = 9 if sel else 8
    if len(rows) < start or not rows[start - 1].strip().lower().startswith(
        ("d", "c", "k")
    ):
        raise ValueError("Use Direct or Cartesian coordinates")
    if len(rows) < start + sum(counts) or (
        sel
        and any(
            len(r.split()) < 6 or not all(t in {"T", "F"} for t in r.split()[3:6])
            for r in rows[start : start + sum(counts)]
        )
    ):
        raise ValueError("Incomplete coordinates or selective dynamics")
    parsed = Poscar.from_str(raw, read_velocities=False)
    s = parsed.structure
    if len(s) != sum(counts) or not np.isfinite(s.cart_coords).all():
        raise ValueError("Invalid coordinates")
    # Reject pathological cells before constructing a periodic neighbor graph.
    if (
        not np.isfinite(s.lattice.matrix).all()
        or np.linalg.det(s.lattice.matrix) <= 0
        or min(s.lattice.abc) < 1
        or max(s.lattice.reciprocal_lattice_crystallographic.abc) > 2
    ):
        raise ValueError("Invalid or nearly singular cell")
    return validate.VerifiedPoscar(raw, parsed)


def flags(s: Structure) -> np.ndarray:
    props = s.site_properties
    if "selective_dynamics" not in props:
        return np.ones((len(s), 3), dtype=bool)
    return np.asarray(props["selective_dynamics"], dtype=bool)


def _surface(spec: Surface) -> builder.BuildOutput:
    atoms = getattr(ase_build, spec.facet)(
        spec.metal, size=spec.size, vacuum=spec.vacuum / 2, periodic=True
    )
    s = AseAtomsAdaptor.get_structure(atoms)
    if "tags" in s.site_properties:
        s.remove_site_property("tags")
    if spec.fixed_bottom_layers:
        frozen = atoms.get_tags() > spec.size[2] - spec.fixed_bottom_layers
        s.add_site_property("selective_dynamics", [[not x] * 3 for x in frozen])
    return builder.BuildOutput(
        s,
        assumptions=[
            f"ASE {spec.facet}, size {spec.size}, {spec.vacuum:g} Å total vacuum.",
            "Fixed reference lattice of the host across compositions. Check alloy strain before comparing.",
        ],
    )


def _stack(spec: Layers, seed: int) -> builder.BuildOutput:
    pieces = []
    notes = []
    for intent in spec.sheets:
        if intent.output.selective_dynamics != "none":
            raise ValueError(
                "Constrained layer stacking needs an explicit matched POSCAR"
            )
        out = builder.build(intent, seed=seed)
        notes.extend(out.assumptions)
        pieces.append(out.structure)
    result = match.find_match(
        [s.lattice.matrix[:2, :2].T for s in pieces],
        list(map(len, pieces)),
        max_strain_pct=spec.max_strain_pct,
        max_atoms=spec.max_atoms,
    )
    if not result["found"]:
        raise ValueError(
            "No in-plane match within strain and atom limits. Change the limits or upload a matched structure."
        )
    layers = {}
    for i, piece in enumerate(pieces):
        tile = strain.supercell_inplane(piece, np.array(result["matrices"][i]))
        layers[str(i)], report = strain.strain_to_target(
            tile, result["target"], result["reports"][i]
        )
        notes.append(
            f"Layer {i + 1} · {result['matrices'][i]} · max principal strain {report['max_abs_pct']:.4f}%"
        )
    specs = [
        {
            "between": [str(i), str(i + 1)],
            "gap_A": spec.gap,
            "shift_frac": spec.stacking,
        }
        for i in range(len(pieces) - 1)
    ]
    return builder.BuildOutput(
        stack.assemble_stack(
            layers, list(layers), specs, spec.vacuum, layer_ids=frozenset(layers)
        ),
        assumptions=notes,
    )


def eligible_sites(s: Structure, spec: Series) -> list[int]:
    pool = (
        list(s.indices_from_symbol(spec.host))
        if spec.site_ids is None
        else spec.site_ids.copy()
    )
    if spec.top_layers:
        if np.max(np.abs(s.lattice.matrix[:2, 2])) > 1e-5:
            raise ValueError("Layer selection requires the slab normal along +z")
        planes: list[list[int]] = []
        for idx in sorted(pool, key=lambda x: s[x].z, reverse=True):
            if not planes or s[planes[-1][0]].z - s[idx].z > 0.4:
                planes.append([])
            planes[-1].append(idx)
        if spec.top_layers > len(planes):
            raise ValueError(f"Only {len(planes)} host planes found")
        pool = [idx for plane in planes[: spec.top_layers] for idx in plane]
    if spec.mobile_only:
        mask = flags(s).all(axis=1)
        pool = [idx for idx in pool if mask[idx]]
    if not pool or any(
        i < 0 or i >= len(s) or s[i].specie.symbol != spec.host for i in pool
    ):
        raise ValueError(f"Check eligible {spec.host} sites in the parent")
    return pool


def exact_counts(fractions: dict[str, float], n: int, host: str) -> dict[str, int]:
    counts = {k: round(v * n) for k, v in fractions.items()}
    if sum(counts.values()) != n or any(
        abs(counts[k] - v * n) > 1e-6 for k, v in fractions.items()
    ):
        raise ValueError(
            f"Fractions cannot be represented exactly on {n} {host} sites. Increase the parent cell."
        )
    return counts


class _MixTemplate:
    """Sites for one fixed parent. Replacements never mutate shared sites."""

    def __init__(self, parent: Structure, spec: Series):
        self.parent = parent
        self.selection = self.selection_key(spec)
        self.pool = eligible_sites(parent, spec)
        self.counts = Counter(site.specie.symbol for site in parent)
        self.replacements: dict[tuple[int, str], PeriodicSite] = {}

    @staticmethod
    def selection_key(spec: Series) -> tuple:
        return (
            spec.host,
            spec.top_layers,
            spec.mobile_only,
            tuple(spec.site_ids) if spec.site_ids is not None else None,
        )

    def new_structure(self) -> Structure:
        # Structure.sites assigns a new list. Changes below replace entries
        # in this list only. The template stays private to this Factory.
        structure = copy(self.parent)
        structure.sites = self.parent.sites
        return structure


def _mix(
    s: Structure, spec: Series, item: Candidate, template: _MixTemplate | None = None
) -> int:
    pool = template.pool.copy() if template else eligible_sites(s, spec)
    if spec.grid and spec.grid.sites != len(pool):
        raise ValueError("Eligible site count changed after grid planning")
    counts = exact_counts(item.fractions, len(pool), spec.host)
    random.Random(item.seed).shuffle(pool)
    for symbol, n in sorted(counts.items()):
        for _ in range(n):
            i = pool.pop()
            key = (i, symbol)
            if template and key in template.replacements:
                s.sites[i] = template.replacements[key]
            else:
                s.replace(i, symbol, properties=s[i].properties)
                if template and len(template.replacements) < 8192:
                    template.replacements[key] = s[i]
    return sum(counts.values())


def _adsorb(s: Structure, guest: Adsorbate) -> str:
    if np.max(np.abs(s.lattice.matrix[:2, 2])) > 1e-5 or s.lattice.matrix[2, 2] <= 0:
        raise ValueError(
            "Orient the exposed slab face along +z before placing adsorbates"
        )
    if guest.site == "ontop":
        xyz = s.cart_coords
        sites = xyz[xyz[:, 2] >= xyz[:, 2].max() - 0.5].tolist()
        sites = [p + np.array([0.0, 0.0, guest.height]) for p in sites]
    else:
        sites = AdsorbateSiteFinder(s).find_adsorption_sites(
            distance=guest.height,
            positions=[guest.site],
            symm_reduce=0,
            near_reduce=0.01,
        )[guest.site]
    sites = sorted(
        sites, key=lambda p: tuple(np.round(s.lattice.get_fractional_coords(p) % 1, 7))
    )
    if guest.index >= len(sites):
        raise ValueError(
            f"{len(sites)} available {guest.site} sites, index starts at zero"
        )
    if guest.species in ELEMENTS:
        elements = [guest.species]
        coords = np.zeros((1, 3))
    else:
        mol = ase_build.molecule(guest.species)
        elements = mol.get_chemical_symbols()
        coords = mol.positions
    anchor = guest.anchor
    if anchor is None:
        anchor = "C" if guest.species == "CO" else 0
    if isinstance(anchor, str):
        if anchor not in elements:
            raise ValueError("Binding element is absent from the molecule")
        if elements.count(anchor) > 1:
            raise ValueError("Use an ASE atom index for an ambiguous binding element")
        anchor = elements.index(anchor)
    if not 0 <= anchor < len(coords):
        raise ValueError("Invalid molecular anchor")
    rel = coords - coords[anchor]
    if rel[:, 2].min() < -rel[:, 2].max():
        rel = rel * [1, -1, -1]
    for symbol, coord in zip(elements, rel):
        props = (
            {"selective_dynamics": [True] * 3}
            if "selective_dynamics" in s.site_properties
            else {}
        )
        s.append(
            symbol,
            sites[guest.index] + coord,
            coords_are_cartesian=True,
            properties=props,
        )
    return f"{guest.species} binds via {elements[anchor]} (index {anchor}), {guest.height:g} Å above {guest.site} site {guest.index}."


def checked(
    s: Structure,
    *,
    slab: bool = False,
    counts: dict | None = None,
    cache: validate.CheckCache | None = None,
) -> list[dict]:
    checks = validate.run_checks(
        s,
        periodic=[True, True, False] if slab else None,
        expected_counts=counts,
        cache=cache,
    )
    for c in checks:
        if c.severity == "error":
            raise ValueError(f"{c.code} {c.message}")
    return [c.as_dict() for c in checks]


def _random(intent: Intent | IntentV2) -> bool:
    return any(
        isinstance(op, (VacancyOp, InterstitialOp, SubstituteOp, PerturbOp))
        for op in intent.operations
    )


class Factory:
    """Memoize deterministic source resolution within this run, not between users."""

    def __init__(self, plan: Plan, uploads: list[str]):
        self.plan = plan
        self.uploads = uploads
        self.cache: dict[tuple, builder.BuildOutput] = {}
        self.check_cache = validate.CheckCache()
        self._mix_template: _MixTemplate | None = None

    @staticmethod
    def cache_key(spec: Series, item: Candidate) -> tuple[int, int | None]:
        intents = (
            [spec.intent] if spec.intent else spec.layers.sheets if spec.layers else []
        )
        return item.series, item.seed if any(map(_random, intents)) else None

    def source(self, spec: Series, item: Candidate) -> builder.BuildOutput:
        key = self.cache_key(spec, item)
        if key not in self.cache:
            if spec.upload is not None:
                out = builder.BuildOutput(
                    parse_poscar(self.uploads[spec.upload]),
                    assumptions=["Uploaded POSCAR."],
                )
            elif spec.surface:
                out = _surface(spec.surface)
            elif spec.layers:
                out = _stack(spec.layers, item.seed)
            else:
                parents = {}
                if isinstance(spec.intent, IntentV2):
                    for component in spec.intent.components:
                        if component.source.kind == "upload":
                            number = int(component.source.value)
                            if number > len(self.uploads):
                                raise ValueError(
                                    f"Missing uploaded parent POSCAR {number}"
                                )
                            parents[number] = parse_poscar(self.uploads[number - 1])
                out = builder.build(spec.intent, seed=item.seed, uploads=parents)
                sd = validate.selective_dynamics_array(
                    out.structure,
                    spec.intent.output.selective_dynamics,
                    spec.intent.output.fix_fraction,
                )
                if sd is not None:
                    out.structure.add_site_property("selective_dynamics", sd.tolist())
            self.cache[key] = out
        return self.cache[key]

    def prepare(self, item: Candidate) -> Structure:
        """Return the transformed parent that defines the substitution site pool."""
        spec = self.plan.series[item.series]
        parent = self.source(spec, item)
        s = parent.structure.copy()
        original_constraints = "selective_dynamics" in s.site_properties
        if original_constraints and any(
            isinstance(op, (SubstituteOp, InterstitialOp, PerturbOp)) or op.op == "slab"
            for op in spec.operations
        ):
            raise ValueError(
                "Use host mixing for constrained substitutions. Supply explicit constraints for a new slab, perturbation or inserted site."
            )
        rng = random.Random(item.seed)
        for op in spec.operations:
            s = builder.apply_operation(s, op, rng)
        if original_constraints and (
            "selective_dynamics" not in s.site_properties
            or any(f is None for f in s.site_properties["selective_dynamics"])
        ):
            raise ValueError("Operation lost constraints")
        return s

    def build(self, item: Candidate) -> dict:
        return self.build_verified(item)[0]

    def build_verified(self, item: Candidate) -> tuple[dict, validate.VerifiedPoscar]:
        spec = self.plan.series[item.series]
        parent = self.source(spec, item)
        template = None
        if (
            item.fractions
            and not item.guest
            and not spec.operations
            and type(parent.structure) is Structure
            and self.cache_key(spec, item)[1] is None
        ):
            template = self._mix_template
            if (
                template is None
                or template.parent is not parent.structure
                or template.selection != template.selection_key(spec)
            ):
                template = self._mix_template = _MixTemplate(parent.structure, spec)
            s = template.new_structure()
            expected = template.counts.copy()
        else:
            s = self.prepare(item)
            expected = Counter(x.specie.symbol for x in s)
        extra = []
        if item.fractions:
            n = _mix(s, spec, item, template)
            extra.append(
                f"Applied exact fractions over {n} eligible {spec.host} sites."
            )
            expected[spec.host] -= n
            expected.update({k: round(v * n) for k, v in item.fractions.items()})
        if item.guest:
            before = len(s)
            extra.append(_adsorb(s, item.guest))
            expected.update(x.specie.symbol for x in list(s)[before:])
        if isinstance(spec.intent, IntentV2) and spec.intent.stack:
            limits = spec.intent.stack.match
            if limits.exact_atoms is not None and len(s) != limits.exact_atoms:
                raise ValueError(
                    f"Final structure has {len(s)} atoms, expected exactly {limits.exact_atoms} including adsorbates"
                )
            if len(s) > limits.max_atoms:
                raise ValueError(
                    f"Final structure has {len(s)} atoms, above max_atoms={limits.max_atoms} including adsorbates"
                )
        slab = bool(
            spec.surface
            or spec.layers
            or item.guest
            or any(o.op == "slab" for o in spec.operations)
            or (
                spec.intent
                and (
                    isinstance(spec.intent, IntentV2)
                    or (
                        spec.intent.source.kind == "registry"
                        and not registry.is_bulk(spec.intent.source.value)
                    )
                    or any(o.op == "slab" for o in spec.intent.operations)
                )
            )
        )
        checks = checked(s, slab=slab, counts=dict(+expected), cache=self.check_cache)
        notes = parent.assumptions
        if isinstance(spec.intent, IntentV2):
            # Substitution and adsorbates preserve the matched in-plane lattice.
            # A plain structure check cannot recover strain or estimation flags.
            checks.extend(
                c.as_dict() for c in parent.checks if c.code in {"W101", "W106"}
            )
            if item.fractions or item.guest:
                notes = [
                    "Parent before mixing or adsorption — " + note for note in notes
                ]
        raw = spec.upload is not None and not (
            spec.operations or item.fractions or item.guest
        )
        if raw:
            poscar = self.uploads[spec.upload]
        else:
            poscar = validate.write_poscar(
                s,
                comment=f"JARVIS {item.id} seed={item.seed}",
                selective_dynamics=flags(s)
                if "selective_dynamics" in s.site_properties
                else None,
                coords=spec.intent.output.coords if spec.intent else "direct",
            )
        verified = validate.assert_round_trip(s, poscar)
        # Element-dependent validation belongs to the final composition.
        # Preserve builder notes, but replace obsolete parent check messages.
        inherited = parent.warnings
        if item.fractions or item.guest:
            old_checks = {check.message for check in parent.checks}
            inherited = [note for note in inherited if note not in old_checks]
        warnings = list(
            dict.fromkeys(
                inherited + [c["message"] for c in checks if c["severity"] == "warning"]
            )
        )
        return {
            "poscar": poscar,
            "mp_id": parent.mp_id,
            "seed": item.seed,
            "assumptions": [*notes, item.label, *extra],
            "slab": slab,
            "molecule": isinstance(spec.intent, Intent)
            and spec.intent.source.kind == "molecule",
            "warnings": warnings,
            "checks": checks,
            "sha": hashlib.sha256(poscar.encode()).hexdigest(),
            "family": item.family,
            "nsites": len(s),
            "formula": s.composition.reduced_formula,
        }, verified
