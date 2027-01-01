"""Deterministic VASP starting decks for validated, neutral, ordered structures.

No credentials, licensed POTCAR bytes, model-generated input tags or shell
execution belong here. The CPU/GPU choice is a match against user profiles,
not a prediction of runtime or memory. See scripts/jarvis_stage.py for the
separate, cluster-local POTCAR and Slurm boundary.
"""

from __future__ import annotations

import math
import re
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pymatgen.core import Element, Structure
from pymatgen.io.vasp.inputs import Poscar

from app import vasp_recipe
from app.validate import _COMMONLY_MAGNETIC_3D_METALS, VerifiedPoscar

Energy = Annotated[float, Field(gt=0, le=10000, allow_inf_nan=False, strict=True)]
Bound = Annotated[int, Field(gt=0, strict=True)]
# Energy in eV, distances in Å. Free-electron ħ²/(2m_e).
_HBAR2_2M = 3.80998212


class Settings(BaseModel):
    """Batch-wide parameters. Use the same ENMAX mapping for every composition."""

    model_config = ConfigDict(extra="forbid")
    task: Literal["relax", "static"] = "relax"
    geometry: Literal["auto", "bulk", "slab", "molecule"] = "auto"
    spacing: float = Field(
        default=0.22, ge=0.001, le=10, allow_inf_nan=False, strict=True
    )
    encut: Energy | None = None
    enmax: dict[str, Energy] = Field(default_factory=dict)
    potentials: dict[str, str] = Field(default_factory=dict)
    spin: bool | None = Field(default=None, strict=True)
    spacing_locked: bool = Field(default=False, strict=True)
    generate_submit: bool = Field(default=False, strict=True)

    @model_validator(mode="after")
    def check_potentials(self) -> Settings:
        for symbol in self.enmax.keys() | self.potentials.keys():
            if not Element.is_valid_symbol(symbol):
                raise ValueError(f"Expected an element symbol, got {symbol!r}")
            name = self.potentials.get(symbol, symbol)
            if not re.fullmatch(symbol + r"(?:_[A-Za-z0-9_]+|\d*\.\d+)?", name):
                raise ValueError(f"Invalid PAW label for {symbol}")
        if self.encut is not None and self.encut < max(self.enmax.values(), default=0):
            raise ValueError("ENCUT falls below the provided batch ENMAX maximum")
        return self


class Profile(BaseModel):
    """One unmodified Slurm script with inclusive applicability bounds."""

    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=100, pattern=r"^[^\r\n\x00]+$")
    script: str = Field(min_length=1, max_length=65536, repr=False)
    min_atoms: Bound | None = None
    max_atoms: Bound | None = None
    max_kpoints: Bound | None = None
    max_encut: Energy | None = None
    max_work: Bound | None = None

    @field_validator("script")
    @classmethod
    def validate_script(cls, text: str) -> str:
        if not text.startswith("#!") or "\x00" in text or "\r" in text:
            raise ValueError("Use a shebang and Unix line endings for Slurm scripts")
        directives = re.findall(r"(?m)^[ \t]*#SBATCH[ \t]+(.+)$", text)
        if not directives:
            raise ValueError("A profile needs #SBATCH resource directives")
        if any(
            re.search(r"(^|\s)(--array|--chdir|-a|-D)", line) for line in directives
        ):
            raise ValueError(
                "Supply a single-case script without array or chdir directives"
            )
        return text

    @model_validator(mode="after")
    def check_bounds(self) -> Profile:
        if self.min_atoms and self.max_atoms and self.max_atoms < self.min_atoms:
            raise ValueError("max_atoms is smaller than min_atoms")
        if not self.name.strip():
            raise ValueError("A profile name must include text")
        return self

    @property
    def gamma_only(self) -> bool:
        """Recognize direct vasp_gam invocations, including ASU build suffixes.

        Wrappers and indirect dispatchers still need explicit resource limits.
        """
        return any(
            re.search(r"\bvasp_gam\b", line.partition("#")[0])
            for line in self.script.splitlines()
        )


def _geometry(
    structure: Structure, settings: Settings, reasons: list[str], warnings: list[str]
) -> tuple[str, set[int], list[float]]:
    # g_i · r / 2π = fractional_i. The normal cell height is 2π / |g_i|,
    # including skew cells. Fold before taking the largest cyclic gap.
    reciprocal = structure.lattice.reciprocal_lattice.abc
    gaps = []
    for i, length in enumerate(reciprocal):
        points = sorted(float(f[i]) % 1 for f in structure.frac_coords)
        largest = max(b - a for a, b in zip(points, points[1:] + [1 + points[0]]))
        gaps.append(largest * math.tau / length)
    inferred = {i for i, gap in enumerate(gaps) if gap >= 8.0 - 1e-8}
    geometry = settings.geometry
    if geometry == "auto":
        vacuum = inferred
        geometry = ("bulk", "slab", "wire", "molecule")[len(vacuum)]
        reasons.append(
            f"Auto sampling assumes {geometry} using ≥8 Å empty gaps along cell normals "
            + "("
            + ", ".join(f"{gap:.2f}" for gap in gaps)
            + " Å)."
        )
        if vacuum:
            warnings.append(
                "Verify the inferred vacuum axes, particularly for porous crystals."
            )
    else:
        vacuum = {"bulk": set(), "slab": {2}, "molecule": {0, 1, 2}}[geometry]
        reasons.append(f"Using explicit {geometry} sampling.")
        if inferred != vacuum:
            warnings.append(
                "Specified geometry disagrees with the ≥8 Å gap heuristic. Check axes."
            )
    if vacuum:
        reasons.append(
            "One Γ point along vacuum axes "
            + ", ".join("abc"[i] for i in sorted(vacuum))
            + "."
        )
        if any(gaps[i] < 12 for i in vacuum):
            warnings.append(
                "A vacuum gap is below 12 Å. Check periodic image interactions."
            )
        if geometry in ("slab", "wire"):
            warnings.append(
                "Check asymmetric-slab dipoles, vacuum and dispersion treatment."
            )
    return geometry, vacuum, gaps


def _choose(
    profiles: list[Profile], n: int, k: int, cutoff: float, work: int
) -> Profile | None:
    """Prefer the tightest workload ceiling, then mesh, cutoff and size."""

    if len({p.name for p in profiles}) != len(profiles):
        raise ValueError("Profile names must be unique")
    matches = [
        p
        for p in profiles
        if (p.min_atoms is None or p.min_atoms <= n)
        and (p.max_atoms is None or p.max_atoms >= n)
        and (p.max_kpoints is None or p.max_kpoints >= k)
        and (p.max_encut is None or p.max_encut >= cutoff)
        and (p.max_work is None or p.max_work >= work)
        and (k == 1 or not p.gamma_only)
    ]
    return min(
        matches,
        key=lambda p: (
            p.max_work or math.inf,
            1 if p.gamma_only else p.max_kpoints or math.inf,
            p.max_encut or math.inf,
            p.max_atoms or math.inf,
            -(p.min_atoms or 0),
        ),
        default=None,
    )


def grid_key(poscar: str) -> tuple[str, ...] | None:
    """Identify equivalent VASP inputs among round-tripped, generated grids.

    The recipe uses the cell, ordered species, counts and largest empty
    gaps. Permuting the same set of sites among the same species groups
    leaves these invariant. Keep the actual POSCAR and checks per case.
    Restrict to the plain direct format produced by write_poscar.
    """
    lines = poscar.splitlines()
    if len(lines) < 9 or lines[7] != "direct":
        return None
    symbols = lines[5].split()
    counts = lines[6].split()
    if len(symbols) != len(counts) or not all(n.isdecimal() for n in counts):
        return None
    sites = []
    for symbol, count in zip(symbols, counts, strict=True):
        for _ in range(int(count)):
            if len(sites) + 8 >= len(lines):
                return None
            xyz, _, label = lines[8 + len(sites)].rpartition(" ")
            if label != symbol or len(xyz.split()) != 3:
                return None
            sites.append(xyz)
    if len(sites) != len(lines) - 8:
        return None
    return (*lines[1:8], *sorted(sites))


def prepare(
    poscar: str | VerifiedPoscar,
    settings: dict[str, Any] | Settings,
    profiles: list[dict[str, Any] | Profile],
    *,
    evidence: list[dict] | None = None,
    series_elements: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Recommend a reproducible starting deck. Leave the exact POSCAR untouched."""

    cfg = Settings.model_validate(settings)
    rules = [Profile.model_validate(p) for p in profiles]
    parsed = poscar.parsed if isinstance(poscar, VerifiedPoscar) else None
    text = poscar.text if isinstance(poscar, VerifiedPoscar) else poscar
    lines = text.splitlines()
    if len(lines) < 9 or not all(Element.is_valid_symbol(e) for e in lines[5].split()):
        raise ValueError("Expected a VASP 5+ POSCAR with explicit species")
    p = parsed if parsed is not None else Poscar.from_str(text, read_velocities=False)
    s = p.structure
    elements = lines[5].split()
    if not len(s) or not elements or elements != p.site_symbols or not s.is_ordered:
        raise ValueError("POSCAR species must match the coordinate groups")
    if (
        not math.isfinite(s.volume)
        or s.volume <= 0
        or not all(math.isfinite(float(x)) for row in s.frac_coords for x in row)
    ):
        raise ValueError("Invalid coordinates or cell")
    potentials = [cfg.potentials.get(e, e) for e in elements]
    missing = [e for e in elements if e not in cfg.enmax]
    reasons: list[str] = []
    warnings: list[str] = []
    geometry, vacuum, gaps = _geometry(s, cfg, reasons, warnings)
    relax = cfg.task == "relax"
    # Use the entire mapping to hold cutoff fixed across a composition series.
    ceiling = max(cfg.enmax.values(), default=0.0)
    values = {
        "ENCUT": cfg.encut or float(max(500, math.ceil(1.3 * ceiling))),
        "KSPACING": cfg.spacing,
        "EDIFF": 1e-6,
    }
    if relax:
        values["EDIFFG"] = -0.03
    applied: dict[str, int] = {}
    if evidence:
        locked = {"ENCUT"} if cfg.encut is not None else set()
        if (
            cfg.spacing_locked
            or cfg.spacing != Settings.model_fields["spacing"].default
        ):
            locked.add("KSPACING")
        values, applied = vasp_recipe.choose(
            evidence,
            {el: int(n) for el, n in s.composition.get_el_amt_dict().items()},
            series_elements,
            geometry,
            values,
            locked,
            reasons,
            warnings,
        )
    cutoff = values["ENCUT"]
    spacing = values["KSPACING"]
    mesh = [
        1 if i in vacuum else max(1, math.ceil(length / spacing - 1e-10))
        for i, length in enumerate(s.lattice.reciprocal_lattice.abc)
    ]
    k = math.prod(mesh)
    reasons.append(
        f"Γ-centered mesh from reciprocal vector lengths including 2π, target {spacing:g} Å⁻¹."
    )
    if cfg.encut is None:
        reasons.append(
            "The cutoff floor is the larger of 500 eV and 1.3 × the largest supplied batch ENMAX, rounded up."
        )
    else:
        reasons.append("Using the explicitly requested plane-wave cutoff.")
    if missing:
        warnings.append(
            "Missing ENMAX for "
            + ", ".join(missing)
            + ". Confirm the cutoff against licensed POTCARs."
        )
    warnings.append(
        "PBE starting point. Converge cutoff and mesh for the observable. Check PAW variants, spin order, U and SOC."
    )
    magnetic = bool(set(elements) & _COMMONLY_MAGNETIC_3D_METALS) or (
        geometry == "molecule" and elements == ["O"] and len(s) == 2
    )
    spin = magnetic if cfg.spin is None else cfg.spin
    if spin:
        warnings.append(
            "Uniform initial moments are a trial. Compare alternative MAGMOM patterns."
        )
    elif magnetic:
        warnings.append("Spin disabled explicitly despite a possible magnetic state.")
    reasons.append(
        f"ISPIN = {2 if spin else 1} ({'heuristic' if cfg.spin is None else 'user choice'})."
    )
    # Sphere volume in reciprocal space divided by reciprocal unit-cell volume.
    # Count the full mesh, never claim a symmetry-reduced NKPTS or memory bound.
    waves = math.ceil(s.volume * (cutoff / _HBAR2_2M) ** 1.5 / (6 * math.pi**2))
    work = len(s) * k * waves * (2 if spin else 1)
    choice = _choose(rules, len(s), k, cutoff, work)
    reasons.append(
        f"{len(s)} atoms × {k} full mesh points × ~{waves} plane waves × "
        f"{2 if spin else 1} spin channels gives a relative workload of {work}. "
        "Confirm irreducible k points, bands and memory with a VASP dry run."
    )
    if k > 1 and any(p.gamma_only for p in rules):
        reasons.append(
            "Excluded vasp_gam scripts because the mesh has multiple points."
        )
    generated = not rules and cfg.generate_submit
    profile, script = None, None
    if choice:
        profile, script = choice.name, choice.script
        limits = [
            f"{field}={value:g}"
            for field, value in choice.model_dump(
                exclude_none=True, exclude={"name", "script"}
            ).items()
        ]
        if choice.gamma_only:
            limits.append("Γ only")
        reasons.append(
            f"Selected {choice.name} ({', '.join(limits) or 'unrestricted profile'})."
        )
    elif generated:
        profile, script = vasp_recipe.phoenix_draft(len(s), work)
        reasons.append(f"{profile} from atom count and relative workload.")
        warnings.append(
            "Generated ASU Phoenix CPU draft. Review the account, module, MPI binary, "
            "node count, 64 GB per node and 24-hour request before submission."
        )
    else:
        warnings.append("No matching Slurm profile. No submission script attached.")
    tags = [
        "GGA = PE",
        f"ENCUT = {cutoff}",
        "PREC = Accurate",
        f"EDIFF = {values['EDIFF']}" if "EDIFF" in applied else "EDIFF = 1E-6",
        "ISMEAR = 0",
        "SIGMA = 0.05",
        "ALGO = Normal",
        "LASPH = .TRUE.",
        f"ISPIN = {2 if spin else 1}",
        f"LREAL = {'Auto' if relax and len(s) > 30 else '.FALSE.'}",
    ]
    if spin:
        tags.append(f"MAGMOM = {len(s)}*1.0")
    if relax:
        tags.extend(
            ["IBRION = 2", "ISIF = 2", "NSW = 500", f"EDIFFG = {values['EDIFFG']}"]
        )
        reasons.append("Ionic relaxation at fixed cell preserves strain and vacuum.")
    else:
        tags.extend(["IBRION = -1", "NSW = 0"])
    tags.extend(["LWAVE = .FALSE.", f"LCHARG = {'.FALSE.' if relax else '.TRUE.'}"])
    return {
        "incar": "\n".join(tags) + "\n",
        "kpoints": "JARVIS reciprocal mesh\n0\nGamma\n"
        + " ".join(map(str, mesh))
        + "\n0 0 0\n",
        "potentials": potentials,
        "profile": profile,
        "script": script,
        "applied": applied,
        "generated_submit": generated,
        "spacing": spacing,
        "reasons": reasons,
        "warnings": warnings,
        "mesh": mesh,
        "encut": cutoff,
        "geometry": geometry,
        "volume": float(s.volume),
        "gaps": gaps,
        "work": work,
        "plane_waves": waves,
        "full_kpoints": k,
        "missing_enmax": missing,
    }
