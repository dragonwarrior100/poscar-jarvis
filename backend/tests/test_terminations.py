"""Check the actual exposed atoms after cutting, matching, and exporting."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
from app import builder, stack, validate
from app.intent import SlabOp
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp import Poscar


def _quartz_stack(termination: str) -> dict:
    return {
        "schema_version": 2,
        "components": [
            {
                "id": "silica_substrate",
                "source": {"kind": "registry", "value": "alpha-quartz"},
                "kind": "slab",
                "miller": [0, 0, 1],
                "n_layers": 2,
                "repeat": [2, 2],
                "termination": termination,
            },
            {
                "id": "ws2",
                "source": {"kind": "registry", "value": "WS2"},
                "kind": "layer",
                "n_layers": 1,
                "repeat": [3, 3],
            },
        ],
        "stack": {
            "order": ["silica_substrate", "ws2"],
            "vacuum_A": 20,
            "interfaces": [
                {
                    "between": ["silica_substrate", "ws2"],
                    "gap_A": 3.3,
                    "shift_frac": [0, 0],
                },
            ],
            "match": {
                "exact_atoms": 99,
                "max_strain_pct": 3,
                "strain_on": ["silica_substrate", "ws2"],
            },
        },
    }


@pytest.mark.parametrize(
    ("termination", "top", "bottom"),
    [
        ("O", "O", None),
        ("oxygen-terminated", "O", None),
        ("Si", "Si", "O"),
        ("both:O", "O", "O"),
    ],
)
def test_exported_ws2_quartz_interface(
    termination: str, top: str, bottom: str | None
) -> None:
    result = builder.build(_quartz_stack(termination), seed=13)
    raw = validate.write_poscar(result.structure, comment="WS2 on quartz")
    s = Poscar.from_str(raw).structure
    assert len(s) == 99
    assert s.composition.as_dict() == {"O": 48, "Si": 24, "W": 9, "S": 18}
    assert s.lattice.a == pytest.approx(s.lattice.b)
    assert s.lattice.gamma == pytest.approx(120)
    for natural_length in (4.9137 * 2, 3.18 * 3):
        assert abs(s.lattice.a / natural_length - 1) <= 0.03

    # POSCAR groups by species. Reconstruct the film and slab independently
    # from the coordinates in the downloadable file, ignoring metadata.
    species = np.array([site.specie.symbol for site in s])
    z = s.cart_coords[:, 2]
    quartz = np.isin(species, ["Si", "O"])
    top_z, bottom_z = z[quartz].max(), z[quartz].min()
    assert Counter(species[np.isclose(z, top_z)]) == {top: 4}
    if bottom:
        assert Counter(species[np.isclose(z, bottom_z)]) == {bottom: 4}
    assert z[~quartz].min() - top_z == pytest.approx(3.3)
    assert s.lattice.c - np.ptp(z) == pytest.approx(20)
    assert len(np.unique(np.round(z[~quartz], 5))) == 3
    if top == "O":
        for i in np.flatnonzero(np.isclose(z, top_z)):
            neighbors = s.get_neighbors(s[i], 2.0)
            assert [n.specie.symbol for n in neighbors] == ["Si"]


@pytest.mark.parametrize("termination", ["Al", "both:Si"])
def test_quartz_rejects_unavailable_cuts(termination: str) -> None:
    with pytest.raises(ValueError, match="(?i)terminat|cleav|face"):
        builder.build(_quartz_stack(termination))


def _rocksalt(termination: str, miller: list[int]) -> Structure:
    parent = Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )
    original = parent.copy()
    op = SlabOp(op="slab", miller=miller, symmetric=False, termination_hint=termination)
    slab = builder._apply_slab(parent, op)
    assert parent == original
    assert slab.composition.reduced_formula == "NaCl"
    return slab


@pytest.mark.parametrize(
    ("termination", "top", "bottom"),
    [("Cl", "Cl", "Na"), ("Na", "Na", "Cl"), ("bottom:Cl", "Na", "Cl")],
)
def test_rocksalt_polar_faces(termination: str, top: str, bottom: str) -> None:
    s = _rocksalt(termination, [1, 1, 1])
    # The c vector of a Miller cut need not be perpendicular to the face.
    h = s.frac_coords[:, 2]
    symbols = np.array([site.specie.symbol for site in s])
    assert set(symbols[np.isclose(h, h.max())]) == {top}
    assert set(symbols[np.isclose(h, h.min())]) == {bottom}


def test_rocksalt_mixed_plane_is_not_a_pure_element() -> None:
    with pytest.raises(ValueError, match="(?i)terminat|cleav|face"):
        _rocksalt("Cl", [0, 0, 1])
    s = _rocksalt("NaCl", [0, 0, 1])
    top = s.frac_coords[:, 2].max()
    assert {site.specie.symbol for site in s if np.isclose(site.c, top)} == {"Na", "Cl"}


@pytest.mark.parametrize(
    ("termination", "top", "bottom"),
    [
        ("SrO", {"Sr": 1, "O": 1}, {"Ti": 1, "O": 2}),
        ("TiO2", {"Ti": 1, "O": 2}, {"Sr": 1, "O": 1}),
    ],
)
def test_perovskite_mixed_faces(
    termination: str, top: dict[str, int], bottom: dict[str, int]
) -> None:
    # Ideal cubic perovskite, independent of Materials Project and the registry.
    parent = Structure(
        Lattice.cubic(3.905),
        ["Sr", "Ti", "O", "O", "O"],
        [[0, 0, 0], [0.5, 0.5, 0.5], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]],
    )
    op = SlabOp(
        op="slab", miller=[0, 0, 1], symmetric=False, termination_hint=termination
    )
    s = builder._apply_slab(parent, op)
    assert s.composition.reduced_formula == "SrTiO3"
    h = s.frac_coords[:, 2]
    species = np.array([site.specie.symbol for site in s])
    assert Counter(species[np.isclose(h, h.max())]) == top
    assert Counter(species[np.isclose(h, h.min())]) == bottom


def test_cut_is_verified_again_after_stack_assembly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assemble = stack.assemble_stack

    def invert_slab(*args: object, **kwargs: object) -> Structure:
        s = assemble(*args, **kwargs)
        # A flipped slab retains the same stoichiometry, gap, bond lengths,
        # and strain. Only measuring the actual exposed plane catches it.
        indices = [
            i
            for i, part in enumerate(s.site_properties["component"])
            if part == "silica_substrate"
        ]
        z = s.cart_coords[indices, 2]
        for index, height in zip(indices, z, strict=True):
            s.translate_sites(
                [index],
                [0, 0, z.min() + z.max() - 2 * height],
                frac_coords=False,
                to_unit_cell=False,
            )
        return s

    monkeypatch.setattr(stack, "assemble_stack", invert_slab)
    with pytest.raises(ValueError, match="(?i)termination.*Si.*top O"):
        builder.build(_quartz_stack("Si"))
