"""Sheet spacing must agree with the topology validator for every bundled sheet."""

import numpy as np
import pytest
from app import builder, geom, registry, validate


def _pair(name: str) -> dict:
    return {
        "components": [
            {"id": cid, "kind": "layer", "source": {"kind": "registry", "value": name}}
            for cid in ("a", "b")
        ],
        "stack": {
            "order": ["a", "b"],
            "interfaces": [
                {"between": ["a", "b"], "gap_A": "auto", "shift_frac": [0, 0]}
            ],
        },
    }


@pytest.mark.parametrize("name", registry.list_entries())
def test_automatic_homobilayer_keeps_two_sheets(name: str) -> None:
    out = builder.build(_pair(name), seed=10)
    s = out.structure
    assert geom.layer_stats(s).n_layers == 2
    assert s.composition == registry.build_monolayer(name).composition * 2
    assert s.lattice.c - np.ptp(s.cart_coords[:, 2]) == pytest.approx(20)
    assert any("automatic spacing" in note for note in out.assumptions)
    validate.assert_round_trip(s, validate.write_poscar(s, comment=name))


def test_explicit_spacing_never_changed_to_force_success() -> None:
    req = _pair("Bi2O2Se")
    req["stack"]["interfaces"][0]["gap_A"] = 4.12
    assert "gap 4.1200 Å" in " ".join(builder.build(req).assumptions)
    req["stack"]["interfaces"][0]["gap_A"] = 3.3
    with pytest.raises(ValueError, match="E003"):
        builder.build(req)


def test_default_spacing_handles_repeated_heavy_sheets() -> None:
    req = _pair("Bi2O2Te")
    req["components"][0]["n_layers"] = 2
    del req["stack"]["interfaces"]
    assert geom.layer_stats(builder.build(req).structure).n_layers == 3
