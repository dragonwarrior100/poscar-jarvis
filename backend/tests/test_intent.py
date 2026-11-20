"""Unit tests for the LLM-facing intent contract (AGENTS.md §4) and wire models (§8).

No network, no pymatgen, no fixtures: these are pure schema tests.
"""

import json

import pytest
from pydantic import ValidationError

from app.intent import (
    ELEMENTS,
    KNOWN_PROTOTYPES,
    Intent,
    Source,
)
from app.main import (
    BuildRequest,
    BuildResult,
    Candidate,
    GenerateRequest,
    InterpretRequest,
    InterpretResponse,
    LatticeParams,
    app,
)

# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def intent_json(**overrides):
    data = {"source": {"kind": "formula", "value": "TiO2"}, "confidence": 0.9}
    data.update(overrides)
    return data


def intent_with(*operations, **overrides):
    return intent_json(operations=list(operations), **overrides)


EXAMPLE = {
    "source": {
        "kind": "formula",
        "value": "TiO2",
        "polymorph_hint": "anatase",
        "spacegroup": None,
        "elements_for_prototype": None,
        "lattice_constant_ang": None,
        "selection": "lowest_ehull_matching_hint",
    },
    "cell": "conventional",
    "operations": [
        {"op": "supercell", "scaling": [3, 3, 1]},
        {
            "op": "slab",
            "miller": [1, 0, 1],
            "min_thickness_ang": 12,
            "vacuum_ang": 15,
            "symmetric": True,
            "termination_hint": None,
        },
        {"op": "substitute", "from_el": "Ti", "to_el": "Nb", "count": 1},
        {"op": "vacancy", "element": "O", "count": 1},
        {"op": "interstitial", "element": "Li", "fraction": 0.01},
        {"op": "strain", "percent": [2, 2, 0]},
        {"op": "perturb", "max_disp_ang": 0.05},
    ],
    "output": {
        "selective_dynamics": "fix_bottom_fraction",
        "fix_fraction": 0.5,
        "coords": "direct",
        "comment": "TiO2 anatase (1 0 1) slab",
    },
    "assumptions": ["Interpreted 'anatase TiO2' as the anatase polymorph, not bulk TiO2"],
    "clarifying_question": None,
    "confidence": 0.82,
}


def _walk(node):
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk(value)


# --------------------------------------------------------------------------------------
# Vocabularies
# --------------------------------------------------------------------------------------


def test_element_table_is_complete():
    assert len(ELEMENTS) == 118
    assert {"H", "O", "Ti", "Og"} <= ELEMENTS


def test_prototype_vocabulary_matches_spec():
    assert KNOWN_PROTOTYPES == {
        "rocksalt",
        "zincblende",
        "wurtzite",
        "fcc",
        "bcc",
        "hcp",
        "diamond",
        "perovskite",
        "rutile",
        "fluorite",
        "spinel",
        "cscl",
    }


# --------------------------------------------------------------------------------------
# Round-trip and defaults
# --------------------------------------------------------------------------------------


def test_full_example_round_trips():
    first = Intent.model_validate(EXAMPLE)
    dumped = first.model_dump(mode="json")
    second = Intent.model_validate(dumped)
    assert second == first
    assert Intent.model_validate_json(first.model_dump_json()) == first


def test_operation_order_and_discrimination():
    parsed = Intent.model_validate(EXAMPLE)
    assert [type(op).__name__ for op in parsed.operations] == [
        "SupercellOp",
        "SlabOp",
        "SubstituteOp",
        "VacancyOp",
        "InterstitialOp",
        "StrainOp",
        "PerturbOp",
    ]
    assert [op.op for op in parsed.operations] == [
        "supercell",
        "slab",
        "substitute",
        "vacancy",
        "interstitial",
        "strain",
        "perturb",
    ]
    assert parsed.operations[0].scaling == [3, 3, 1]
    assert parsed.operations[1].miller == [1, 0, 1]
    assert parsed.operations[2].count == 1 and parsed.operations[2].fraction is None


def test_defaults_are_applied():
    parsed = Intent.model_validate(intent_json())
    assert parsed.cell == "as_is"
    assert parsed.operations == []
    assert parsed.output.selective_dynamics == "none"
    assert parsed.output.fix_fraction is None
    assert parsed.output.coords == "direct"
    assert parsed.output.comment is None
    assert parsed.assumptions == []
    assert parsed.clarifying_question is None
    assert parsed.source.selection == "ground_state"
    assert parsed.source.polymorph_hint is None


def test_dumped_intent_always_contains_every_field():
    dumped = Intent.model_validate(intent_json()).model_dump(mode="json")
    assert set(dumped) == {
        "source",
        "cell",
        "operations",
        "output",
        "assumptions",
        "clarifying_question",
        "confidence",
    }
    assert set(dumped["source"]) == {
        "kind",
        "value",
        "polymorph_hint",
        "spacegroup",
        "phase",
        "elements_for_prototype",
        "lattice_constant_ang",
        "selection",
    }


def test_json_schema_is_serialisable_and_discriminated():
    schema = Intent.model_json_schema()
    json.dumps(schema)  # the prompt embeds this, so it must be plain JSON
    discriminators = [node["discriminator"] for node in _walk(schema) if "discriminator" in node]
    assert discriminators
    assert all(info.get("propertyName") == "op" for info in discriminators)
    assert {
        "SupercellOp",
        "SlabOp",
        "SubstituteOp",
        "VacancyOp",
        "InterstitialOp",
        "StrainOp",
        "PerturbOp",
        "BoxMoleculeOp",
    } <= set(schema.get("$defs", {}))


def test_unknown_top_level_keys_are_rejected():
    with pytest.raises(ValidationError) as exc:
        Intent.model_validate({**intent_json(), "coordinates": [[0, 0, 0]]})
    assert exc.value.errors()[0]["type"] == "extra_forbidden"


def test_unknown_source_keys_are_rejected():
    with pytest.raises(ValidationError) as exc:
        Intent.model_validate(
            intent_json(source={"kind": "formula", "value": "TiO2", "notes": "x"})
        )
    assert "extra_forbidden" in {error["type"] for error in exc.value.errors()}


# --------------------------------------------------------------------------------------
# count / fraction mutual exclusivity
# --------------------------------------------------------------------------------------

DEFECT_BASES = [
    {"op": "substitute", "from_el": "Ti", "to_el": "Nb"},
    {"op": "vacancy", "element": "O"},
    {"op": "interstitial", "element": "Li"},
]


@pytest.mark.parametrize("base", DEFECT_BASES)
def test_defect_requires_count_or_fraction(base):
    with pytest.raises(ValidationError) as exc:
        Intent.model_validate(intent_with(base))
    assert "mutually exclusive" in str(exc.value)


@pytest.mark.parametrize("base", DEFECT_BASES)
def test_defect_rejects_both_count_and_fraction(base):
    with pytest.raises(ValidationError) as exc:
        Intent.model_validate(intent_with({**base, "count": 1, "fraction": 0.25}))
    assert "mutually exclusive" in str(exc.value)


@pytest.mark.parametrize("base", DEFECT_BASES)
def test_defect_accepts_count(base):
    parsed = Intent.model_validate(intent_with({**base, "count": 3}))
    assert parsed.operations[0].count == 3


@pytest.mark.parametrize("base", DEFECT_BASES)
def test_defect_accepts_fraction(base):
    parsed = Intent.model_validate(intent_with({**base, "fraction": 0.25}))
    assert parsed.operations[0].fraction == 0.25


def test_substitute_rejects_identical_elements():
    with pytest.raises(ValidationError) as exc:
        Intent.model_validate(
            intent_with({"op": "substitute", "from_el": "Ti", "to_el": "Ti", "count": 1})
        )
    assert "must be different" in str(exc.value)


def test_vacancy_rejects_removing_every_atom():
    with pytest.raises(ValidationError) as exc:
        Intent.model_validate(intent_with({"op": "vacancy", "element": "O", "fraction": 1.0}))
    assert "fraction < 1" in str(exc.value)


# --------------------------------------------------------------------------------------
# Bounds
# --------------------------------------------------------------------------------------

BAD_OPERATIONS = [
    ({"op": "supercell", "scaling": [0, 3, 1]}, "1..50"),
    ({"op": "supercell", "scaling": [-1, 3, 1]}, "1..50"),
    ({"op": "supercell", "scaling": [3, 3]}, None),
    (
        {"op": "supercell", "scaling": [[1, 0, 0], [0, 1, 0], [0, 0, 0]]},
        "positive determinant",
    ),
    (
        {"op": "supercell", "scaling": [[0, 1, 0], [1, 0, 0], [0, 0, 1]]},
        "positive determinant",
    ),
    ({"op": "slab", "miller": [0, 0, 0]}, "cannot all be zero"),
    ({"op": "slab", "miller": [7, 0, 0]}, "-6..6"),
    ({"op": "slab", "miller": [1, 0, 1], "vacuum_ang": 0}, "greater than 0"),
    ({"op": "slab", "miller": [1, 0, 1], "min_thickness_ang": -1}, "greater than 0"),
    ({"op": "strain", "percent": [200, 0, 0]}, "-50..50"),
    ({"op": "perturb", "max_disp_ang": 0}, "greater than 0"),
    ({"op": "perturb", "max_disp_ang": 5}, "less than or equal to 1"),
    ({"op": "box_molecule", "padding_ang": 0}, "greater than 0"),
    ({"op": "vacancy", "element": "O", "count": 0}, "greater than or equal to 1"),
    ({"op": "vacancy", "element": "O", "fraction": 0}, "greater than 0"),
    ({"op": "vacancy", "element": "O", "fraction": 1.5}, "less than or equal to 1"),
]


@pytest.mark.parametrize("operation,message", BAD_OPERATIONS)
def test_operation_bounds(operation, message):
    with pytest.raises(ValidationError) as exc:
        Intent.model_validate(intent_with(operation))
    if message is not None:
        assert message in str(exc.value)


def test_full_matrix_supercell_is_accepted():
    parsed = Intent.model_validate(
        intent_with({"op": "supercell", "scaling": [[1, 1, 0], [-1, 1, 0], [0, 0, 2]]})
    )
    assert parsed.operations[0].scaling == [[1, 1, 0], [-1, 1, 0], [0, 0, 2]]


def test_too_many_operations_are_rejected():
    operations = [{"op": "supercell", "scaling": [2, 2, 2]} for _ in range(21)]
    with pytest.raises(ValidationError) as exc:
        Intent.model_validate(intent_with(*operations))
    assert "too_long" in {error["type"] for error in exc.value.errors()}


@pytest.mark.parametrize("confidence", [-0.001, 1.001])
def test_confidence_is_bounded(confidence):
    with pytest.raises(ValidationError):
        Intent.model_validate(intent_json(confidence=confidence))


def test_low_confidence_requires_a_clarifying_question():
    with pytest.raises(ValidationError) as exc:
        Intent.model_validate(intent_json(confidence=0.4))
    assert "clarifying_question" in str(exc.value)


def test_low_confidence_with_question_is_valid():
    parsed = Intent.model_validate(
        intent_json(confidence=0.4, clarifying_question="Did you mean graphite or diamond?")
    )
    assert parsed.clarifying_question == "Did you mean graphite or diamond?"


def test_high_confidence_may_still_ask():
    parsed = Intent.model_validate(
        intent_json(confidence=0.95, clarifying_question="Which polymorph?")
    )
    assert parsed.clarifying_question == "Which polymorph?"


def test_blank_clarifying_question_is_rejected():
    with pytest.raises(ValidationError):
        Intent.model_validate(intent_json(confidence=0.4, clarifying_question="   "))


def test_assumptions_are_bounded_and_non_blank():
    assert Intent.model_validate(intent_json(assumptions=["a"] * 20)).assumptions
    with pytest.raises(ValidationError):
        Intent.model_validate(intent_json(assumptions=["a"] * 21))
    with pytest.raises(ValidationError):
        Intent.model_validate(intent_json(assumptions=["  "]))


# --------------------------------------------------------------------------------------
# Discriminator failures
# --------------------------------------------------------------------------------------


def test_unknown_operation_tag_is_rejected():
    with pytest.raises(ValidationError) as exc:
        Intent.model_validate(intent_with({"op": "rotate", "degrees": 30}))
    assert "union_tag_invalid" in {error["type"] for error in exc.value.errors()}
    assert "rotate" in str(exc.value)


def test_missing_operation_tag_is_rejected():
    with pytest.raises(ValidationError) as exc:
        Intent.model_validate(intent_with({"scaling": [2, 2, 1]}))
    assert "union_tag_not_found" in {error["type"] for error in exc.value.errors()}


def test_operation_specific_fields_are_required():
    with pytest.raises(ValidationError) as exc:
        Intent.model_validate(intent_with({"op": "slab"}))
    assert "miller" in str(exc.value)


# --------------------------------------------------------------------------------------
# Source: mp_id
# --------------------------------------------------------------------------------------


def test_mp_id_is_normalised_to_exact_selection():
    parsed = Intent.model_validate(
        intent_json(source={"kind": "mp_id", "value": "mp-149"}, operations=[])
    )
    assert parsed.source.selection == "exact_id"


@pytest.mark.parametrize("value", ["149", "mp-abc", "MP-149", "mp-", "mp-149-x"])
def test_bad_mp_ids_are_rejected(value):
    with pytest.raises(ValidationError):
        Intent.model_validate(intent_json(source={"kind": "mp_id", "value": value}))


def test_mp_id_rejects_polymorph_hint():
    with pytest.raises(ValidationError) as exc:
        Intent.model_validate(
            intent_json(
                source={"kind": "mp_id", "value": "mp-149", "polymorph_hint": "anatase"}
            )
        )
    assert "must be null" in str(exc.value)


def test_mp_id_rejects_lowest_ehull_selection():
    with pytest.raises(ValidationError) as exc:
        Intent.model_validate(
            intent_json(
                source={
                    "kind": "mp_id",
                    "value": "mp-149",
                    "selection": "lowest_ehull_matching_hint",
                }
            )
        )
    assert "contradicts" in str(exc.value)


def test_exact_id_requires_mp_id_kind():
    with pytest.raises(ValidationError) as exc:
        Intent.model_validate(
            intent_json(source={"kind": "formula", "value": "TiO2", "selection": "exact_id"})
        )
    assert "only valid" in str(exc.value)


# --------------------------------------------------------------------------------------
# Source: formula / chemsys / prototype / molecule
# --------------------------------------------------------------------------------------


def test_chemsys_accepts_dash_separated_elements():
    parsed = Source.model_validate({"kind": "chemsys", "value": "Li-Fe-P-O"})
    assert parsed.value == "Li-Fe-P-O"


@pytest.mark.parametrize("value", ["LiFePO4", "Li-XX", "Li--O", "Li"])
def test_bad_chemsys_is_rejected(value):
    with pytest.raises(ValidationError):
        Source.model_validate({"kind": "chemsys", "value": value})


def test_prototype_normalises_name_and_elements():
    parsed = Source.model_validate(
        {"kind": "prototype", "value": "Rock Salt", "elements_for_prototype": {"A": "na", "B": "CL"}}
    )
    assert parsed.value == "rocksalt"
    assert parsed.elements_for_prototype == {"A": "Na", "B": "Cl"}


def test_perovskite_prototype_accepts_three_roles():
    parsed = Source.model_validate(
        {
            "kind": "prototype",
            "value": "Perovskite",
            "elements_for_prototype": {"A": "Cs", "B": "Pb", "X": "I"},
            "lattice_constant_ang": 6.3,
        }
    )
    assert parsed.value == "perovskite"


def test_prototype_requires_elements():
    with pytest.raises(ValidationError) as exc:
        Source.model_validate({"kind": "prototype", "value": "rocksalt"})
    assert "elements_for_prototype" in str(exc.value)


def test_prototype_rejects_empty_elements():
    with pytest.raises(ValidationError) as exc:
        Source.model_validate(
            {"kind": "prototype", "value": "rocksalt", "elements_for_prototype": {}}
        )
    assert "elements_for_prototype" in str(exc.value)


def test_prototype_rejects_unknown_name():
    with pytest.raises(ValidationError) as exc:
        Source.model_validate(
            {"kind": "prototype", "value": "pyrochlore", "elements_for_prototype": {"A": "Na"}}
        )
    assert "unknown prototype" in str(exc.value)


def test_prototype_rejects_invalid_element_symbol():
    with pytest.raises(ValidationError) as exc:
        Source.model_validate(
            {"kind": "prototype", "value": "rocksalt", "elements_for_prototype": {"A": "Xx"}}
        )
    assert "not a chemical element" in str(exc.value)


def test_prototype_rejects_lowercase_role_key():
    with pytest.raises(ValidationError) as exc:
        Source.model_validate(
            {"kind": "prototype", "value": "rocksalt", "elements_for_prototype": {"a": "Na"}}
        )
    assert "single capital letter" in str(exc.value)


def test_elements_for_prototype_is_forbidden_elsewhere():
    with pytest.raises(ValidationError) as exc:
        Source.model_validate(
            {"kind": "formula", "value": "TiO2", "elements_for_prototype": {"A": "Na"}}
        )
    assert "only valid" in str(exc.value)


def test_prototype_lattice_constant_is_bounded():
    with pytest.raises(ValidationError):
        Source.model_validate(
            {"kind": "prototype", "value": "fcc", "elements_for_prototype": {"A": "Cu"}, "lattice_constant_ang": 0}
        )


def test_molecule_requires_as_is_cell_and_allows_box():
    parsed = Intent.model_validate(
        {
            "source": {"kind": "molecule", "value": "H2O"},
            "operations": [{"op": "box_molecule", "padding_ang": 10}, {"op": "perturb", "max_disp_ang": 0.02}],
            "confidence": 0.9,
        }
    )
    assert parsed.cell == "as_is"
    assert [op.op for op in parsed.operations] == ["box_molecule", "perturb"]


def test_molecule_rejects_periodic_operations():
    with pytest.raises(ValidationError) as exc:
        Intent.model_validate(
            {
                "source": {"kind": "molecule", "value": "H2O"},
                "operations": [{"op": "supercell", "scaling": [2, 2, 2]}],
                "confidence": 0.9,
            }
        )
    assert "only support" in str(exc.value)


def test_molecule_rejects_conventional_cell():
    with pytest.raises(ValidationError) as exc:
        Intent.model_validate(
            {
                "source": {"kind": "molecule", "value": "H2O"},
                "cell": "conventional",
                "confidence": 0.9,
            }
        )
    assert "cell must be 'as_is'" in str(exc.value)


def test_box_molecule_is_only_for_molecules():
    with pytest.raises(ValidationError) as exc:
        Intent.model_validate(
            intent_json(operations=[{"op": "box_molecule", "padding_ang": 10}])
        )
    assert "only valid when source.kind='molecule'" in str(exc.value)


def test_only_one_slab_is_allowed():
    slab = {"op": "slab", "miller": [0, 0, 1], "vacuum_ang": 15}
    with pytest.raises(ValidationError) as exc:
        Intent.model_validate(intent_with(slab, slab))
    assert "at most one" in str(exc.value)


# --------------------------------------------------------------------------------------
# Output block
# --------------------------------------------------------------------------------------


def test_selective_dynamics_requires_fix_fraction():
    with pytest.raises(ValidationError) as exc:
        Intent.model_validate(
            intent_json(output={"selective_dynamics": "fix_bottom_fraction"})
        )
    assert "fix_fraction is required" in str(exc.value)


def test_fix_fraction_must_be_null_when_disabled():
    with pytest.raises(ValidationError) as exc:
        Intent.model_validate(
            intent_json(output={"selective_dynamics": "none", "fix_fraction": 0.5})
        )
    assert "must be null" in str(exc.value)


def test_coords_literal_is_enforced():
    with pytest.raises(ValidationError) as exc:
        Intent.model_validate(intent_json(output={"coords": "fractional"}))
    assert "direct" in str(exc.value)


def test_comment_length_is_bounded():
    with pytest.raises(ValidationError):
        Intent.model_validate(intent_json(output={"comment": "x" * 201}))


# --------------------------------------------------------------------------------------
# Wire contract (app.main)
# --------------------------------------------------------------------------------------

BUILD_RESULT = {
    "job_id": "a1b2c3d4",
    "poscar": "TiO2\n1.0\n4.59 0.0 0.0\n0.0 4.59 0.0\n0.0 0.0 2.96\nTi O\n1 2\nDirect\n0 0 0\n0.5 0.5 0.5\n0.5 0.5 0.0\n",
    "formula": "TiO2",
    "nsites": 3,
    "spacegroup": "P4_2/mnm",
    "lattice": {"a": 4.59, "b": 4.59, "c": 2.96, "alpha": 90, "beta": 90, "gamma": 90},
    "mp_id": "mp-390",
    "assumptions": ["assumed anatase"],
    "warnings": [],
    "narration": "Done. Anatase TiO2, 3 atoms.",
    "cif": "data_TiO2\n_cell_length_a 4.59\n",
    "seed": 12345,
}


def test_build_result_round_trip():
    parsed = BuildResult.model_validate(BUILD_RESULT)
    assert parsed.lattice.a == 4.59
    assert BuildResult.model_validate_json(parsed.model_dump_json()) == parsed


def test_build_result_fields_are_required():
    for field in ("job_id", "poscar", "formula", "nsites", "spacegroup", "lattice",
                  "mp_id", "assumptions", "warnings", "narration", "cif", "seed"):
        payload = dict(BUILD_RESULT)
        payload.pop(field)
        with pytest.raises(ValidationError):
            BuildResult.model_validate(payload)


def test_build_result_nullable_fields_accept_null():
    parsed = BuildResult.model_validate(
        {**BUILD_RESULT, "spacegroup": None, "mp_id": None}
    )
    assert parsed.spacegroup is None and parsed.mp_id is None


@pytest.mark.parametrize(
    "job_id", ["../etc", "..\\windows", "short", "a/b/cdefgh", "a" * 65, ".hidden00"]
)
def test_job_id_cannot_escape_the_bucket_prefix(job_id):
    with pytest.raises(ValidationError):
        BuildResult.model_validate({**BUILD_RESULT, "job_id": job_id})


def test_build_result_rejects_non_positive_nsites():
    with pytest.raises(ValidationError):
        BuildResult.model_validate({**BUILD_RESULT, "nsites": 0})


@pytest.mark.parametrize(
    "lattice",
    [
        {"a": 0, "b": 4.59, "c": 2.96, "alpha": 90, "beta": 90, "gamma": 90},
        {"a": 4.59, "b": 4.59, "c": 2.96, "alpha": 0, "beta": 90, "gamma": 90},
        {"a": 4.59, "b": 4.59, "c": 2.96, "alpha": 90, "beta": 90, "gamma": 180},
    ],
)
def test_lattice_params_are_bounded(lattice):
    with pytest.raises(ValidationError):
        LatticeParams.model_validate(lattice)


def test_requests_validate_text():
    assert InterpretRequest.model_validate({"text": " TiO2 "}).text == "TiO2"
    with pytest.raises(ValidationError):
        InterpretRequest.model_validate({"text": "   "})
    with pytest.raises(ValidationError):
        InterpretRequest.model_validate({"text": "x" * 4001})
    with pytest.raises(ValidationError):
        InterpretRequest.model_validate({})


def test_build_request_requires_a_valid_intent():
    BuildRequest.model_validate({"intent": intent_json()})
    with pytest.raises(ValidationError):
        BuildRequest.model_validate({"intent": {"source": {"kind": "formula"}}})
    with pytest.raises(ValidationError):
        BuildRequest.model_validate({"intent": intent_json(), "seed": -1})


def test_generate_request_seed_bounds():
    GenerateRequest.model_validate({"text": "TiO2"})
    GenerateRequest.model_validate({"text": "TiO2", "seed": 0})
    with pytest.raises(ValidationError):
        GenerateRequest.model_validate({"text": "TiO2", "seed": 2**32})


def test_interpret_response_envelope():
    parsed = InterpretResponse.model_validate(
        {"intent": intent_json(), "assumptions": [], "clarifying_question": None}
    )
    assert parsed.assumptions == []
    with pytest.raises(ValidationError):
        InterpretResponse.model_validate(
            {"intent": intent_json(), "assumptions": [], "clarifying_question": ""}
        )


def test_candidate_allows_missing_mp_metadata():
    parsed = Candidate.model_validate(
        {
            "mp_id": "mp-390",
            "formula": "TiO2",
            "spacegroup": None,
            "spacegroup_number": None,
            "e_above_hull": None,
            "nsites": 12,
        }
    )
    assert parsed.e_above_hull is None


def test_openapi_schema_exposes_the_contract():
    schema = app.openapi()
    assert "/api/build" in schema["paths"]
    assert "/api/generate" in schema["paths"]
    assert "/api/download/{job_id}" in schema["paths"]
    components = schema["components"]["schemas"]
    for name in ("BuildResult", "LatticeParams", "InterpretRequest", "GenerateRequest", "Candidate", "Intent"):
        assert name in components, name


def test_openapi_job_id_pattern_matches_contract():
    schema = app.openapi()
    download = schema["paths"]["/api/download/{job_id}"]["get"]
    job_param = next(p for p in download["parameters"] if p["name"] == "job_id")
    assert job_param["schema"]["pattern"] == r"^[0-9A-Za-z][0-9A-Za-z_-]{7,63}$"
