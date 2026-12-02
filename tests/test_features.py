"""Features, feature versions, rare-element filtering, element classes and input coverage
."""

import math

import numpy as np
import pandas as pd
import pytest

from mpeaml.config import resolve_config
from mpeaml.features import (
    COVERAGE_FLAGS,
    COVERAGE_STATES,
    build_features,
    coverage_label,
    coverage_status,
    element_classes,
    feature_groups,
    feature_inputs,
    frequent_composition_columns,
    is_composition_column,
    make_coverage_reference,
    select_feature_columns,
)
from mpeaml.fileio import read_csv
from mpeaml.normalize import parse_composition

# Hand-made element dictionary (attributes chosen for easy hand calculation).
TOY_DICT = pd.DataFrame({
    "element": ["B", "Co", "Ni", "W"],
    "category": ["metalloid_nonmetal", "tm_3d", "tm_3d", "tm_4d5d"],
    "atomic_radius": [1.0, 1.0, 2.0, 1.5],
    "electronegativity": [2.0, 1.0, 2.0, 2.0],
    "melting_point": [2000.0, 1000.0, 2000.0, 3000.0],
    "youngs_modulus": [np.nan, 100.0, 200.0, 400.0],
    "vec": pd.array([3, 9, 10, 6], dtype="Int64"),
})


@pytest.fixture(scope="module")
def cfg():
    return resolve_config()


def record_elements(formulas):
    rows = []
    for record_id, formula in formulas.items():
        rows += [(record_id, el, x) for el, x in parse_composition(formula).fractions.items()]
    return pd.DataFrame(rows, columns=["record_id", "element", "fraction"])


def frame(rows):
    """record_id, processing, test_type, test_temperature (+ extra columns) per row."""
    base = {"processing": "CAST", "test_type": "C", "test_temperature": 25.0}
    return pd.DataFrame([{**base, **row} for row in rows])


FORMULAS = {"r00001": "Co1 Ni1", "r00002": "Co1 Ni3", "r00003": "B1 Co1"}


@pytest.fixture
def toy():
    rows = frame([
        {"record_id": "r00001"},
        {"record_id": "r00002", "processing": "ANNEAL", "test_type": "T", "test_temperature": 600.0},
        {"record_id": "r00003"},
    ])
    return rows, record_elements(FORMULAS)


# ---------------------------------------------------------- build_features


def test_build_features_columns_and_values(cfg, toy):
    rows, elements = toy
    out = build_features(rows, elements, TOY_DICT, feature_inputs(cfg["tasks"]["ys"], cfg, TOY_DICT)).set_index("record_id")
    x = [f"x_{el}" for el in ("B", "Co", "Ni", "W")]
    cats = [f"xcat_{c}" for c in cfg["elements"]["categories"]]
    assert list(out.columns) == [*x, *cats, *cfg["descriptors"], "d_homologous_t", "processing", "test_type", "test_temperature"]
    assert out[x].sum(axis=1).tolist() == pytest.approx([1, 1, 1])
    assert out.loc["r00002", ["x_Co", "x_Ni", "x_W"]].tolist() == [0.25, 0.75, 0.0]
    assert out.loc["r00003", ["xcat_tm_3d", "xcat_metalloid_nonmetal", "xcat_lanthanide"]].tolist() == [0.5, 0.5, 0.0]
    assert out.loc["r00001", "d_e_rom"] == pytest.approx(150.0)
    assert math.isnan(out.loc["r00003", "d_e_rom"])          # B has no Young's modulus: missing, not 0
    assert out.loc["r00002", "d_homologous_t"] == pytest.approx((600 + 273.15) / 1750.0)
    assert out.loc["r00002", ["processing", "test_type"]].tolist() == ["ANNEAL", "T"]


def test_condition_columns_follow_the_task(cfg, toy):
    rows, elements = toy
    hv = build_features(rows, elements, TOY_DICT, feature_inputs(cfg["tasks"]["hv"], cfg, TOY_DICT))
    assert not {"test_type", "test_temperature", "d_homologous_t", "base_y"} & set(hv.columns)
    uts = build_features(rows, elements, TOY_DICT, feature_inputs(cfg["tasks"]["uts_t"], cfg, TOY_DICT))
    assert "test_temperature" in uts.columns and "test_type" not in uts.columns


def test_physics_base_is_not_also_a_descriptor(cfg, toy):
    rows, elements = toy
    inputs = feature_inputs(cfg["tasks"]["e_exp"], cfg, TOY_DICT)
    out = build_features(rows, elements, TOY_DICT, inputs)
    assert "d_e_rom" not in inputs["descriptors"] and "d_e_rom" not in out.columns
    assert out["base_y"].iloc[0] == pytest.approx(150.0) and math.isnan(out["base_y"].iloc[2])


def test_reference_base_comes_from_the_frame(cfg, toy):
    rows, elements = toy
    out = build_features(rows.assign(base_y=[900.0, 800.0, 700.0]), elements, TOY_DICT,
                         feature_inputs(cfg["tasks"]["ys_ht"], cfg, TOY_DICT))
    assert out["base_y"].tolist() == [900.0, 800.0, 700.0]


def test_given_element_list_for_prediction(cfg):
    rows = frame([{"record_id": "a1"}])
    elements = record_elements({"a1": "Co1 Ni1 W2"})
    inputs = {**feature_inputs(cfg["tasks"]["hv"], cfg, TOY_DICT), "elements": ["Co", "Ni"]}
    out = build_features(rows, elements, TOY_DICT, inputs)
    assert [c for c in out.columns if c.startswith("x_")] == ["x_Co", "x_Ni"]
    assert out["xcat_tm_4d5d"].iloc[0] == 0.5   # the element without a column still counts here


def test_build_features_with_no_rows(cfg):
    empty = frame([]).reindex(columns=["record_id", "processing", "test_type", "test_temperature"])
    out = build_features(empty, record_elements({}), TOY_DICT, feature_inputs(cfg["tasks"]["ys"], cfg, TOY_DICT))
    assert out.empty and "x_Co" in out.columns and "d_homologous_t" in out.columns


# --------------------------------------------------------- feature versions


def test_columns_constant_on_the_dev_side_are_dropped(cfg):
    formulas = {"r00001": "Co1 Ni1", "r00002": "Co1 Ni3", "r00003": "Co1 Ni2", "r00004": "B1 Co1 Ni1"}
    rows = frame([{"record_id": r, "test_temperature": t} for r, t in zip(formulas, [25.0, 300.0, 600.0, 25.0], strict=True)])
    inputs = feature_inputs(cfg["tasks"]["ys"], cfg, TOY_DICT)
    features = build_features(rows, record_elements(formulas), TOY_DICT, inputs)
    dev = pd.Series([True, True, True, False])          # the B record is a test record
    spec = select_feature_columns(features, dev, inputs)
    assert "x_B" in spec["dropped_constant"]             # varies only on the test side
    assert {"processing", "test_type", "x_W", "xcat_tm_3d"} <= set(spec["dropped_constant"])
    assert spec["element_columns"] == ["x_Co", "x_Ni"]
    assert spec["categorical_columns"] == [] and spec["numeric_condition_columns"] == ["test_temperature"]

    groups = feature_groups(spec)
    assert list(groups) == ["original", "grouped", "engineered"]
    assert groups["original"] == ["x_Co", "x_Ni", "test_temperature"]
    assert not any(c.startswith("x_") for c in groups["grouped"])
    assert groups["engineered"] == [*spec["element_columns"], *spec["category_columns"],
                                    *spec["descriptor_columns"], "test_temperature"]


def test_all_missing_and_engineered_availability(cfg):
    formulas = {"r00001": "B1 Co1", "r00002": "B1 Co1"}
    rows = frame([{"record_id": "r00001"}, {"record_id": "r00002", "processing": "ANNEAL"}])
    inputs = feature_inputs(cfg["tasks"]["e_exp"], cfg, TOY_DICT)
    spec = select_feature_columns(build_features(rows, record_elements(formulas), TOY_DICT, inputs),
                                  pd.Series([True, True]), inputs)
    assert spec["dropped_all_missing"] == ["base_y"] and spec["base_column"] is None
    assert spec["descriptor_columns"] == []
    groups = feature_groups(spec)
    assert "engineered" not in groups                  # no descriptor varies on the dev side
    assert groups["original"] == groups["grouped"] == ["processing"]


def test_reference_base_is_an_input_of_every_version(cfg, toy):
    rows, elements = toy
    inputs = feature_inputs(cfg["tasks"]["ys_ht"], cfg, TOY_DICT)
    features = build_features(rows.assign(base_y=[900.0, 800.0, 700.0]), elements, TOY_DICT, inputs)
    groups = feature_groups(select_feature_columns(features, pd.Series([True] * 3), inputs))
    assert all(columns[-1] == "base_y" for columns in groups.values())


# ------------------------------------------------------------ rare elements


RARE = pd.DataFrame({
    "x_A": [0.5, 0.5, 0.5, 0.0, 0.0, 0.0],   # one group, three records
    "x_B": [0.5, 0.0, 0.0, 0.3, 0.0, 0.2],   # groups 0, 1, 3
    "x_C": [0.0, 0.5, 0.0, 0.7, 0.4, 0.0],   # groups 0, 1, 2
    "xcat_m": [1.0, 1.0, 1.0, 1.0, 0.4, 0.2],
    "d_vec": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],  # not a composition column
})
RARE_GROUPS = [0, 0, 0, 1, 2, 3]


def test_composition_columns():
    assert [c for c in RARE.columns if is_composition_column(c)] == ["x_A", "x_B", "x_C", "xcat_m"]


def test_rare_columns_are_counted_in_groups_not_records():
    assert frequent_composition_columns(RARE, RARE_GROUPS, 2) == ["x_B", "x_C", "xcat_m"]
    assert frequent_composition_columns(RARE, RARE_GROUPS, 4) == ["xcat_m"]


def test_rare_column_filter_sees_only_the_training_fold():
    train = np.isin(RARE_GROUPS, [0, 2])                # groups 1 and 3 are validation
    kept = frequent_composition_columns(RARE[train], np.asarray(RARE_GROUPS)[train], 2)
    assert kept == ["x_C", "xcat_m"]                     # x_B appears in one training group only
    other = RARE.copy()
    other.loc[~train, "x_A"] = 0.9                      # changing validation rows changes nothing
    assert frequent_composition_columns(other[train], np.asarray(RARE_GROUPS)[train], 2) == kept


def test_three_element_classes():
    classes = element_classes(RARE.drop(columns="d_vec").assign(x_D=0.0), RARE_GROUPS, 2)
    assert classes["group_counts"] == {"A": 1, "B": 3, "C": 3}
    assert classes["testable"] == ["B", "C"] and classes["untestable"] == [] and classes["unlearned"] == ["A"]
    assert "D" not in classes["group_counts"]           # absent from dev: left to unseen_element
    two = element_classes(RARE[["x_A", "x_B"]], [0, 0, 0, 1, 1, 1], 2)   # x_B: groups 0 and 1
    assert two["untestable"] == ["B"] and two["unlearned"] == ["A"]
    assert classes["categories"]["testable"] == ["m"]


# ----------------------------------------------------------------- coverage


DEV_FORMULAS = {"d1": "Co1 Ni1", "d2": "Co1 Ni3", "d3": "Co3 Ni1", "d4": "B1 Co4 Ni5"}


@pytest.fixture
def reference():
    dev = frame([
        {"record_id": "d1"}, {"record_id": "d2", "processing": "ANNEAL", "test_temperature": 600.0},
        {"record_id": "d3"}, {"record_id": "d4"},
    ])
    classes = {"untestable": [], "unlearned": ["B"]}
    return make_coverage_reference(dev, record_elements(DEV_FORMULAS), classes, ["test_type", "test_temperature"])


def test_coverage_reference(reference):
    assert reference["elements"] == ["B", "Co", "Ni"]
    assert reference["fraction_range"]["Co"] == [0.25, 0.75] and reference["fraction_range"]["B"] == [0.1, 0.1]
    assert reference["untested_elements"] == ["B"]
    assert reference["categorical"] == {"processing": ["ANNEAL", "CAST"], "test_type": ["C"]}
    assert reference["numeric"] == {"test_temperature": [25.0, 600.0]}


CASES = [
    ("q1", "Co1 Ni2", {}, []),
    ("q2", "Co2 Ni1 W1", {}, ["unseen_element"]),
    ("q3", "B1 Co4 Ni5", {}, ["untested_element"]),
    ("q4", "Co1 Ni1", {"processing": "POWDER"}, ["unseen_condition"]),
    ("q5", "Co1 Ni1", {"test_type": "T"}, ["unseen_condition"]),
    ("q6", "Co1 Ni1", {"test_temperature": 900.0}, ["unseen_condition"]),
    ("q7", "Co9 Ni1", {}, ["fraction_out_of_range"]),
    ("q8", "Co2 Ni1 W1", {"test_temperature": 900.0}, ["unseen_element", "unseen_condition"]),
    ("q9", "B1 Co8 Ni1 W2", {"processing": "POWDER"},
     ["unseen_element", "untested_element", "unseen_condition", "fraction_out_of_range"]),
]


def test_four_flags_and_three_states(reference):
    rows = frame([{"record_id": r, **extra} for r, _, extra, _ in CASES])
    elements = record_elements({r: f for r, f, _, _ in CASES})
    out = coverage_status(rows, elements, reference, TOY_DICT, strong_min_flags=2).set_index(rows["record_id"])
    for record_id, _, _, flags in CASES:
        got = out.loc[record_id, "coverage_flags"]
        assert (got.split(";") if isinstance(got, str) else []) == flags, record_id
        assert out.loc[record_id, "coverage_status"] == COVERAGE_STATES[min(len(flags), 2)], record_id
    assert out.loc["q2", "unseen_elements"] == "W" and pd.isna(out.loc["q1", "unseen_elements"])
    assert set(COVERAGE_FLAGS) == set(CASES[-1][3])


def test_strong_threshold_comes_from_the_config(reference):
    rows = frame([{"record_id": "q8", "test_temperature": 900.0}])
    elements = record_elements({"q8": "Co2 Ni1 W1"})
    assert coverage_status(rows, elements, reference, TOY_DICT, 3)["coverage_status"].item() == "Partial extrapolation"
    assert [coverage_label(n, 2) for n in range(5)] == [COVERAGE_STATES[0], COVERAGE_STATES[1]] + [COVERAGE_STATES[2]] * 3


def test_missing_temperature_is_an_unseen_condition(reference):
    rows = frame([{"record_id": "q1", "test_temperature": np.nan}])
    out = coverage_status(rows, record_elements({"q1": "Co1 Ni1"}), reference, TOY_DICT, 2)
    assert out["coverage_flags"].item() == "unseen_condition"


def test_elements_outside_the_dictionary_are_rejected(reference):
    rows = frame([{"record_id": "q1"}])
    with pytest.raises(ValueError, match="not in the element dictionary"):
        coverage_status(rows, record_elements({"q1": "Co1 Fe1"}), reference, TOY_DICT, 2)


# ------------------------------------------------------------- real data


EXCLUDED_INPUTS = {
    "record_id", "raw_row", "formula", "comp_key", "system_key", "group_id", "doi", "ref_id", "year", "title",
    "base_status", "base_source", "reference_record_id", "n_reference_candidates",
    "microstructure", "phase_class", "grain_size_um", "density_exp", "o_wppm", "n_wppm", "c_wppm",
    "elongation_plastic", "density_calc_src", "e_calc_src", "ref_within_key_sd", "same_input_multi",
    "y", "hv", "ys", "uts", "elongation", "e_exp", "role", "cv_fold",
}


def test_real_data_feature_invariants(prepared):
    root, cfg = prepared["root"], prepared["cfg"]
    for task_id, info in prepared["tasks"].items():
        task = cfg["tasks"][task_id]
        dataset = read_csv(root / info["dataset_file"])
        groups = info["feature_groups"]
        assert groups["original"] == info["input_columns"]
        assert list(groups)[:2] == ["original", "grouped"]
        used = {c for columns in groups.values() for c in columns}
        assert used <= set(dataset.columns) and not used & EXCLUDED_INPUTS
        if task["base"] is not None:
            assert all("base_y" in columns for columns in groups.values())
        if task["base"] == "physics_rom_e":
            assert "d_e_rom" not in used
        assert ("d_homologous_t" in used) == ("test_temperature" in task["condition_inputs"])
        assert not any(c.startswith("x_") for c in groups["grouped"])
        if not info["modeling_ready"]:
            continue
        classes, reference = info["element_classes"], info["coverage_reference"]
        named = classes["testable"] + classes["untestable"] + classes["unlearned"]
        assert sorted(named) == reference["elements"] == sorted(classes["group_counts"])
        assert reference["untested_elements"] == sorted(classes["untestable"] + classes["unlearned"])
        assert dataset["coverage_status"].isin(COVERAGE_STATES).all()
        dev_flags = dataset.loc[dataset["role"] == "dev", "coverage_flags"].dropna()
        assert dev_flags.isin(["untested_element"]).all()   # the dev side is its own reference
