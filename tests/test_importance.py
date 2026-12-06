"""Permutation importance, feature effects and the hypothesis matching rule.

Synthetic data only: a known function of the inputs, fold pipelines trained like train's
fold_models.joblib. Checks the invariants (families, determinism, development records only,
directions) and the matching rule; no real-data number is fixed here.
"""

import copy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mpeaml import hypotheses as hy
from mpeaml.config import resolve_config
from mpeaml.importance import (
    FAMILIES,
    ale_curve,
    base_gap,
    direction_of,
    families,
    family_of,
    level_effects,
    permutation_importance,
    task_importance,
)
from mpeaml.models import fit_predict, full_params, make_scheme

COLUMNS = ["x_Al", "x_Co", "x_Ni", "xcat_tm_3d", "d_vec", "processing", "test_temperature"]


@pytest.fixture(scope="module")
def cfg():
    base = resolve_config()
    raw = copy.deepcopy({k: v for k, v in base.items() if k != "config_name"})
    raw["modeling"]["rf_params"] = {"n_estimators": 30}
    return resolve_config({**raw, "config_name": "test"})


def synthetic(n_groups=30, per_group=2, seed=3):
    """y rises with x_Al, falls with d_vec, CAST is higher than WROUGHT; x_Ni does nothing."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        al, co = rng.uniform(0.0, 0.3), rng.uniform(0.1, 0.4)
        ni = 1.0 - al - co
        for _ in range(per_group):
            rows.append({"x_Al": al, "x_Co": co, "x_Ni": ni, "xcat_tm_3d": co + ni, "d_vec": rng.uniform(5, 9),
                         "processing": str(rng.choice(["CAST", "WROUGHT"])), "test_temperature": 25.0,
                         "group_id": g, "cv_fold": g % 3, "record_id": f"r{len(rows) + 1:05d}",
                         "system_key": "Al-Co-Ni" if g % 2 else "Co-Hf-Nb-Ni-Ta-Ti-Zr"})
    frame = pd.DataFrame(rows)
    y = 200 + 800 * frame["x_Al"] - 40 * frame["d_vec"] + 50 * frame["processing"].eq("CAST")
    frame["y"] = y + rng.normal(0, 3, len(frame))
    return frame


def fold_entry(scheme, frame):
    pipelines = []
    y = frame["y"].to_numpy()
    for k in range(3):
        rows = np.flatnonzero(frame["cv_fold"].to_numpy() != k)
        res = fit_predict(scheme, frame.iloc[rows], y[rows], None, frame["group_id"].to_numpy()[rows],
                          frame.iloc[rows], None, keep_pipeline=True)
        pipelines.append(res["pipeline"])
    return {"scheme_id": "RF|direct|original", "scheme": scheme, "fold_pipelines": pipelines}


@pytest.fixture(scope="module")
def fitted(cfg):
    frame = synthetic()
    scheme = make_scheme("RF", "direct", "original", full_params("RF", cfg["modeling"], 42), COLUMNS,
                         ["processing", "test_type"], 1, 42)
    entry = fold_entry(scheme, frame)
    y = frame["y"].to_numpy()
    final = fit_predict(scheme, frame, y, None, frame["group_id"].to_numpy(), frame, None, keep_pipeline=True)["pipeline"]
    return {"frame": frame, "scheme": scheme, "entry": entry, "final": final}


def test_family_of_each_column():
    assert family_of("x_Al") == "x" and family_of("xcat_tm_3d") == "xcat" and family_of("d_vec") == "d"
    assert family_of("d_homologous_t") == "test_conditions" and family_of("test_type") == "test_conditions"
    assert family_of("test_temperature") == "test_conditions" and family_of("processing") == "processing"
    assert family_of("base_y") == "base_y"
    groups = families(COLUMNS)
    assert list(groups) == [f for f in FAMILIES if f in groups]
    assert groups["x"] == ["x_Al", "x_Co", "x_Ni"] and groups["test_conditions"] == ["test_temperature"]


def test_permutation_importance_finds_the_used_columns_and_is_deterministic(fitted):
    frame, entry = fitted["frame"], fitted["entry"]
    first = permutation_importance(entry, frame, False, "HV", n_repeats=5, seed=0)
    second = permutation_importance(entry, frame, False, "HV", n_repeats=5, seed=0)
    pd.testing.assert_frame_equal(first["features"], second["features"])
    features = first["features"].set_index("name")
    assert features.loc["x_Al", "mean"] > 0 and features.loc["d_vec", "mean"] > 0
    assert features.loc["test_temperature", "mean"] == pytest.approx(0.0)        # constant column
    assert features.loc["x_Al", "mean"] > features.loc["x_Ni", "mean"]
    assert (features["n_folds"] == 3).all() and features["rank"].tolist() == list(range(1, len(features) + 1))
    assert features["positive"].equals(features["mean_minus_sd"] > 0)
    fams = first["families"].set_index("name")
    assert set(fams.index) == {"x", "xcat", "d", "processing", "test_conditions"}
    assert fams.loc["x", "n_columns"] == 3
    folds = first["folds"]
    # every validation record of every fold, development records only
    per_fold = folds.drop_duplicates("fold").set_index("fold")["n_val_records"]
    assert per_fold.sum() == len(frame)


def test_direction_of_curves():
    assert direction_of([0, 1, 2, 3]) == "increasing"
    assert direction_of([3, 2, 2.1, 0]) == "decreasing"
    assert direction_of([0, 3, 0]) == "non-monotonic"
    assert direction_of([1, 1, 1]) == "flat"


def test_ale_and_level_effects_follow_the_known_function(fitted):
    frame, scheme, final = fitted["frame"], fitted["scheme"], fitted["final"]
    al = ale_curve(scheme, final, frame, None, "x_Al", 8)
    vec = ale_curve(scheme, final, frame, None, "d_vec", 8)
    assert direction_of(al["effect"]) == "increasing" and direction_of(vec["effect"]) == "decreasing"
    weights = al["n_records"].to_numpy()[1:]
    mids = (al["effect"].to_numpy()[:-1] + al["effect"].to_numpy()[1:]) / 2
    assert np.average(mids, weights=weights) == pytest.approx(0.0, abs=1e-9)        # centred
    levels = level_effects(scheme, final, frame, None, "processing").set_index("level")["effect"]
    assert levels["CAST"] > levels["WROUGHT"]


def test_task_importance_uses_development_records_only(fitted, cfg):
    frame = fitted["frame"]
    test = frame.iloc[:4].assign(y=np.nan)          # a test frame that must never be read
    task = SimpleNamespace(
        task_id="hv", info={"unit": "HV"}, has_base=False, dev=frame, test=test,
        selection={"scheme": fitted["scheme"], "scheme_id": "RF|direct|original"},
        fold_models={"RF|direct|original": fitted["entry"]}, final_model={"pipeline": fitted["final"]},
    )
    result = task_importance(task, {"n_repeats": 3, "top_n": 3, "ale_bins": 6})
    assert result["status"] == "done"
    table = result["table"]
    assert set(table["kind"]) == {"feature", "family"}
    top = table.loc[table["kind"].eq("feature")].head(3)
    assert top["direction"].notna().all()
    assert set(result["effects"]["feature"]) == set(top["name"])
    assert result["summary"]["base_gap"] is None and result["base_gap"].empty
    control = task_importance(SimpleNamespace(**{**vars(task), "selection": {
        "scheme": {**fitted["scheme"], "model": "Mean"}, "scheme_id": "Mean|none|none"}}), {"n_repeats": 3, "top_n": 3,
                                                                                              "ale_bins": 6})
    assert control["status"] == "locked_is_control" and control["table"].empty


def test_base_gap_overall_and_element_sets():
    frame = pd.DataFrame({"y": [90.0, 110.0, 80.0], "base_y": [100.0, 100.0, 100.0], "group_id": [1, 2, 3],
                          "system_key": ["Hf-Nb-Ta-Ti-Zr", "Co-Cr-Ni", "Al-Hf-Nb-Ta-Ti-Zr"]})
    table, overall = base_gap(frame)
    assert overall["mean_diff"] == pytest.approx(-20.0 / 3) and overall["share_below_base"] == pytest.approx(2 / 3)
    hf = overall["element_sets"]["Hf-Nb-Ta-Ti-Zr"]
    assert hf["n_records"] == 2 and hf["mean_diff"] == pytest.approx(-15.0)
    assert table["n_records"].sum() == 3


# ------------------------------------------------------------ hypotheses


def test_classify_against_the_library():
    assert hy.classify("hv", "d_dchi", "increasing", {})[0] == "matched"
    assert hy.classify("hv", "d_dchi", "decreasing", {})[0] == "contrary"
    assert hy.classify("hv", "d_vec", "non-monotonic", {})[0] == "non_monotonic"
    assert hy.classify("elong_t", "x_Al", "non-monotonic", {})[0] == "matched"     # step allowed by the library
    assert hy.classify("hv", "xcat_tm_3d", "decreasing", {}) == ("no_entry", None)
    assert hy.classify("hv", "processing", "categorical", {"POWDER": 5, "CAST": -1, "WROUGHT": 1, "ANNEAL": 0})[0] == "matched"
    assert hy.classify("hv", "processing", "categorical", {"POWDER": -5, "CAST": 1})[0] == "contrary"
    assert hy.classify("hv", "processing", "categorical", {"OTHER": 1})[0] == "not_checkable"
    assert hy.classify("ys", "test_type", "categorical", {})[0] == "matched"          # note: any direction
    assert hy.confounder("x_Hf") == "composition" and hy.confounder("test_type") == "test_type"


def test_every_reference_is_used_and_has_a_doi():
    used = {k for h in hy.LIBRARY for k in h.refs}
    assert used == set(hy.REFERENCES)
    assert all(r["doi"].startswith("10.") for r in hy.REFERENCES.values())


def _summary(rows, families_rows):
    return {"top_features": rows, "families": families_rows}


def test_interpret_writes_two_or_three_sentences_and_only_reads_positive_columns():
    labels = {"x": {"en": "element fractions"}, "d": {"en": "descriptors"}, "processing": {"en": "processing"}}
    rows = [
        {"name": "d_dchi", "rank": 1, "mean": 10.0, "sd": 2.0, "positive": True, "direction": "increasing"},
        {"name": "xcat_tm_3d", "rank": 2, "mean": 8.0, "sd": 1.0, "positive": True, "direction": "decreasing"},
        {"name": "x_Cu", "rank": 3, "mean": 5.0, "sd": 9.0, "positive": False, "direction": "decreasing"},
    ]
    fams = [{"name": "d", "mean": 20.0, "sd": 2.0, "positive": True},
            {"name": "x", "mean": 1.0, "sd": 3.0, "positive": False}]
    text = hy.interpret("hv", "HV", _summary(rows, fams), None, labels)
    assert 2 <= len(text) <= 3
    joined = " ".join(text)
    assert "d_dchi" in joined and "xcat_tm_3d" in joined and "x_Cu" not in joined
    assert hy.REASON_LABEL in joined
    none = hy.interpret("hv", "HV", _summary([{**rows[2]}], [{**fams[1]}]), None, labels)
    assert hy.REASON_LABEL not in " ".join(none)


def test_unadopted_columns_are_explained_in_the_report_and_the_readme():
    """A non-monotonic or opposite column gets a reason clause in the report sentences and a short note in
    the README cell; the two use separate texts (a shared name once broke the report of `hv`)."""
    labels = {"d": {"en": "descriptors", "ja": "記述子"}}
    rows = [
        {"name": "d_vec", "rank": 1, "mean": 35.0, "sd": 6.0, "positive": True, "direction": "non-monotonic"},
        {"name": "d_dchi", "rank": 2, "mean": 20.0, "sd": 5.0, "positive": True, "direction": "decreasing"},
        {"name": "d_delta", "rank": 3, "mean": 10.0, "sd": 2.0, "positive": True, "direction": "flat"},
    ]
    fams = [{"name": "d", "mean": 60.0, "sd": 5.0, "positive": True}]
    joined = " ".join(hy.interpret("hv", "HV", _summary(rows, fams), None, labels))
    assert "non-monotonic, so the library direction is not adopted" in joined
    assert "no effect along the column, so nothing is adopted" in joined
    assert "d_dchi" in joined
    for lang in ("en", "ja"):
        _, cell = hy.readme_cells("hv", _summary(rows, fams), None, labels, lang=lang)
        assert cell.startswith("`d_vec`") and hy.TOP_NOTE["non_monotonic"][lang] in cell


def test_every_library_entry_has_a_short_readme_label():
    assert set(hy.SHORT) == set(hy.SHORT_JA) == {h.key for h in hy.LIBRARY}
    assert all(0 < len(text) <= 60 for text in hy.SHORT.values())


def test_readme_cells_read_positive_columns_and_merge_a_shared_reason():
    labels = {"test_conditions": {"en": "test conditions"}, "d": {"en": "descriptors"}, "x": {"en": "element fractions"}}
    rows = [
        {"name": "d_homologous_t", "rank": 1, "mean": 9.0, "sd": 1.0, "positive": True, "direction": "decreasing"},
        {"name": "test_temperature", "rank": 2, "mean": 8.0, "sd": 1.0, "positive": True, "direction": "decreasing"},
        {"name": "d_tm", "rank": 3, "mean": 4.0, "sd": 9.0, "positive": False, "direction": "increasing"},
    ]
    fams = [{"name": "d", "mean": 5.0, "sd": 1.0, "positive": True},
            {"name": "test_conditions", "mean": 20.0, "sd": 2.0, "positive": True},
            {"name": "x", "mean": 1.0, "sd": 3.0, "positive": False}]
    families, matched = hy.readme_cells("ys_ht", _summary(rows, fams), None, labels)
    assert families == "test conditions > descriptors"                         # largest first, positive only
    assert matched.count(hy.SHORT["ysht-temperature"]) == 1                    # one reason for both columns
    assert "d_homologous_t" in matched and "test_temperature" in matched and "d_tm" not in matched
    assert hy.readme_cells("ys_ht", _summary([rows[2]], [fams[2]]), None, labels) == (
        "none clears mean − SD > 0", "none of the top columns")
