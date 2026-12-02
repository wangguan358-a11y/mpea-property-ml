"""`evaluate`: consistency checks, test evaluation, out-of-fold SHAP, export and the
separate-process load check.

Unit tests use small synthetic data. The slow tests train e_exp with light settings in a
temporary ROOT, then evaluate it; they check invariants only, never real-data numbers.
"""

import ast
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline

from mpeaml import SPEC_VERSION
from mpeaml import evaluate, export, paths, train
from mpeaml.config import resolve_config
from mpeaml.evaluation import (
    coverage_errors,
    int_columns,
    large_errors,
    major_minor,
    test_position as position_of,
)
from mpeaml.export import RunContext, record_stale, usability
from mpeaml.fileio import read_csv, read_joblib, read_json, write_joblib, write_json
from mpeaml.interpret import explain_fold, oof_shap, to_inputs
from mpeaml.models import fit_predict, full_params, make_scheme, nonstandard_components, predict_saved

TASK = "e_exp"
ELEMENTS = ("Al", "Co", "Cr", "Ni", "W")


@pytest.fixture(scope="module")
def cfg():
    base = resolve_config()
    raw = copy.deepcopy({k: v for k, v in base.items() if k != "config_name"})
    raw["modeling"]["rf_params"] = {"n_estimators": 15}
    raw["modeling"]["et_params"] = {"n_estimators": 15}
    raw["modeling"]["lgbm_untuned"] = {**raw["modeling"]["lgbm_untuned"], "n_estimators": 30}
    raw["modeling"]["gp"] = {**raw["modeling"]["gp"], "n_restarts_optimizer": 0}
    return resolve_config({**raw, "config_name": "test"})


def synthetic(n_groups=12, per_group=3, seed=1):
    """Development-like records: composition, a categorical input, a temperature, groups and folds.
    W is used by one group only, so the rare-column rule drops it in every fold."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        amounts = rng.uniform(0.5, 2.0, size=4)
        fractions = dict(zip(ELEMENTS[:4], amounts / amounts.sum(), strict=True))
        if g == 0:
            fractions = {**fractions, "W": 0.1}
        for _ in range(per_group):
            row = {f"x_{el}": float(fractions.get(el, 0.0)) for el in ELEMENTS}
            row.update(processing=str(rng.choice(["CAST", "WROUGHT"])), test_temperature=float(rng.uniform(20, 600)),
                       group_id=g, cv_fold=g % 3, record_id=f"r{len(rows) + 1:05d}")
            rows.append(row)
    frame = pd.DataFrame(rows)
    y = 300 + 500 * frame["x_Co"] - 200 * frame["x_Al"] + 30 * frame["processing"].eq("CAST") - 0.1 * frame["test_temperature"]
    columns = [*(f"x_{el}" for el in ELEMENTS), "processing", "test_temperature"]
    return frame, (y + rng.normal(0, 5, len(frame))).to_numpy(), columns


def scheme_for(model, cfg, columns):
    return make_scheme(model, "direct", "original", full_params(model, cfg["modeling"], 42), columns,
                       ["processing", "test_type"], 2, 42)


def fold_entry(scheme, frame, y):
    """Fold pipelines like train's fold_models.joblib: fold k is trained on cv_fold != k only."""
    pipelines = []
    for k in range(3):
        train_rows = np.flatnonzero(frame["cv_fold"].to_numpy() != k)
        res = fit_predict(scheme, frame.iloc[train_rows], y[train_rows], None, frame["group_id"].to_numpy()[train_rows],
                          frame.iloc[train_rows], None, keep_pipeline=True)
        pipelines.append(res["pipeline"])
    return {"scheme_id": f"{scheme['model']}|direct|original", "scheme": scheme, "fold_pipelines": pipelines,
            "roles": ["locked"]}


# ------------------------------------------------------------ unit level


def test_major_minor():
    assert major_minor("1.9.1") == (1, 9) and major_minor("4.7") == (4, 7)
    assert major_minor(None) is None and major_minor("dev") is None


def test_test_position_against_the_validation_fold_maes():
    folds = [1.0, 2.0, 3.0, 4.0]
    assert position_of(2.5, folds) == ("within_cv_range", 0.5)
    assert position_of(0.5, folds) == ("better_than_cv", 0.0)
    assert position_of(5.0, folds) == ("worse_than_cv", 1.0)
    assert position_of(4.0, folds) == ("within_cv_range", 1.0)


def predictions_frame():
    return pd.DataFrame({
        "record_id": [f"r{i:05d}" for i in range(1, 7)], "group_id": [1, 1, 2, 3, 3, 3],
        "comp_key": ["A", "A", "B", "C", "C", "C"], "actual": [10.0, 12, 20, 30, 31, 29],
        "predicted": [11.0, 12, 26, 30, 35, 29], "floor_prediction": [15.0] * 6,
        "coverage_status": ["In-domain", "In-domain", "Partial extrapolation", "Strong extrapolation",
                            "Strong extrapolation", "In-domain"],
        "prediction_source": "test",
    }).assign(abs_error=lambda f: (f["actual"] - f["predicted"]).abs(), formula=None, processing=None, test_type=None,
              test_temperature=None, doi=None, base_y=np.nan, coverage_flags=None)


def test_coverage_errors_keep_every_record():
    frame = predictions_frame()
    table = coverage_errors(frame)
    assert table["coverage_status"].tolist() == ["In-domain", "Partial extrapolation", "Strong extrapolation"]
    assert table["n_records"].sum() == len(frame)              # nothing dropped because of coverage
    assert table.loc[0, "mae"] == pytest.approx(frame.loc[[0, 1, 5], "abs_error"].mean())
    with pytest.raises(AssertionError):
        coverage_errors(frame.assign(coverage_status="unknown"))


def test_large_errors_and_the_worst_group():
    frame = predictions_frame()
    table, summary = large_errors(frame, n=2)
    assert table["record_id"].tolist() == ["r00003", "r00005"] and table["rank"].tolist() == [1, 2]
    assert summary["worst_group_id"] == 2 and summary["worst_group_share"] == pytest.approx(6 / 11)
    assert summary["abs_error_median"] == pytest.approx(frame["abs_error"].median())


def test_int_columns_write_counts_without_decimals():
    frame = int_columns(pd.DataFrame({"n_test_records": [64, None], "test_mae": [1.5, None]}))
    assert str(frame["n_test_records"].dtype) == "Int64" and frame["n_test_records"].isna().tolist() == [False, True]
    assert frame["test_mae"].dtype == float


def test_shap_of_one_hot_columns_is_summed_to_the_input_column():
    values = np.array([[1.0, 2.0, 3.0, 4.0]])
    sources = [("comp__x_Al", "x_Al", False), ("cat__processing_CAST", "processing", True),
               ("cat__processing_WROUGHT", "processing", True), ("cont__test_temperature", "test_temperature", False)]
    out, dropped = to_inputs(values, sources, ["x_Al", "x_W", "processing", "test_temperature"])
    assert out.tolist() == [[1.0, 0.0, 5.0, 4.0]] and dropped == ["x_W"]


@pytest.mark.parametrize("model", ["LinearRegression", "Ridge", "GP", "RF", "ExtraTrees", "LightGBM"])
def test_each_explainer_is_additive_on_preprocessed_columns(model, cfg):
    frame, y, columns = synthetic()
    scheme = scheme_for(model, cfg, columns)
    train_rows, val_rows = np.flatnonzero(frame["cv_fold"] != 0), np.flatnonzero(frame["cv_fold"] == 0)
    pipeline = fit_predict(scheme, frame.iloc[train_rows], y[train_rows], None, frame["group_id"].to_numpy()[train_rows],
                           frame.iloc[val_rows], None, keep_pipeline=True)["pipeline"]
    res = explain_fold(pipeline, scheme, frame.iloc[train_rows], frame.iloc[val_rows], n_background=5, seed=0)
    assert res["values"].shape == (len(val_rows), len(res["sources"]))
    assert np.allclose(res["t"], pipeline.predict(frame.iloc[val_rows][columns]))
    assert np.allclose(res["values"].sum(axis=1) + res["expected_value"], res["t"], atol=1e-6)
    if model == "GP":
        assert res["n_background"] == 5


def test_oof_shap_explains_each_fold_with_its_own_model(cfg):
    """Every development record is explained by the model of its fold (trained without its
    group); the rare W column (one group) is 0 in every fold and counted as dropped."""
    frame, y, columns = synthetic()
    entry = fold_entry(scheme_for("RF", cfg, columns), frame, y)
    result = oof_shap(entry, frame, n_background=5, seed=0)
    assert result["values"].shape == (len(frame), len(columns)) and result["record_id"] == frame["record_id"].tolist()
    for k, pipeline in enumerate(entry["fold_pipelines"]):
        rows = np.flatnonzero(frame["cv_fold"] == k)
        own = explain_fold(pipeline, entry["scheme"], frame.iloc[frame["cv_fold"].to_numpy() != k], frame.iloc[rows], 5, 0)
        assert np.allclose(result["values"][rows].sum(axis=1) + result["expected_value"][rows], own["t"])
    w = columns.index("x_W")
    assert result["dropped_folds"]["x_W"] == 3 and np.all(result["values"][:, w] == 0)
    assert result["additivity"]["passed"]


def test_usability_needs_every_condition():
    base = {"status": "evaluated", "export": {"path": "x"}, "load_check": {"status": "passed"},
            "test": {"beats_floor": True}, "locked_is_control": False, "evaluation_scope": "internal_holdout"}
    assert usability(base) == (True, [])
    assert not usability({**base, "test": {"beats_floor": False}})[0]
    assert not usability({**base, "test": None, "evaluation_scope": "exploratory_cv"})[0]
    assert not usability({**base, "locked_is_control": True})[0]
    assert not usability({**base, "load_check": {"status": "failed"}})[0]
    assert usability({"status": "check_failed", "reason": "samples: differ"}) == (False, ["samples: differ"])


def test_stale_files_are_listed_and_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    old = [tmp_path / "runs" / "hv" / "evaluation.json", tmp_path / "models" / "hv" / "model_bundle.joblib"]
    new = tmp_path / "runs" / "e_exp" / "evaluation.json"
    for path in (*old, new):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
    ctx = RunContext("R2", "now", "test", None, "c", {})
    record = record_stale([new], ["e_exp"], ctx)
    assert sorted(f["path"] for f in record["files"]) == ["models/hv/model_bundle.joblib", "runs/hv/evaluation.json"]
    assert all(p.is_file() for p in old)                       # never deleted
    manifest = read_json(tmp_path / "runs" / export.OUTPUTS_FILE)["files"]
    assert manifest["runs/e_exp/evaluation.json"] == "R2"


def run_check_script(tmp_path, bundles):
    """Run the generated independent check on `bundles` {task_id: bundle dict} with python -I."""
    script = tmp_path / "check.py"
    script.write_text(export.INDEPENDENT_CHECK_SOURCE, encoding="utf-8")
    tasks = []
    for task_id, (bundle, rows, columns, expected) in bundles.items():
        write_joblib(bundle, tmp_path / f"{task_id}.joblib")
        tasks.append({"task_id": task_id, "bundle": f"{task_id}.joblib", "run_id": "R1", "columns": columns,
                      "rows": rows, "base_y": None, "expected": expected})
    write_json({"run_id": "R1", "tasks": tasks}, tmp_path / "inputs.json")
    subprocess.run([sys.executable, "-I", str(script), "inputs.json", "result.json"], cwd=tmp_path, check=True)
    return read_json(tmp_path / "result.json")


def test_independent_check_script_runs_isolated_and_blocks_mpeaml(cfg, tmp_path):
    frame, y, columns = synthetic()
    scheme = scheme_for("LightGBM", cfg, columns)
    res = fit_predict(scheme, frame, y, None, frame["group_id"], frame, None, keep_pipeline=True)
    rows = frame[columns].head(4).astype(object).to_numpy().tolist()
    expected = res["pred"][:4].tolist()
    clean = {"pipeline": res["pipeline"], "scheme": scheme, "run_id": "R1"}
    assert nonstandard_components(clean) == []
    tainted = {**clean, "extra": RunContext("R1", "now", "test", None, "c", {})}   # an mpeaml class inside
    result = run_check_script(tmp_path, {"clean": (clean, rows, columns, expected),
                                         "tainted": (tainted, rows, columns, expected)})
    by_task = {r["task_id"]: r for r in result["tasks"]}
    assert result["isolated_mode"] and not result["mpeaml_loaded"]
    assert by_task["clean"]["status"] == "passed" and by_task["clean"]["max_abs_diff"] == 0.0
    assert by_task["tainted"]["status"] == "load_error" and "mpeaml" in by_task["tainted"]["error"]
    assert set(result["versions"]) == {"python", "numpy", "pandas", "scikit-learn", "lightgbm", "shap", "joblib"}
    imported = set()
    for node in ast.walk(ast.parse(export.INDEPENDENT_CHECK_SOURCE)):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module.split(".")[0])
    assert imported == {"importlib", "json", "platform", "sys", "joblib", "lightgbm", "numpy", "pandas", "sklearn"}


# ------------------------------------------------------------ end to end


def light_config(cfg):
    raw = copy.deepcopy({k: v for k, v in cfg.items() if k != "config_name"})
    modeling = raw["modeling"]
    modeling.update(repeats=1, rf_params={"n_estimators": 20}, et_params={"n_estimators": 20},
                    ridge_alphas={"log10_min": -3.0, "log10_max": 3.0, "num": 5},
                    learning_curve={"enabled": False, "repeats": 1})
    modeling["optuna"] = {**modeling["optuna"], "trials": 3}
    modeling["lgbm_untuned"] = {**modeling["lgbm_untuned"], "n_estimators": 50}
    modeling["gp"] = {**modeling["gp"], "n_restarts_optimizer": 0}
    return resolve_config({**raw, "config_name": "evaluate_test"})


@pytest.fixture(scope="module")
def trained_root(prepared, tmp_path_factory):
    """A ROOT with prepare outputs and e_exp trained by `train` with light settings."""
    info = prepared["tasks"][TASK]
    if not info["modeling_ready"] or not info["split"]["n_test_records"]:
        pytest.skip(f"{TASK} has no test set in this data")
    root = tmp_path_factory.mktemp("evaluate_root")
    shutil.copytree(prepared["root"] / "data" / "processed", root / "data" / "processed")
    for task_id in prepared["tasks"]:
        shutil.copytree(prepared["root"] / "runs" / task_id, root / "runs" / task_id)
    cfg = light_config(prepared["cfg"])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(paths, "ROOT", root)
        train.run(cfg, [TASK])
    return {"root": root, "cfg": cfg, "info": info}


def copy_root(trained_root, tmp_path) -> Path:
    root = tmp_path / "root"
    shutil.copytree(trained_root["root"], root)
    return root


FIT_METHODS = (Pipeline, LGBMRegressor, RandomForestRegressor, ExtraTreesRegressor, GaussianProcessRegressor,
               Ridge, LinearRegression, DummyRegressor)


@pytest.fixture(scope="module")
def evaluated(trained_root, tmp_path_factory):
    """evaluate on the trained root with every model fit method disabled (evaluate never fits)."""
    root = tmp_path_factory.mktemp("evaluated") / "root"
    shutil.copytree(trained_root["root"], root)

    def refuse(*args, **kwargs):
        raise AssertionError("evaluate must not fit a model")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(paths, "ROOT", root)
        for cls in FIT_METHODS:
            patch.setattr(cls, "fit", refuse)
        record = evaluate.run(trained_root["cfg"], [TASK, "hv"])
    return {"root": root, "record": record, "dataset": read_csv(root / trained_root["info"]["dataset_file"])}


@pytest.mark.slow
def test_evaluate_checks_test_and_exports(evaluated):
    record, root = evaluated["record"], evaluated["root"]
    task = record["tasks"][TASK]
    assert task["status"] == "evaluated" and set(task["consistency_checks"].values()) == {"passed"}
    assert task["repro_check"] == "passed" and task["load_check"] == "passed"
    assert record["independent_check"]["isolated_mode"] and not record["independent_check"]["mpeaml_loaded"]
    evaluation = read_json(root / "runs" / TASK / "evaluation.json")
    assert task["usable"] == (evaluation["test"]["beats_floor"] and evaluation["scheme"]["model"] not in ("Mean", "Base"))
    assert record["tasks"]["hv"]["status"] == "not_trained" and not record["tasks"]["hv"]["usable"]
    layer1 = read_csv(root / "runs" / "all_targets" / "metrics_layer1.csv").set_index("task_id")
    assert sorted(layer1.index) == sorted([TASK, "hv"]) and layer1.loc["hv", "status"] == "not_trained"
    assert pd.isna(layer1.loc["hv", "test_mae"])                # no results are invented for hv
    assert layer1.loc[TASK, "test_mae"] == pytest.approx(evaluation["test"]["metrics"]["mae"])


@pytest.mark.slow
def test_test_records_are_evaluated_once_and_never_explained(evaluated):
    dataset, root = evaluated["dataset"], evaluated["root"]
    test_ids = set(dataset.loc[dataset["role"].eq("test"), "record_id"])
    dev_ids = dataset.loc[dataset["role"].eq("dev"), "record_id"].tolist()
    tables = root / "runs" / TASK / "tables"
    predictions = read_csv(tables / "test_predictions.csv")
    assert set(predictions["record_id"]) == test_ids and predictions["prediction_source"].eq("test").all()
    shap_values = read_csv(tables / "shap_values.csv")
    assert not set(shap_values["record_id"]) & test_ids
    if len(shap_values):
        assert sorted(set(shap_values["record_id"])) == sorted(dev_ids)
    long = read_joblib(root / "runs" / export.ALL_TARGETS_FILE)["predictions"]
    assert not long.duplicated(["task_id", "record_id"]).any()
    assert set(long.loc[long["prediction_source"].eq("test"), "record_id"]) == test_ids
    assert long.loc[long["prediction_source"].eq("development_oof"), "record_id"].tolist() == dev_ids
    coverage = read_csv(tables / "coverage_errors.csv")
    assert coverage["n_records"].sum() == len(test_ids)
    # permutation importance: the validation folds cover the development records only
    folds = read_csv(tables / "perm_importance_folds.csv")
    if len(folds):
        assert folds.drop_duplicates("fold")["n_val_records"].sum() == len(dev_ids)
        evaluation = read_json(root / "runs" / TASK / "evaluation.json")
        assert evaluation["importance"]["status"] == "done" and "test records are not used" in \
            evaluation["importance"]["records"]


@pytest.mark.slow
def test_bundle_is_the_final_model_and_standard(evaluated):
    root = evaluated["root"]
    bundle = read_joblib(root / "models" / TASK / export.BUNDLE_FILE)
    final = read_joblib(root / "runs" / TASK / "final_model.joblib")
    assert nonstandard_components(bundle) == [] and bundle["scheme"] == final["scheme"]
    assert bundle["run_id"] == evaluated["record"]["run_id"] and bundle["spec_version"] == SPEC_VERSION
    dev = evaluated["dataset"].loc[lambda d: d["role"].eq("dev")].reset_index(drop=True)
    base = dev["base_y"].to_numpy(dtype=float)
    assert np.array_equal(predict_saved(bundle["scheme"], bundle["pipeline"], dev, base),
                          predict_saved(final["scheme"], final["pipeline"], dev, base))
    card = (root / "models" / TASK / export.CARD_FILE).read_text(encoding="utf-8")
    assert card.count("\n## ") == 8 and "systematic differences between publications" in card
    assert (root / "runs" / export.CHECK_SCRIPT).is_file()


@pytest.mark.slow
def test_a_failed_check_stops_the_task_and_records_why(trained_root, tmp_path):
    root = copy_root(trained_root, tmp_path)
    path = root / "runs" / TASK / "selection.json"
    selection = read_json(path)
    selection["selection_fold_mae"] = [v + 1.0 for v in selection["selection_fold_mae"]]
    write_json(selection, path)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(paths, "ROOT", root)
        record = evaluate.run(trained_root["cfg"], [TASK])
    task = record["tasks"][TASK]
    assert task["status"] == "check_failed" and task["consistency_checks"]["stability_record"] == "failed"
    assert task["consistency_checks"]["load_reproduction"] == "not_run" and not task["usable"]
    assert not (root / "models" / TASK / export.BUNDLE_FILE).exists()
    assert record["independent_check"]["status"] == "not_run"


@pytest.mark.slow
def test_missing_model_files_fail_the_task_without_stopping_the_run(trained_root, tmp_path):
    root = copy_root(trained_root, tmp_path)
    (root / "runs" / TASK / "fold_models.joblib").unlink()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(paths, "ROOT", root)
        record = evaluate.run(trained_root["cfg"], [TASK])
    task = record["tasks"][TASK]
    assert task["status"] == "check_failed" and task["consistency_checks"]["selection_record"] == "failed"
    assert "fold_models.joblib is missing" in task["reason"] and (root / "runs" / "deliverables.json").is_file()


@pytest.mark.slow
def test_files_not_rewritten_are_recorded_as_stale(evaluated, trained_root, tmp_path):
    root = tmp_path / "root"
    shutil.copytree(evaluated["root"], root)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(paths, "ROOT", root)
        evaluate.run(trained_root["cfg"], ["hv"])
    stale = read_json(root / "runs" / export.STALE_FILE)
    listed = {f["path"] for f in stale["files"]}
    assert f"models/{TASK}/{export.BUNDLE_FILE}" in listed and f"runs/{TASK}/evaluation.json" in listed
    assert (root / "models" / TASK / export.BUNDLE_FILE).is_file()      # listed, not deleted
    assert all(f["last_written_run_id"] == evaluated["record"]["run_id"] for f in stale["files"]
               if f["path"].startswith(f"runs/{TASK}/"))
    assert json.loads((root / "runs" / "deliverables.json").read_text(encoding="utf-8"))["usable_tasks"] == []
