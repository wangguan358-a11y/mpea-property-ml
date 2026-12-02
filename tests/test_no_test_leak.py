"""`train` never loads or uses test records.

Passing a record with role == "test" stops train; when reading dataset.csv the test rows are
skipped by the reader (never parsed); and nothing train writes refers to a test record or group.
"""

import copy
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mpeaml import paths, train
from mpeaml.config import resolve_config
from mpeaml.fileio import read_csv, read_joblib, read_json, write_csv, write_json
from mpeaml.models import nonstandard_components, predict_saved
from mpeaml.selection import HoldoutRecordError, make_task_data, require_dev_only

TASK = "e_exp"   # the smallest task: quick to train


def light_config(cfg):
    """`cfg` with small modeling settings (prepare-related sections unchanged)."""
    raw = copy.deepcopy({k: v for k, v in cfg.items() if k != "config_name"})
    modeling = raw["modeling"]
    modeling.update(repeats=1, rf_params={"n_estimators": 20}, et_params={"n_estimators": 20},
                    ridge_alphas={"log10_min": -3.0, "log10_max": 3.0, "num": 5},
                    learning_curve={"enabled": True, "repeats": 1})
    modeling["optuna"] = {**modeling["optuna"], "trials": 3}
    modeling["lgbm_untuned"] = {**modeling["lgbm_untuned"], "n_estimators": 50}
    modeling["gp"] = {**modeling["gp"], "n_restarts_optimizer": 0}
    return resolve_config({**raw, "config_name": "leak_test"})


def small_task():
    """task.json-like info, dataset.csv-like rows (4 development groups, 2 test groups) and folds."""
    groups = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    ids = [f"r{i:05d}" for i in range(1, len(groups) + 1)]
    role = ["dev"] * 8 + ["test"] * 4
    cv_fold = [0, 0, 1, 1, 0, 0, 1, 1] + [None] * 4
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({
        "record_id": ids, "comp_key": [f"C{g}" for g in groups], "system_key": [f"S{g % 2}" for g in groups],
        "doi": [f"d{g % 3}" for g in groups], "group_id": groups, "role": role,
        "cv_fold": pd.array(cv_fold, dtype="Int64"), "y": rng.uniform(100, 500, len(groups)),
        "x_Al": rng.uniform(0, 0.3, len(groups)), "x_Co": rng.uniform(0, 0.3, len(groups)),
        "processing": ["CAST", "WROUGHT"] * 6, "ref_within_key_sd": np.nan, "same_input_multi": False,
    })
    folds = pd.DataFrame({"record_id": ids[:8], "rep": 0, "fold": cv_fold[:8]})
    info = {
        "task_id": "hv", "feature_groups": {"original": ["x_Al", "x_Co", "processing"]}, "base_rule": None,
        "categorical_inputs": ["processing"], "split": {"n_unique_partitions": 1, "n_folds": 2},
    }
    return info, frame, folds


# ------------------------------------------------------------ unit level


def test_require_dev_only_stops_on_test_records():
    frame = pd.DataFrame({"record_id": ["r00001", "r00002"], "role": ["dev", "test"], "cv_fold": [0, None]})
    with pytest.raises(HoldoutRecordError, match="r00002"):
        require_dev_only(frame)
    require_dev_only(frame.iloc[:1])
    with pytest.raises(HoldoutRecordError):
        require_dev_only(frame.assign(role="dev"))       # no cv_fold: not a development record
    with pytest.raises(HoldoutRecordError):
        require_dev_only(frame.drop(columns="role"))


def test_task_data_refuses_test_records():
    cfg = resolve_config()
    info, frame, folds = small_task()
    with pytest.raises(HoldoutRecordError, match="not development records"):
        make_task_data(info, frame, folds, cfg)
    data = make_task_data(info, frame.loc[frame["role"].eq("dev")], folds, cfg)
    assert data.dev["record_id"].tolist() == frame.loc[frame["role"].eq("dev"), "record_id"].tolist()
    data.dev = frame                                      # a test record slipped in after loading
    with pytest.raises(HoldoutRecordError):
        train.train_task(data, cfg)


def test_reading_dataset_never_parses_test_rows(tmp_path):
    info, frame, folds = small_task()
    poisoned = frame.astype({"y": object, "x_Al": object})
    poisoned.loc[poisoned["role"].eq("test"), ["y", "x_Al"]] = "LEAK"
    path = write_csv(poisoned, tmp_path / "dataset.csv")
    assert read_csv(path)["y"].dtype == object             # a full read would see the poison
    skeleton = read_csv(path, usecols=list(train.SKELETON_COLUMNS))
    assert sorted(skeleton.columns) == sorted(train.SKELETON_COLUMNS)
    dev = train.read_dev_records(path, skeleton)
    assert dev["record_id"].tolist() == frame.loc[frame["role"].eq("dev"), "record_id"].tolist()
    assert pd.api.types.is_float_dtype(dev["y"]) and pd.api.types.is_float_dtype(dev["x_Al"])
    assert not dev.isin(["LEAK"]).any().any()


# ------------------------------------------------------------ end to end


def copy_task(prepared, root: Path, task_id: str = TASK) -> None:
    shutil.copytree(prepared["root"] / "data" / "processed", root / "data" / "processed")
    source = prepared["root"] / "runs" / task_id
    (root / "runs" / task_id).mkdir(parents=True)
    for name in ("task.json", "dataset.csv", "folds.csv", "eligibility.csv"):
        shutil.copyfile(source / name, root / "runs" / task_id / name)


@pytest.fixture(scope="module")
def trained(prepared, tmp_path_factory):
    """train on the prepared e_exp task in its own ROOT, recording every CSV that train reads."""
    info = prepared["tasks"][TASK]
    if not info["modeling_ready"] or not info["split"]["n_test_records"]:
        pytest.skip(f"{TASK} has no test set in this data")
    root = tmp_path_factory.mktemp("train_root")
    copy_task(prepared, root)
    cfg = light_config(prepared["cfg"])
    reads = []
    original = train.read_csv

    def recording(path, *args, **kwargs):
        frame = original(path, *args, **kwargs)
        reads.append((Path(path).name, frame))
        return frame

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(paths, "ROOT", root)
        patch.setattr(train, "read_csv", recording)
        summary = train.run(cfg, [TASK])
    dataset = read_csv(root / info["dataset_file"])       # the test may look at everything
    return {"root": root, "info": info, "summary": summary, "reads": reads, "dataset": dataset,
            "folder": root / "runs" / TASK}


@pytest.mark.slow
def test_train_reads_only_development_records(trained):
    dataset = trained["dataset"]
    test_ids = set(dataset.loc[dataset["role"].eq("test"), "record_id"])
    dev_ids = set(dataset.loc[dataset["role"].eq("dev"), "record_id"])
    reads = [frame for name, frame in trained["reads"] if name == "dataset.csv"]
    assert test_ids and reads
    full = [frame for frame in reads if "y" in frame.columns]
    assert len(full) == 1 and set(full[0]["record_id"]) == dev_ids
    for frame in reads:
        if set(frame["record_id"]) & test_ids:            # only split metadata of test rows is read
            assert sorted(frame.columns) == sorted(train.SKELETON_COLUMNS)


@pytest.mark.slow
def test_outputs_refer_to_development_records_only(trained):
    dataset, folder = trained["dataset"], trained["folder"]
    dev = dataset.loc[dataset["role"].eq("dev")]
    test = dataset.loc[dataset["role"].eq("test")]
    test_ids, test_groups = set(test["record_id"]), set(test["group_id"])
    assert trained["summary"][TASK]["status"] in ("model_selected", "model_not_better_than_floor", "control_selected")

    development = read_joblib(folder / "development.joblib")
    samples = development["samples"]
    assert samples["record_id"].tolist() == dev["record_id"].tolist()
    assert samples["cv_fold"].tolist() == dev["cv_fold"].astype(int).tolist()
    assert np.array_equal(samples["y"].to_numpy(), dev["y"].to_numpy())
    assert len(development["final_fit_pred"]) == len(dev)

    for path in sorted((folder / "tables").glob("*.csv")):
        table = read_csv(path)
        if "record_id" in table.columns:
            assert not set(table["record_id"]) & test_ids, path.name
        if "group_id" in table.columns:
            assert not set(table["group_id"].dropna().astype(int)) & test_groups, path.name
    composition = read_csv(folder / "tables" / "fold_composition.csv")
    val_groups = {int(g) for ids in composition["val_group_ids"] for g in str(ids).split(";")}
    assert val_groups == set(dev["group_id"]) and not val_groups & test_groups


@pytest.mark.slow
def test_pre_save_checks_pass_and_saved_models_are_standard(trained):
    folder, info = trained["folder"], trained["info"]
    selection = read_json(folder / "selection.json")
    development = read_joblib(folder / "development.joblib")
    checks = development["pre_save_checks"]
    assert len(checks) == 5 and all(c["passed"] for c in checks)
    assert selection["task_fingerprint"] == info["task_fingerprint"]
    assert selection["n_dev_records"] == info["split"]["n_dev_records"]
    assert len(selection["selection_fold_mae"]) == selection["n_reps"] * info["split"]["n_folds"]
    final = read_joblib(folder / "final_model.joblib")
    assert final["scheme"] == selection["scheme"] and final["kept_columns"] == selection["kept_columns"]
    if final["pipeline"] is not None:
        assert nonstandard_components(final["pipeline"]) == []
    # The fold models (used by evaluate for out-of-fold SHAP) reproduce the main-fold OOF.
    dev = trained["dataset"].loc[lambda d: d["role"].eq("dev")].reset_index(drop=True)
    base = dev["base_y"].to_numpy(dtype=float) if "base_y" in dev.columns else None
    folds = dev["cv_fold"].to_numpy(dtype=int)
    for sid, entry in read_joblib(folder / "fold_models.joblib").items():
        assert len(entry["fold_pipelines"]) == info["split"]["n_folds"]
        assert all(nonstandard_components(p) == [] for p in entry["fold_pipelines"])
        rebuilt = np.full(len(dev), np.nan)
        for k, pipeline in enumerate(entry["fold_pipelines"]):
            val = np.flatnonzero(folds == k)
            rebuilt[val] = predict_saved(entry["scheme"], pipeline, dev.iloc[val], None if base is None else base[val])
        assert np.allclose(rebuilt, development["main_fold_oof"][sid], rtol=1e-6, atol=1e-8), sid
        if "locked" in entry["roles"]:
            assert np.allclose(rebuilt, development["final_oof"]["pred"].to_numpy(), rtol=1e-6, atol=1e-8)
    assert sorted(p.stem for p in (folder / "tables").glob("*.csv")) == sorted(train.TABLE_NAMES)


def test_changed_inputs_stop_the_task(prepared, tmp_path):
    copy_task(prepared, tmp_path)
    dataset = tmp_path / "runs" / TASK / "dataset.csv"
    dataset.write_bytes(dataset.read_bytes() + b"\n")    # same rows, different bytes
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(paths, "ROOT", tmp_path)
        summary = train.run(light_config(prepared["cfg"]), [TASK])
    assert summary[TASK]["status"] == "input_check_failed" and "sha256" in summary[TASK]["reason"]
    assert not (tmp_path / "runs" / TASK / "selection.json").exists()


def test_not_ready_task_records_the_status_only(prepared, tmp_path):
    copy_task(prepared, tmp_path)
    task_file = tmp_path / "runs" / TASK / "task.json"
    write_json({**read_json(task_file), "modeling_ready": False, "readiness_reason": "test"}, task_file)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(paths, "ROOT", tmp_path)
        summary = train.run(light_config(prepared["cfg"]), [TASK])
    assert summary[TASK] == {"status": "not_ready", "evaluation_scope": prepared["tasks"][TASK]["evaluation_scope"],
                             "reason": "test"}
    assert not any((tmp_path / "runs" / TASK / name).exists() for name in train.OUTPUT_FILES)
    assert read_json(tmp_path / "runs" / train.SUMMARY_FILE)["tasks"][TASK]["status"] == "not_ready"
