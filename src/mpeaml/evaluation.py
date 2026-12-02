"""Consistency checks, load reproduction, test evaluation, the locked scheme's CV stability
against the test result, and error analysis of `evaluate`.

Nothing here fits or tunes a model: the locked scheme saved by `train` is loaded and
evaluated as it is. Development-side metrics are read from selection.json and
development.joblib, never recomputed from new fits. Each task is handled on its own; a failed
check stops only that task and its reasons are kept.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import SPEC_VERSION, paths
from .config import task_config
from .features import COVERAGE_STATES
from .fileio import read_csv
from .models import check_scheme, from_target, is_control, predict_saved, regression_metrics, to_target
from .selection import improvement_pct
from .splits import LeakageError, split_invariants
from .train import SKELETON_COLUMNS, check_task_inputs

# Item numbers of the per-task checks (item 1 is the run id and software record).
CHECK_ITEMS = {
    "data": 2, "selection_record": 3, "stability_record": 4, "samples": 5, "software": 6,
    "load_reproduction": 7,
}
VERSION_LOCKED_PACKAGES = ("scikit-learn", "lightgbm")   # major.minor must match train
RTOL, ATOL = 1e-6, 1e-8                                   # never relaxed
N_LARGE_ERRORS = 5
MODEL_FILES = ("development.joblib", "final_model.joblib", "fold_models.joblib")

SOURCE_TEST = "test"
SOURCE_DEV_OOF = "development_oof"

# Evaluation status of a task (the selection status of train is kept separately).
STATUS_EVALUATED = "evaluated"
STATUS_NOT_PREPARED = "not_prepared"
STATUS_NOT_READY = "not_ready"
STATUS_NOT_TRAINED = "not_trained"
STATUS_CHECK_FAILED = "check_failed"

LAYER1_COLUMNS = (
    "task_id", "target", "unit", "floor_control", "status", "evaluation_scope", "n_test_records", "n_test_groups",
    "test_r2", "test_mae", "test_rmse", "cv_r2_mean", "cv_r2_std", "cv_mae_mean",
    "mean_mae_test", "base_mae_test", "floor_mae_test", "mae_improvement_vs_floor_pct", "group_equal_mae",
    "n_groups_improved", "beats_floor", "test_position", "test_percentile",
    "selected_model", "mode", "feature_version", "tuned", "reason",
)
LAYER2_COLUMNS = (
    "task_id", "n_dev_records", "n_dev_groups", "n_reps", "cv_mae_mean", "cv_mae_std", "cv_rmse_mean",
    "cv_r2_mean", "cv_r2_std", "oof_r2", "selection_source", "selection_agreement",
    "final_oof_mae", "mean_mae_oof", "base_mae_oof", "within_key_sd_ref", "random_kfold_mae_ratio", "repro_check",
)
LOCKED_STABILITY_COLUMNS = (
    "task_id", "selected_model", "mode", "feature_version",
    "mae_mean", "mae_sd", "mae_cv_pct", "mae_max", "worst_fold", "worst_fold_n_records", "worst_fold_n_groups",
    "worst_fold_shared", "rmse_mean", "rmse_sd", "r2_mean", "r2_sd", "r2_min", "r2_max", "n_r2_undefined",
    "beat_floor_rate", "fold_impr_min", "rep_std", "stability_grade", "composite_rank", "assessment_differs_from_lock",
    "test_mae", "test_position", "test_percentile", "n_test_groups", "val_groups_range", "test_size_vs_folds",
)
PREDICTION_COLUMNS = (
    "task_id", "record_id", "formula", "comp_key", "system_key", "group_id", "doi", "reference_record_id",
    "processing", "test_type", "test_temperature", "coverage_status", "coverage_flags", "unseen_elements",
    "actual", "base_y", "predicted", "predicted_std", "residual", "abs_error", "mean_control", "floor_prediction",
    "prediction_source", "evaluation_scope",
)
GROUP_COLUMNS = (
    "role", "prediction_source", "group_id", "comp_key", "n_records", "floor_mae", "model_mae", "improvement_pct",
)
LARGE_ERROR_COLUMNS = (
    "rank", "record_id", "formula", "comp_key", "group_id", "processing", "test_type", "test_temperature", "doi",
    "actual", "base_y", "predicted", "abs_error", "coverage_status", "coverage_flags", "prediction_source",
)
COVERAGE_ERROR_COLUMNS = (
    "coverage_status", "n_records", "n_groups", "mae", "median_abs_error", "max_abs_error", "floor_mae",
    "improvement_pct", "prediction_source",
)


def make_run_id() -> str:
    """Run id of one evaluate run: UTC time, e.g. 20261128T061530Z."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def major_minor(version: str | None) -> tuple[int, int] | None:
    """(major, minor) of a version string such as '1.9.1'; None when it cannot be read."""
    if not version:
        return None
    parts = str(version).split(".")
    try:
        return int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return None


def _nan_to_none(value):
    if value is None:
        return None
    if isinstance(value, (float, np.floating)) and math.isnan(float(value)):
        return None
    return value


def _mae(y: np.ndarray, pred: np.ndarray) -> float | None:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(pred, float)))) if len(y) else None


# ------------------------------------------------------------------ checks


def _check(name: str, problems: Sequence[str], detail: Mapping | None = None, status: str | None = None) -> dict:
    status = status or ("passed" if not problems else "failed")
    return {"check": name, "item": CHECK_ITEMS[name], "status": status, "passed": status == "passed",
            "problems": list(problems), "detail": dict(detail or {})}


def _not_run(name: str, why: str) -> dict:
    return _check(name, [], {"reason": why}, status="not_run")


@dataclass
class EvalTask:
    """Everything evaluate needs for one task that passed the consistency checks."""

    task_id: str
    info: dict
    selection: dict
    development: dict
    final_model: dict
    fold_models: dict
    dataset: pd.DataFrame          # every eligible record, file order
    dev: pd.DataFrame              # development records (file order = train's order)
    test: pd.DataFrame             # held-out test records (empty for exploratory_cv)
    fit_pred: np.ndarray           # final model on all development records (load reproduction)
    checks: list[dict] = field(default_factory=list)

    @property
    def scheme(self) -> dict:
        return self.selection["scheme"]

    @property
    def scheme_id(self) -> str:
        return self.selection["scheme_id"]

    @property
    def has_base(self) -> bool:
        return self.info["base_rule"] is not None

    @property
    def scope(self) -> str:
        return self.info["evaluation_scope"]

    @property
    def has_test(self) -> bool:
        return len(self.test) > 0

    @property
    def locked_is_control(self) -> bool:
        return is_control(self.scheme)

    def base_of(self, frame: pd.DataFrame) -> np.ndarray | None:
        return frame["base_y"].to_numpy(dtype=float) if self.has_base else None


def check_data(task_id: str, info: Mapping, cfg: Mapping) -> tuple[list[str], pd.DataFrame | None]:
    """Item 2: data manifest hashes, file hashes, the recomputed task_fingerprint, the config
    sections prepare used, and the first three split invariants."""
    problems = check_task_inputs(task_id, info, cfg)
    if problems:
        return problems, None
    dataset = read_csv(paths.from_root(info["dataset_file"]))
    folds = read_csv(paths.from_root(info["folds_file"]))
    try:
        split_invariants(dataset[list(SKELETON_COLUMNS)], folds)
    except LeakageError as exc:          # recorded as a failed check of this task only
        return [f"split invariant does not hold: {exc}"], None
    for role, key in (("dev", "dev_groups"), ("test", "test_groups")):
        found = sorted(int(g) for g in dataset.loc[dataset["role"].eq(role), "group_id"].unique())
        if found != info["split"][key]:
            problems.append(f"{role} groups of dataset.csv differ from task.json split.{key}")
    return problems, dataset


def check_software(selection: Mapping, current: Mapping) -> list[str]:
    """Item 6: scikit-learn and lightgbm major.minor equal to those recorded by train."""
    problems = []
    for name in VERSION_LOCKED_PACKAGES:
        trained, now = selection.get("software", {}).get(name), current.get(name)
        if major_minor(trained) is None or major_minor(trained) != major_minor(now):
            problems.append(f"{name} {now} differs from {trained} used by train (major.minor); re-run train")
    return problems


def check_selection_json(task_id: str, info: Mapping, selection: Mapping, cfg: Mapping) -> list[str]:
    """Item 3, the parts that need selection.json only."""
    problems = []
    for key in ("task_id", "task_fingerprint", "data_commit"):
        if selection.get(key) != info.get(key):
            problems.append(f"selection.json {key} differs from task.json")
    if selection.get("spec_version") != SPEC_VERSION:
        problems.append(f"selection.json spec_version {selection.get('spec_version')!r} is not {SPEC_VERSION!r}")
    has_base = info["base_rule"] is not None
    problems += [f"selection.json scheme: {p}" for p in check_scheme(selection["scheme"], info["feature_groups"], has_base)]
    if selection.get("config") != task_config(cfg, task_id)["modeling"]:
        problems.append("selection.json modeling config differs from this config (evaluate with the config train used)")
    return problems


def check_model_files(selection: Mapping, final_model: Mapping, fold_models: Mapping, n_folds: int) -> list[str]:
    """Item 3, the model files: the final model carries the locked scheme, and the fold models
    of the locked and comparison schemes are there with one pipeline per main fold."""
    problems = []
    scheme = selection["scheme"]
    if final_model.get("scheme") != scheme:
        problems.append("final_model.joblib scheme differs from selection.json")
    if final_model.get("kept_columns") != selection["kept_columns"]:
        problems.append("final_model.joblib kept_columns differ from selection.json")
    if (final_model.get("pipeline") is None) != (scheme["model"] == "Base"):
        problems.append("final_model.joblib pipeline must be None exactly for the Base control")
    expected = {} if is_control(scheme) else {selection["scheme_id"]: scheme}
    expected |= {c["scheme_id"]: c["scheme"] for c in selection["comparison_schemes"].values()}
    for sid, want in expected.items():
        entry = fold_models.get(sid)
        if entry is None:
            problems.append(f"fold_models.joblib has no entry for {sid}")
            continue
        if entry["scheme"] != want:
            problems.append(f"fold_models.joblib scheme of {sid} differs from selection.json")
        if len(entry["fold_pipelines"]) != n_folds:
            problems.append(f"fold_models.joblib {sid}: {len(entry['fold_pipelines'])} pipelines for K = {n_folds}")
    return problems


def locked_fold_mae(fold_records: pd.DataFrame, scheme_id: str) -> list[float]:
    """Fold MAEs of one scheme in (rep, fold) order."""
    part = fold_records.loc[fold_records["scheme_id"].eq(scheme_id)].sort_values(["rep", "fold"], kind="mergesort")
    return [float(v) for v in part["mae"]]


def check_stability_record(task_id: str, selection: Mapping, development: Mapping) -> list[str]:
    """Item 4: cv_stability in selection.json, fold_composition and fold_records in
    development.joblib (and in tables/), and the locked fold MAEs equal selection_fold_mae."""
    problems = []
    if not isinstance(selection.get("cv_stability"), Mapping):
        problems.append("selection.json has no cv_stability")
    tables = development.get("tables", {})
    folder = paths.run_dir(task_id) / "tables"
    for name in ("fold_composition", "fold_records"):
        if name not in tables:
            problems.append(f"development.joblib has no {name} table")
        if not (folder / f"{name}.csv").is_file():
            problems.append(f"tables/{name}.csv is missing")
    if problems:
        return problems
    expected = list(selection["selection_fold_mae"])
    if locked_fold_mae(tables["fold_records"], selection["scheme_id"]) != expected:
        problems.append("development.joblib fold_records MAE of the locked scheme differ from selection_fold_mae")
    if locked_fold_mae(read_csv(folder / "fold_records.csv"), selection["scheme_id"]) != expected:
        problems.append("tables/fold_records.csv MAE of the locked scheme differ from selection_fold_mae")
    return problems


def check_samples(dev: pd.DataFrame, development: Mapping, has_base: bool) -> list[str]:
    """Item 5: development records, their order, groups, folds, y and base_y equal the samples
    saved by train."""
    samples = development["samples"]
    if dev["record_id"].tolist() != samples["record_id"].tolist():
        return ["development records or their order differ from development.joblib samples"]
    problems = []
    if not np.array_equal(dev["group_id"].to_numpy(dtype=np.int64), samples["group_id"].to_numpy(dtype=np.int64)):
        problems.append("group_id of development records differs from the samples")
    if not np.array_equal(dev["cv_fold"].to_numpy(dtype=np.int64), samples["cv_fold"].to_numpy(dtype=np.int64)):
        problems.append("cv_fold of development records differs from the samples")
    if not np.array_equal(dev["y"].to_numpy(dtype=float), samples["y"].to_numpy(dtype=float)):
        problems.append("y of development records differs from the samples")
    base = dev["base_y"].to_numpy(dtype=float) if has_base else np.full(len(dev), np.nan)
    if not np.array_equal(base, samples["base_y"].to_numpy(dtype=float), equal_nan=True):
        problems.append("base_y of development records differs from the samples")
    return problems


def check_reproduction(final_model: Mapping, dev: pd.DataFrame, base: np.ndarray | None,
                       expected: np.ndarray) -> tuple[list[str], dict, np.ndarray]:
    """Item 7: the loaded final model on every development record, inverted by its mode,
    against final_fit_pred (rtol 1e-6, atol 1e-8; the tolerance is never relaxed)."""
    pred = predict_saved(final_model["scheme"], final_model["pipeline"], dev, base)
    expected = np.asarray(expected, dtype=float)
    if pred.shape != expected.shape:
        return [f"{len(pred)} predictions for {len(expected)} saved final_fit_pred values"], {}, pred
    diff = float(np.max(np.abs(pred - expected))) if len(pred) else 0.0
    same = bool(np.allclose(pred, expected, rtol=RTOL, atol=ATOL))
    detail = {"max_abs_diff": diff, "rtol": RTOL, "atol": ATOL, "n_records": int(len(pred))}
    problems = [] if same else [f"final model does not reproduce final_fit_pred (max abs diff {diff:.6g})"]
    return problems, detail, pred


def consistency_checks(task_id: str, info: Mapping, cfg: Mapping, software: Mapping) -> tuple[list[dict], EvalTask | None]:
    """Items 2-7 for one task; the EvalTask is None unless every check passed.

    Items 2 and 6 always run; the model files are loaded only when both pass; item 7 runs only
    when items 3-5 pass.
    """
    from .fileio import read_joblib, read_json   # local: keeps the module import light

    folder = paths.run_dir(task_id)
    selection = read_json(folder / "selection.json")
    data_problems, dataset = check_data(task_id, info, cfg)
    software_problems = check_software(selection, software)
    checks = {"data": _check("data", data_problems), "software": _check("software", software_problems,
              {name: {"train": selection.get("software", {}).get(name), "evaluate": software.get(name)}
               for name in VERSION_LOCKED_PACKAGES})}
    later = ("selection_record", "stability_record", "samples", "load_reproduction")
    if data_problems or software_problems:
        why = "the data or software check failed"
        return [*_ordered(checks), *(_not_run(n, why) for n in later)], None
    missing = [name for name in MODEL_FILES if not (folder / name).is_file()]
    if missing:
        checks["selection_record"] = _check("selection_record", [f"{name} is missing; re-run train" for name in missing])
        why = "model files are missing"
        return [*_ordered(checks), *(_not_run(n, why) for n in later[1:])], None

    development = read_joblib(folder / "development.joblib")
    final_model = read_joblib(folder / "final_model.joblib")
    fold_models = read_joblib(folder / "fold_models.joblib")
    is_dev = dataset["role"].eq("dev") & dataset["cv_fold"].notna()
    dev = dataset.loc[is_dev].reset_index(drop=True)
    dev["cv_fold"] = dev["cv_fold"].astype(np.int64)
    test = dataset.loc[dataset["role"].eq("test")].reset_index(drop=True)
    has_base = info["base_rule"] is not None

    n_folds = int(info["split"]["n_folds"])
    problems = check_selection_json(task_id, info, selection, cfg)
    problems += check_model_files(selection, final_model, fold_models, n_folds)
    checks["selection_record"] = _check("selection_record", problems)
    checks["stability_record"] = _check("stability_record", check_stability_record(task_id, selection, development))
    checks["samples"] = _check("samples", check_samples(dev, development, has_base))
    if not all(checks[n]["passed"] for n in ("selection_record", "stability_record", "samples")):
        checks["load_reproduction"] = _not_run("load_reproduction", "an earlier check failed")
        return _ordered(checks), None
    base = dev["base_y"].to_numpy(dtype=float) if has_base else None
    problems, detail, pred = check_reproduction(final_model, dev, base, development["final_fit_pred"])
    checks["load_reproduction"] = _check("load_reproduction", problems, detail)
    ordered = _ordered(checks)
    if problems:
        return ordered, None
    task = EvalTask(task_id=task_id, info=dict(info), selection=selection, development=development,
                    final_model=final_model, fold_models=fold_models, dataset=dataset, dev=dev, test=test,
                    fit_pred=pred, checks=ordered)
    return ordered, task


def _ordered(checks: Mapping[str, dict]) -> list[dict]:
    return sorted(checks.values(), key=lambda c: c["item"])


# ----------------------------------------------------------- predictions


def predict_frame(task: EvalTask, frame: pd.DataFrame) -> dict:
    """Locked final model on `frame` in units of y (inverted by scheme["mode"]).
    GP also gives sigma_t and sigma_y (ratio: sigma_y ~ y_hat * sigma_t)."""
    scheme, pipeline = task.scheme, task.final_model["pipeline"]
    base = task.base_of(frame)
    pred = predict_saved(scheme, pipeline, frame, base)
    out = {"pred": pred, "t_pred": None, "t_std": None, "pred_std": None}
    if scheme["model"] == "GP":
        t_pred, t_std = pipeline.predict(frame[list(scheme["columns"])], return_std=True)
        t_pred, t_std = np.asarray(t_pred, dtype=float), np.asarray(t_std, dtype=float)
        if not np.allclose(from_target(t_pred, base, scheme["mode"]), pred, rtol=RTOL, atol=ATOL):
            raise AssertionError(f"{task.task_id}: GP predictions with and without return_std differ")
        out.update(t_pred=t_pred, t_std=t_std, pred_std=t_std if scheme["mode"] in ("direct", "delta") else pred * t_std)
    return out


def _column(frame: pd.DataFrame, name: str) -> list:
    return frame[name].tolist() if name in frame.columns else [None] * len(frame)


def prediction_table(task: EvalTask, frame: pd.DataFrame, pred: np.ndarray, source: str, *,
                     pred_std: np.ndarray | None, mean_control: np.ndarray, floor_prediction: np.ndarray) -> pd.DataFrame:
    """One row per record with its prediction, residual (actual - predicted) and coverage status."""
    y = frame["y"].to_numpy(dtype=float)
    out = pd.DataFrame({
        "task_id": task.task_id,
        **{c: _column(frame, c) for c in PREDICTION_COLUMNS[1:14]},
        "actual": y,
        "base_y": task.base_of(frame) if task.has_base else np.full(len(frame), np.nan),
        "predicted": np.asarray(pred, dtype=float),
        "predicted_std": np.full(len(frame), np.nan) if pred_std is None else np.asarray(pred_std, dtype=float),
        "residual": y - np.asarray(pred, dtype=float),
        "abs_error": np.abs(y - np.asarray(pred, dtype=float)),
        "mean_control": np.asarray(mean_control, dtype=float),
        "floor_prediction": np.asarray(floor_prediction, dtype=float),
        "prediction_source": source,
        "evaluation_scope": task.scope,
    })
    out["group_id"] = out["group_id"].astype(np.int64)
    return out[list(PREDICTION_COLUMNS)]


def development_predictions(task: EvalTask) -> pd.DataFrame:
    """Development records with the main-fold out-of-fold prediction of the locked scheme
    (final_oof) and the floor / Mean controls of the same folds, as saved by train."""
    final_oof = task.development["final_oof"]
    if final_oof["record_id"].tolist() != task.dev["record_id"].tolist():
        raise AssertionError(f"{task.task_id}: final_oof records differ from the development records")
    schemes = task.development["stage_a"]["schemes"]
    mean_oof = np.asarray(schemes["Mean|none|none"]["oof"][0], dtype=float)
    floor_id = f"{task.selection['floor_control']}|none|none"
    floor_oof = np.asarray(schemes[floor_id]["oof"][0], dtype=float)
    return prediction_table(
        task, task.dev, final_oof["pred"].to_numpy(dtype=float), SOURCE_DEV_OOF,
        pred_std=final_oof["pred_std"].to_numpy(dtype=float, na_value=np.nan),
        mean_control=mean_oof, floor_prediction=floor_oof,
    )


# ------------------------------------------------------- test evaluation


def test_position(test_mae: float, fold_mae: Sequence[float]) -> tuple[str, float]:
    """Where the test MAE falls among the validation-fold MAEs of the locked scheme, and the
    share of those fold MAEs at or below it."""
    folds = np.asarray(fold_mae, dtype=float)
    if not folds.size:
        raise ValueError("no validation-fold MAEs")
    if test_mae > folds.max():
        position = "worse_than_cv"
    elif test_mae < folds.min():
        position = "better_than_cv"
    else:
        position = "within_cv_range"
    return position, float(np.mean(folds <= test_mae))


def group_table(predictions: pd.DataFrame, role: str) -> pd.DataFrame:
    """Per group: floor MAE, model MAE and the improvement."""
    frame = predictions.assign(floor_err=np.abs(predictions["actual"] - predictions["floor_prediction"]))
    out = frame.groupby("group_id", sort=True).agg(
        comp_key=("comp_key", "first"), n_records=("abs_error", "size"),
        floor_mae=("floor_err", "mean"), model_mae=("abs_error", "mean"),
    ).reset_index()
    out["improvement_pct"] = [improvement_pct(f, m) for f, m in zip(out["floor_mae"], out["model_mae"], strict=True)]
    out["role"] = role
    out["prediction_source"] = predictions["prediction_source"].iloc[0] if len(predictions) else None
    return out[list(GROUP_COLUMNS)]


def development_group_table(task: EvalTask) -> pd.DataFrame:
    """Development groups from train's group_mae (final_oof against the floor; optimistic,
    a diagnostic only)."""
    table = task.development["tables"]["group_mae"]
    out = table.assign(role="dev", prediction_source=SOURCE_DEV_OOF)
    return out[list(GROUP_COLUMNS)].reset_index(drop=True)


def group_summary(groups: pd.DataFrame) -> dict:
    """Equal-weight mean of the group MAEs and the number of groups where the model beats the floor."""
    if groups.empty:
        return {"n_groups": 0, "group_equal_mae": None, "n_groups_improved": None}
    return {
        "n_groups": int(len(groups)),
        "group_equal_mae": float(groups["model_mae"].mean()),
        "n_groups_improved": int((groups["model_mae"] < groups["floor_mae"]).sum()),
    }


def evaluate_test(task: EvalTask) -> dict:
    """The single final evaluation of the locked model on the held-out test records.

    Controls: the Mean control (mean y of the development records) and, with a base value, the
    Base control (base_y as the prediction); the floor follows floor_control.
    """
    if not task.has_test:
        raise ValueError(f"{task.task_id}: no test records ({task.scope})")
    test = task.test
    y = test["y"].to_numpy(dtype=float)
    out = predict_frame(task, test)
    pred = out["pred"]
    mean_pred = np.full(len(test), float(task.dev["y"].mean()))
    base = task.base_of(test)
    floor_control = task.selection["floor_control"]
    floor_pred = base if floor_control == "Base" else mean_pred
    model = regression_metrics(y, pred)
    floor_mae = _mae(y, floor_pred)
    predictions = prediction_table(task, test, pred, SOURCE_TEST, pred_std=out["pred_std"],
                                   mean_control=mean_pred, floor_prediction=floor_pred)
    groups = group_table(predictions, "test")
    position, percentile = test_position(model["mae"], task.selection["selection_fold_mae"])
    gp = None
    if out["t_std"] is not None:
        t_true = to_target(y, base, task.scheme["mode"])
        gp = {
            "coverage95": float(np.mean(np.abs(t_true - out["t_pred"]) <= 1.96 * out["t_std"])),
            "pred_std_median": float(np.median(out["pred_std"])),
            "note": "coverage on the learned quantity t: share of |t - t_hat| <= 1.96 sigma_t",
        }
    return {
        "n_test_records": int(len(test)),
        "n_test_groups": int(test["group_id"].nunique()),
        "metrics": model,
        "mean_mae": _mae(y, mean_pred),
        "base_mae": _mae(y, base) if base is not None else None,
        "floor_control": floor_control,
        "floor_mae": floor_mae,
        "improvement_vs_floor_pct": improvement_pct(floor_mae, model["mae"]),
        "beats_floor": bool(model["mae"] < floor_mae),
        "groups": group_summary(groups),
        "test_position": position,
        "test_percentile": percentile,
        "gp": gp,
        "predictions": predictions,
        "group_table": groups,
    }


# ----------------------------------------------------------- metric tables


def _cv(selection: Mapping, key: str):
    return selection["cv_metrics"][key] if selection else None


def test_reason(task: EvalTask, test: Mapping | None) -> str:
    """Short conclusion of the test evaluation for the unified table."""
    floor = task.selection["floor_control"]
    if test is None:
        return (f"{task.scope}: no test set; the development out-of-fold results are not an independent test "
                "and are kept out of the test columns")
    if task.locked_is_control:
        return (f"the locked scheme is the {task.scheme['model']} control ({task.selection['status']}): "
                f"use the floor ({floor}) as the prediction for now")
    if test["beats_floor"]:
        return f"test MAE is below the floor ({floor}) MAE"
    return f"test MAE is not below the floor ({floor}) MAE"


def layer1_row(task_id: str, info: Mapping, selection: Mapping | None, status: str, reason: str,
               test: Mapping | None = None) -> dict:
    """Layer 1 "is the model worth using": test results of tasks with a test set; other tasks
    keep a status row. `info` is task.json (or target / unit only)."""
    row = dict.fromkeys(LAYER1_COLUMNS)
    row.update(task_id=task_id, target=info.get("target"), unit=info.get("unit"),
               evaluation_scope=info.get("evaluation_scope"), status=status, reason=reason)
    if selection:
        scheme = selection["scheme"]
        row.update(floor_control=selection["floor_control"], cv_r2_mean=_cv(selection, "r2_mean"),
                   cv_r2_std=_cv(selection, "r2_std"), cv_mae_mean=_cv(selection, "mae_mean"),
                   selected_model=scheme["model"], mode=scheme["mode"], feature_version=scheme["feature_version"],
                   tuned=selection["tuned"])
    if test is not None:
        m = test["metrics"]
        row.update(n_test_records=test["n_test_records"], n_test_groups=test["n_test_groups"], test_r2=m["r2"],
                   test_mae=m["mae"], test_rmse=m["rmse"], mean_mae_test=test["mean_mae"],
                   base_mae_test=test["base_mae"], floor_mae_test=test["floor_mae"],
                   mae_improvement_vs_floor_pct=test["improvement_vs_floor_pct"],
                   group_equal_mae=test["groups"]["group_equal_mae"],
                   n_groups_improved=test["groups"]["n_groups_improved"], beats_floor=test["beats_floor"],
                   test_position=test["test_position"], test_percentile=test["test_percentile"])
    return row


def layer2_row(task_id: str, selection: Mapping | None, development: Mapping | None, repro_check: str) -> dict:
    """Layer 2 "development diagnostics" from selection.json and development.joblib, not
    recomputed. The *_oof MAEs are record-level MAEs on the main folds."""
    row = dict.fromkeys(LAYER2_COLUMNS)
    row.update(task_id=task_id, repro_check=repro_check)
    if not selection:
        return row
    cv = selection["cv_metrics"]
    split = selection.get("split_sensitivity") or {}
    random = (split.get("methods") or {}).get("random") or {}
    row.update(
        n_dev_records=selection["n_dev_records"], n_dev_groups=selection["n_dev_groups"], n_reps=selection["n_reps"],
        cv_mae_mean=cv["mae_mean"], cv_mae_std=cv["mae_std"], cv_rmse_mean=cv["rmse_mean"], cv_r2_mean=cv["r2_mean"],
        cv_r2_std=cv["r2_std"], oof_r2=cv["oof_r2"], selection_source=selection["selection_source"],
        selection_agreement=selection["selection_agreement"],
        within_key_sd_ref=(selection.get("within_key_sd_ref") or {}).get("median_sd"),
        random_kfold_mae_ratio=random.get("ratio_to_comp_key"),
    )
    if development is not None:
        samples = development["samples"]
        y = samples["y"].to_numpy(dtype=float)
        schemes = development["stage_a"]["schemes"]
        row["final_oof_mae"] = float(development["final_oof"]["abs_error"].mean())
        row["mean_mae_oof"] = _mae(y, schemes["Mean|none|none"]["oof"][0])
        if "Base|none|none" in schemes:
            row["base_mae_oof"] = _mae(y, schemes["Base|none|none"]["oof"][0])
    return row


# -------------------------------------------------------- locked stability


def locked_stability(task_id: str, selection: Mapping, fold_composition: pd.DataFrame,
                     test: Mapping | None = None) -> dict:
    """locked_stability: the locked scheme's CV stability as recorded by train,
    next to the test MAE. Nothing is re-ranked or recomputed."""
    cv, assessment, scheme = selection["cv_stability"], selection["assessment"], selection["scheme"]
    detail = cv["worst_fold_detail"]
    worst = fold_composition.loc[fold_composition["rep"].eq(detail["rep"]) & fold_composition["fold"].eq(detail["fold"])]
    if len(worst) != 1:
        raise AssertionError(f"{task_id}: fold_composition has no single row for the worst fold {cv['worst_fold']}")
    n_groups = fold_composition["n_val_groups"].astype(int)
    low, high = int(n_groups.min()), int(n_groups.max())
    row = dict.fromkeys(LOCKED_STABILITY_COLUMNS)
    row.update(
        task_id=task_id, selected_model=scheme["model"], mode=scheme["mode"], feature_version=scheme["feature_version"],
        **{k: cv[k] for k in ("mae_mean", "mae_sd", "mae_cv_pct", "mae_max", "worst_fold", "worst_fold_shared",
                              "rmse_mean", "rmse_sd", "r2_mean", "r2_sd", "r2_min", "r2_max", "n_r2_undefined",
                              "beat_floor_rate", "fold_impr_min", "rep_std")},
        worst_fold_n_records=int(worst["n_val_records"].iloc[0]), worst_fold_n_groups=int(worst["n_val_groups"].iloc[0]),
        stability_grade=assessment["stability_grade"], composite_rank=assessment["composite_rank"],
        assessment_differs_from_lock=assessment["differs_from_lock"], val_groups_range=f"{low}-{high}",
    )
    if test is not None:
        n_test = test["n_test_groups"]
        row.update(test_mae=test["metrics"]["mae"], test_position=test["test_position"],
                   test_percentile=test["test_percentile"], n_test_groups=n_test,
                   test_size_vs_folds="comparable" if low <= n_test <= high else ("larger" if n_test > high else "smaller"))
    return row


# ------------------------------------------------------------ error analysis


def large_errors(predictions: pd.DataFrame, n: int = N_LARGE_ERRORS) -> tuple[pd.DataFrame, dict]:
    """The n records with the largest absolute error, the median absolute error, and the group
    with the largest share of the total absolute error."""
    if predictions.empty:
        return pd.DataFrame(columns=list(LARGE_ERROR_COLUMNS)), {"n_records": 0}
    order = predictions.sort_values("abs_error", ascending=False, kind="mergesort").head(n).reset_index(drop=True)
    table = order.assign(rank=np.arange(1, len(order) + 1))[list(LARGE_ERROR_COLUMNS)]
    by_group = predictions.groupby("group_id", sort=True)["abs_error"].sum()
    total = float(by_group.sum())
    group = int(by_group.idxmax())
    summary = {
        "n_records": int(len(predictions)),
        "abs_error_median": float(predictions["abs_error"].median()),
        "worst_group_id": group,
        "worst_group_comp_key": str(predictions.loc[predictions["group_id"].eq(group), "comp_key"].iloc[0]),
        "worst_group_n_records": int(predictions["group_id"].eq(group).sum()),
        "worst_group_share": None if total <= 0 else float(by_group.max() / total),
        "prediction_source": str(predictions["prediction_source"].iloc[0]),
    }
    return table, summary


def coverage_errors(predictions: pd.DataFrame) -> pd.DataFrame:
    """Errors by input coverage status. Every record is kept: the status is a
    warning, never a reason to drop a record."""
    rows = []
    source = str(predictions["prediction_source"].iloc[0]) if len(predictions) else None
    for state in COVERAGE_STATES:
        part = predictions.loc[predictions["coverage_status"].eq(state)]
        floor = float(np.mean(np.abs(part["actual"] - part["floor_prediction"]))) if len(part) else None
        mae = float(part["abs_error"].mean()) if len(part) else None
        rows.append({
            "coverage_status": state, "n_records": int(len(part)), "n_groups": int(part["group_id"].nunique()),
            "mae": mae, "median_abs_error": float(part["abs_error"].median()) if len(part) else None,
            "max_abs_error": float(part["abs_error"].max()) if len(part) else None, "floor_mae": floor,
            "improvement_pct": None if mae is None or floor is None else improvement_pct(floor, mae),
            "prediction_source": source,
        })
    table = pd.DataFrame(rows, columns=list(COVERAGE_ERROR_COLUMNS))
    if int(table["n_records"].sum()) != len(predictions):
        raise AssertionError("coverage_errors must cover every record (unknown coverage status?)")
    return table


def frame_records(frame: pd.DataFrame) -> list[dict]:
    """Rows of a table as dicts with missing values as None (for JSON)."""
    return [{k: _nan_to_none(v) for k, v in row.items()} for row in frame.to_dict("records")]


# Count columns that can be missing in some rows; written as nullable integers (no "64.0").
INT_COLUMNS = (
    "n_test_records", "n_test_groups", "n_groups_improved", "n_dev_records", "n_dev_groups", "n_reps",
    "worst_fold_n_records", "worst_fold_n_groups", "worst_fold_shared", "n_r2_undefined", "n_records", "n_groups",
    "n_common_features", "top5_overlap", "n_dev_groups_using", "n_tree_top5", "n_folds_dropped", "rank",
)


def int_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Copy of `frame` with the INT_COLUMNS present as pandas nullable integers."""
    out = frame.copy()
    for column in INT_COLUMNS:
        if column in out.columns:
            values = [None if _nan_to_none(v) is None else int(v) for v in out[column]]
            out[column] = pd.array(values, dtype="Int64")
    return out
