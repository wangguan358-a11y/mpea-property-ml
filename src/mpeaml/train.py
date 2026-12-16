"""Model selection: check and load the task data, compare controls and candidates on
repeated group folds, tune Ridge and LightGBM by nested CV, apply the selection rules, fit the
final model, run the diagnostics, then run the pre-save checks and save.

    python -m mpeaml.train [--config FILE] [--tasks TASK ...] [--log-level LEVEL]

Only development records are loaded: the test rows of dataset.csv are skipped by the CSV
reader and never parsed, and any record that is not a development record stops the run
. Program errors (broken split invariants, failed pre-save checks, a wrong monotone
mapping) stop the run; a task whose input files do not match task.json is skipped and reported.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

from . import SPEC_VERSION, paths
from .cli import FitProgress, base_parser, close_logging, format_seconds, setup_logging, timed
from .config import ConfigError, resolve_config, select_tasks, task_config
from .diagnostics import (
    feature_version_comparison,
    final_oof_table,
    gp_uncertainty,
    group_mae,
    learning_curve,
    monotone_comparison,
    param_stability,
    physics_base_comparison,
    selection_stability,
    split_sensitivity,
    stability_tables,
    stage_a_table,
    top_group_error_share,
    tree_comparison,
    tuning_effect,
    within_key_reference,
)
from .devcheck import development_check
from .features import frequent_composition_columns, is_composition_column
from .fileio import (
    check_manifest,
    code_commit,
    json_problems,
    json_round_trip,
    now_iso,
    read_csv,
    read_joblib,
    read_json,
    sha256_file,
    software_versions,
    task_fingerprint,
    to_native,
    write_csv,
    write_joblib,
    write_json,
)
from .models import check_scheme, monotone_mapping, nonstandard_components, oof_predict, predict_saved
from .selection import (
    NESTED_LABELS,
    FinalStage,
    TaskData,
    best_result,
    finalize,
    make_task_data,
    require_dev_only,
    run_stage_a,
    run_stage_b,
    select_scheme,
    selection_reason,
)
from .splits import inner_group_folds, split_invariants
from .tuning import ridge_alphas

log = logging.getLogger("mpeaml.train")  # not __name__: it is "__main__" under `python -m`

TABLE_NAMES = (
    "stage_a_results", "fold_records", "fold_composition", "overall_table", "stability_table",
    "assessment_table", "tree_comparison", "tuning_effect", "selection_stability",
    "feature_version_comparison", "physics_base_comparison", "split_sensitivity", "learning_curve",
    "param_stability", "monotone_comparison", "final_oof", "group_mae",
)
SKELETON_COLUMNS = ("record_id", "group_id", "role", "cv_fold")  # split metadata only, no targets or inputs
PREPARE_SECTIONS = (
    "spec_version", "data", "tasks", "positive_targets", "missing_temperature_as_rt", "reference",
    "elements", "descriptors", "split",
)
SAMPLE_COLUMNS = ("record_id", "comp_key", "group_id", "cv_fold", "y", "base_y")
SUMMARY_FILE = "train_summary.json"
OUTPUT_FILES = ("selection.json", "development.joblib", "final_model.joblib", "fold_models.joblib")
_MISSING = object()


class TrainInputError(RuntimeError):
    """A task's input files do not match task.json or the config (re-run prepare)."""

    def __init__(self, task_id: str, problems: Iterable[str]):
        self.task_id, self.problems = task_id, list(problems)
        lines = "\n".join(f"  - {p}" for p in self.problems)
        super().__init__(f"task {task_id}: input check failed ({len(self.problems)} problem(s)):\n{lines}")


class PreSaveCheckError(AssertionError):
    """A pre-save check failed (a program error); nothing is kept."""

    def __init__(self, task_id: str, problems: Iterable[str]):
        self.task_id, self.problems = task_id, list(problems)
        lines = "\n".join(f"  - {p}" for p in self.problems)
        super().__init__(f"task {task_id}: pre-save check failed ({len(self.problems)} problem(s)):\n{lines}")


# ------------------------------------------------------------ loading


def _diff(a, b, path: str) -> list[str]:
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        out = []
        for key in sorted(set(a) | set(b), key=str):
            out += _diff(a.get(key, _MISSING), b.get(key, _MISSING), f"{path}.{key}")
        return out
    return [] if a == b else [path]


def check_task_inputs(task_id: str, info: Mapping, cfg: Mapping) -> list[str]:
    """spec_version, data commit, the config sections prepare used, file hashes, the task
    fingerprint and the data manifest. Empty when everything matches."""
    problems = []
    if info.get("spec_version") != SPEC_VERSION:
        problems.append(f"task.json spec_version {info.get('spec_version')!r} is not {SPEC_VERSION!r}")
    if info.get("task_id") != task_id:
        problems.append(f"task.json task_id {info.get('task_id')!r} is not {task_id!r}")
    if info.get("data_commit") != cfg["data"]["commit"] or info.get("raw_sha256") != cfg["data"]["sha256"]:
        problems.append("task.json data_commit / raw_sha256 differ from the config")
    expected = task_config(cfg, task_id)
    for section in PREPARE_SECTIONS:
        for key in _diff(info.get("config", {}).get(section, _MISSING), expected.get(section, _MISSING), section):
            problems.append(f"config {key} differs from the one prepare used (re-run prepare with this config)")
    dataset, folds = paths.from_root(info["dataset_file"]), paths.from_root(info["folds_file"])
    hashes = {}
    for name, path, key in (("dataset.csv", dataset, "dataset_sha256"), ("folds.csv", folds, "folds_sha256")):
        if not path.is_file():
            problems.append(f"{info[key.replace('_sha256', '_file')]} is missing")
            continue
        hashes[name] = sha256_file(path)
        if hashes[name] != info[key]:
            problems.append(f"{name} sha256 differs from task.json")
    if len(hashes) == 2:
        fingerprint = task_fingerprint(hashes["dataset.csv"], hashes["folds.csv"], info["feature_groups"], info["split"])
        if fingerprint != info["task_fingerprint"]:
            problems.append("task_fingerprint differs from the one recomputed from the files")
    manifest = paths.from_root(info["data_manifest"]["file"])
    if not manifest.is_file():
        problems.append(f"{info['data_manifest']['file']} is missing")
    elif sha256_file(manifest) != info["data_manifest"]["sha256"]:
        problems.append("data_manifest.json sha256 differs from task.json")
    else:
        problems += [f"data manifest: {p}" for p in check_manifest(manifest)]
    return problems


def read_dev_records(path: str | Path, skeleton: pd.DataFrame) -> pd.DataFrame:
    """Development rows of dataset.csv only: the other rows are skipped by the CSV reader and
    never parsed. `skeleton` holds record_id, role and cv_fold of every row in file order."""
    dev_rows = (skeleton["role"].eq("dev") & skeleton["cv_fold"].notna()).to_numpy()
    keep = set((np.flatnonzero(dev_rows) + 1).tolist())   # +1: line 0 is the header
    dev = read_csv(path, skiprows=lambda line: line != 0 and line not in keep)
    if dev["record_id"].tolist() != skeleton.loc[dev_rows, "record_id"].tolist():
        raise ValueError(f"{Path(path).name}: the development rows read do not match its record ids")
    require_dev_only(dev)
    return dev.reset_index(drop=True)


@dataclass
class LoadedTask:
    task_id: str
    info: dict
    data: TaskData | None          # None when the task is not ready for modeling


def load_task(task_id: str, cfg: Mapping) -> LoadedTask:
    """task.json, checks, the split invariants and the development records of one task."""
    path = paths.run_dir(task_id) / "task.json"
    if not path.is_file():
        raise TrainInputError(task_id, [f"{paths.rel_to_root(path)} is missing; run prepare first"])
    info = read_json(path)
    if not info.get("modeling_ready"):
        return LoadedTask(task_id, info, None)
    problems = check_task_inputs(task_id, info, cfg)
    if problems:
        raise TrainInputError(task_id, problems)
    dataset_path = paths.from_root(info["dataset_file"])
    skeleton = read_csv(dataset_path, usecols=list(SKELETON_COLUMNS))
    folds = read_csv(paths.from_root(info["folds_file"]))
    split_invariants(skeleton, folds)              # first three checks (LeakageError)
    for role, key in (("dev", "dev_groups"), ("test", "test_groups")):
        found = sorted(int(g) for g in skeleton.loc[skeleton["role"].eq(role), "group_id"].unique())
        if found != info["split"][key]:
            raise TrainInputError(task_id, [f"{role} groups of dataset.csv differ from task.json split.{key}"])
    dev = read_dev_records(dataset_path, skeleton)
    return LoadedTask(task_id, info, make_task_data(info, dev, folds, cfg))


# ------------------------------------------------------------- planning


def plan_fits(data: TaskData, cfg: Mapping) -> dict:
    """Planned number of model fits (stages A and B exact, the rest upper estimates)."""
    modeling = cfg["modeling"]
    k, reps = data.n_folds, data.n_reps
    inner = [len(inner_group_folds(data.groups[train], modeling["optuna"]["inner_max_folds"]))
             for folds in data.folds for train, _ in folds]
    combos = len(data.modes) * len(data.versions)
    controls = 2 if data.has_base else 1
    trials, alphas = modeling["optuna"]["trials"], len(ridge_alphas(modeling))
    stage_a = reps * k * (controls + 5 * combos)
    ridge_inner = combos * sum(n * alphas + 1 for n in inner)
    stage_b = sum(n * trials + 1 for n in inner)
    final = k * trials + k * max(trials, alphas) + 5 * k + 1 + k
    lc = modeling["learning_curve"]
    curve = k * (5 * lc["repeats"] + 1) if lc["enabled"] else 0
    split = 3 * k if modeling["split_sensitivity"] else 0
    mono = any(monotone_mapping(data.task_id, cols, mode, modeling)[0] for cols in data.versions.values() for mode in data.modes)
    monotone = reps * k + 1 if mono else 0
    plan = {
        "n_reps": reps, "n_folds": k, "modes": list(data.modes), "versions": list(data.versions),
        "trials": trials, "ridge_alphas": alphas, "inner_folds_min": min(inner), "inner_folds_max": max(inner),
        "stage_a": stage_a, "stage_a_ridge_inner": ridge_inner, "stage_b": stage_b, "final": final,
        "diagnostics": curve + split + monotone,
    }
    plan["total"] = stage_a + ridge_inner + stage_b + final + plan["diagnostics"]
    return plan


def feature_summary(data: TaskData) -> list[dict]:
    """Per feature version: input columns, columns kept by the rare-column rule on all
    development records, records, groups and kept columns per record."""
    n_groups = int(len(np.unique(data.groups)))
    rows = []
    for version, columns in data.info["feature_groups"].items():
        composition = [c for c in columns if is_composition_column(c)]
        kept = frequent_composition_columns(data.X[composition], data.groups, data.min_element_groups) if composition else []
        n_kept = len(columns) - len(composition) + len(kept)
        rows.append({
            "feature_version": version, "participates": version in data.versions, "n_input_columns": len(columns),
            "n_kept_columns": n_kept, "n_dropped_rare_columns": len(composition) - len(kept),
            "n_dev_records": data.n, "n_dev_groups": n_groups, "kept_columns_per_record": n_kept / data.n,
            "many_columns_warning": n_kept / data.n > 1 / 3,
        })
    return rows


# ------------------------------------------------------------- training


@dataclass
class TrainOutput:
    task_id: str
    selection: dict
    development: dict
    final_model: dict
    fold_models: dict
    tables: dict[str, pd.DataFrame]
    final_oof: np.ndarray
    final_fit_pred: np.ndarray
    checks: list[dict] = field(default_factory=list)


def _metrics_subset(metrics: Mapping) -> dict:
    keys = ("mae_mean", "mae_std", "rmse_mean", "rmse_std", "r2_mean", "r2_std", "n_r2_undefined", "oof_r2", "rep_std")
    return {k: metrics[k] for k in keys}


def _fold_models(final: FinalStage) -> dict:
    """Fold pipelines on the main folds: the locked scheme (unless it is a control) and the RF,
    ExtraTrees and LightGBM comparison schemes."""
    entries: dict[str, dict] = {}

    def add(fs, role: str) -> None:
        run = final.main_runs[fs.scheme_id]
        entry = entries.setdefault(fs.scheme_id, {
            "scheme_id": fs.scheme_id, "scheme": fs.scheme, "fold_pipelines": list(run["pipelines"]),
            "fold_kept_columns": [fi["kept_columns"] for fi in run["fold_info"]], "roles": [],
        })
        entry["roles"].append(role)

    if not final.locked.result.is_control:
        add(final.locked, "locked")
    for name, fs in final.comparison.items():
        add(fs, f"comparison_{name}")
    return entries


def _development(data: TaskData, results, final: FinalStage, tables: dict, diagnostics: dict, plan: dict) -> dict:
    samples = pd.DataFrame({
        "record_id": data.dev["record_id"].to_numpy(), "comp_key": data.dev["comp_key"].to_numpy(),
        "group_id": data.groups, "cv_fold": data.dev["cv_fold"].to_numpy(dtype=np.int64), "y": data.y,
        "base_y": data.base if data.base is not None else np.full(data.n, np.nan),
    })[list(SAMPLE_COLUMNS)]
    fold_columns = pd.DataFrame([
        {"scheme_id": r.scheme_id, "rep": fi["rep"], "fold": fi["fold"], "kept_columns": fi["kept_columns"],
         "dropped_columns": fi["dropped_columns"]}
        for r in results.values() for fi in r.fold_info
    ])
    schemes = {}
    for r in results.values():
        schemes[r.scheme_id] = {
            "label": r.label, "stage": r.stage, "source": r.source, "scheme": r.scheme, "metrics": r.metrics,
            "fold_metrics": pd.DataFrame([{
                "rep": fi["rep"], "fold": fi["fold"], "n": int(r.fold_n[fi["rep"], fi["fold"]]),
                "mae": float(r.fold_mae[fi["rep"], fi["fold"]]), "rmse": float(r.fold_rmse[fi["rep"], fi["fold"]]),
                "r2": float(r.fold_r2[fi["rep"], fi["fold"]]), "train_mae": fi.get("train_mae"),
                "n_warnings": fi["n_warnings"], "used_columns": fi.get("used_columns"),
                "monotone_active": fi["monotone_active"], "monotone_inactive": fi["monotone_inactive"],
            } for fi in r.fold_info]),
            "oof": r.oof, "t_oof": r.t_oof, "t_std": r.t_std,
        }
    return {
        "samples": samples,
        "fold_columns": fold_columns,
        "stage_a": {"results": tables["stage_a_results"], "schemes": schemes},
        "nested": {r.scheme_id: {"folds": pd.DataFrame(r.nested), "oof": r.oof}
                   for r in results.values() if r.nested is not None},
        "final_tuning": {sid: {"tuning": fs.tuning, "trials": fs.trials}
                         for sid, fs in final.finals.items() if fs.tuning is not None},
        "main_fold_oof": {sid: np.asarray(run["oof"]) for sid, run in final.main_runs.items()},
        "final_oof": tables["final_oof"],
        "final_fit_pred": np.asarray(final.final_fit["pred"], dtype=float),
        "tables": tables,
        "diagnostics": diagnostics,
        "plan": plan,
    }


def train_task(data: TaskData, cfg: Mapping, plan: Mapping | None = None) -> TrainOutput:
    """Stages A-F for one task (no files are written here)."""
    require_dev_only(data.dev)
    modeling = cfg["modeling"]
    plan = dict(plan or plan_fits(data, cfg))
    progress = FitProgress(log, data.task_id, plan["total"])
    features = feature_summary(data)
    for row in features:
        log.info("[%s] features %-10s %3d inputs -> %3d kept on all dev records (%d records, %d groups, %.3f per record)%s%s",
                 data.task_id, row["feature_version"], row["n_input_columns"], row["n_kept_columns"], row["n_dev_records"],
                 row["n_dev_groups"], row["kept_columns_per_record"], "" if row["participates"] else " [no hypothesis: not compared]",
                 " [WARNING: more than 1/3 per record]" if row["many_columns_warning"] else "")
    if data.unavailable_modes:
        log.info("[%s] unavailable modes: %s", data.task_id, data.unavailable_modes)

    results = run_stage_a(data, cfg, progress)
    tuned = run_stage_b(data, results, cfg, progress)
    results[tuned.scheme_id] = tuned
    selection = select_scheme(data, results, cfg)
    progress.log("stage D: locked %s (%s; rule %s; agreement %.2f)", selection["locked_id"], selection["status"],
                 selection["rule"]["rule"], selection["selection_agreement"])
    final = finalize(data, results, selection, cfg, progress)

    # stage F: diagnostics (descriptive only)
    floor = results[selection["floor_id"]]
    locked = final.locked.result
    stab = stability_tables(data, results, selection, cfg)
    tuning_df, tuning_row = tuning_effect(results, final.comparison["LightGBM"], cfg)
    diag = final.diagnostic
    note = None if diag.scheme_id == final.locked.scheme_id else \
        f"the locked scheme is a control; shown for the best non-control scheme {diag.scheme_id}"
    split_df, split_summary = split_sensitivity(data, diag, final.main_runs[diag.scheme_id], cfg, progress)
    curve_df, curve_summary = learning_curve(data, diag, floor, cfg, note, progress)
    mono_df, mono_summary = monotone_comparison(data, results, cfg, progress)
    top_share = top_group_error_share(locked, data)
    within = within_key_reference(data, locked.mae)
    dev_check = development_check(data, results, locked, cfg)
    progress.log("stage F: diagnostics done")

    tables = {
        "stage_a_results": stage_a_table(results, selection, data),
        "fold_records": stab["fold_records"],
        "fold_composition": stab["fold_composition"],
        "overall_table": stab["overall_table"],
        "stability_table": stab["stability_table"],
        "assessment_table": stab["assessment_table"],
        "tree_comparison": tree_comparison(results, cfg),
        "tuning_effect": tuning_df,
        "selection_stability": selection_stability(results, selection, data.n_reps),
        "feature_version_comparison": feature_version_comparison(results, cfg),
        "physics_base_comparison": physics_base_comparison(results, data),
        "split_sensitivity": split_df,
        "learning_curve": curve_df,
        "param_stability": param_stability(results, cfg),
        "monotone_comparison": mono_df,
        "final_oof": final_oof_table(data, final.locked, final.final_run),
        "group_mae": group_mae(data, final.final_run, floor),
    }
    inner = [rec["n_inner_folds"] for r in results.values() if r.nested for rec in r.nested]
    gp_best = best_result(results, "GP")
    train_folds = [fi["train_mae"] for fi in final.final_run["fold_info"] if fi.get("train_mae") is not None]
    diagnostics = {
        "diagnostic_scheme": diag.scheme_id,
        "learning_curve": curve_summary,
        "monotone": mono_summary,
        "tuning_effect": tuning_row,
        "train_vs_cv": {
            "scheme_id": final.locked.scheme_id, "train_mae_final_fit": final.final_fit.get("train_mae"),
            "train_mae_main_folds": float(np.mean(train_folds)) if train_folds else None,
            "cv_mae_mean": locked.mae,
        },
        "gp_uncertainty": {"scheme_id": gp_best.scheme_id, **(gp_uncertainty(gp_best, data) or {})},
        "inner_folds": {"min": min(inner), "max": max(inner), "n_outer_folds": len(inner),
                        "n_with_two": sum(n == 2 for n in inner), "n_untuned": sum(n == 0 for n in inner)},
        "split_sensitivity": "done" if split_summary is not None else "disabled",
        "physics_base": "done" if data.has_base else "not_applicable",
    }
    reason = selection_reason(selection, results, data, cfg, tuning_row, top_share)
    record = {
        "spec_version": SPEC_VERSION,
        "data_commit": data.info["data_commit"],
        "code_commit": code_commit(paths.ROOT),
        "config_name": cfg["config_name"],
        "created_at": now_iso(),
        "task_id": data.task_id,
        "target": data.info["target"],
        "unit": data.info["unit"],
        "base_rule": data.info["base_rule"],
        "floor_control": selection["floor_control"],
        "task_fingerprint": data.info["task_fingerprint"],
        "scheme": final.locked.scheme,
        "scheme_id": final.locked.scheme_id,
        "tuned": locked.label in NESTED_LABELS,
        "tuning": final.locked.tuning,
        "kept_columns": final.final_fit["kept_columns"],
        "dropped_columns": final.final_fit["dropped_columns"],
        "cv_metrics": _metrics_subset(locked.metrics),
        "selection_fold_mae": locked.fold_mae.ravel().tolist(),
        "selection_source": locked.source,
        "n_reps": data.n_reps,
        "rep_choices": selection["rep_choices"],
        "selection_agreement": selection["selection_agreement"],
        "beats_floor_reps": selection["beats_floor_reps"],
        "floor_mae": selection["floor_mae"],
        "improvement_vs_floor_pct": selection["improvement_vs_floor_pct"],
        "development_check": dev_check,       # protocol 2.3: verdict against the strongest trivial prediction in CV
        "top_group_error_share": top_share["share"],
        "within_key_sd_ref": within,
        "cv_stability": stab["cv_stability"],
        "assessment": stab["assessment"],
        "split_sensitivity": split_summary,
        "n_dev_records": data.n,
        "n_dev_groups": int(len(np.unique(data.groups))),
        "n_folds": data.n_folds,
        "status": selection["status"],
        "reason": reason,
        "comparison_schemes": {name: {"scheme_id": fs.scheme_id, "scheme": fs.scheme, "tuning": fs.tuning}
                               for name, fs in final.comparison.items()},
        "monotone_confirmed": bool(modeling["monotone_confirmed"].get(data.task_id, False)),
        "config": task_config(cfg, data.task_id)["modeling"],
        "software": software_versions(),
        # Additional records for the report and the notebooks.
        "selection_rule": selection["rule"],
        "top_error_group": top_share,
        "feature_versions": list(data.versions),
        "modes": {"available": list(data.modes), "unavailable": dict(data.unavailable_modes)},
        "feature_summary": features,
        "diagnostics": diagnostics,
    }
    selection_record = to_native(record)
    development = _development(data, results, final, tables, diagnostics, plan)
    development["selection"] = selection_record
    final_model = {
        "scheme": selection_record["scheme"], "pipeline": final.final_fit["pipeline"],
        "kept_columns": selection_record["kept_columns"], "software": selection_record["software"],
    }
    log.info("[%s] locked %s: CV MAE %.4g ± %.3g vs floor %s %.4g (%s)", data.task_id, final.locked.scheme_id,
             locked.mae, locked.metrics["mae_std"] or 0.0, selection["floor_control"], selection["floor_mae"],
             selection["status"])
    log.info("[%s] development verdict: %s (gain %s%% over the strongest control %s, CV MAE %.4g; paired interval of "
             "the MAE difference [%.4g, %.4g])", data.task_id, dev_check["verdict"],
             "n/a" if dev_check["improvement_pct"] is None else f"{dev_check['improvement_pct']:.1f}",
             dev_check["strongest"], dev_check["strongest_cv_mae"], *dev_check["difference_ci"])
    return TrainOutput(
        task_id=data.task_id, selection=selection_record, development=development, final_model=final_model,
        fold_models=_fold_models(final), tables=tables, final_oof=np.asarray(final.final_run["oof"], dtype=float),
        final_fit_pred=np.asarray(final.final_fit["pred"], dtype=float),
    )


# ------------------------------------------------------- pre-save checks


def _check(name: str, problems: list[str], detail: Mapping | None = None) -> dict:
    return {"check": name, "passed": not problems, "problems": list(problems), "detail": dict(detail or {})}


def pre_save_checks(data: TaskData, out: TrainOutput) -> list[dict]:
    """Checks 1-4 (check 5 runs after the model file is written)."""
    selection, groups = out.selection, data.info["feature_groups"]
    checks = []

    problems = [f"scheme: {p}" for p in check_scheme(selection["scheme"], groups, data.has_base)]
    for name, comp in selection["comparison_schemes"].items():
        problems += [f"comparison scheme {name}: {p}" for p in check_scheme(comp["scheme"], groups, data.has_base)]
    native = json_problems(selection)
    problems += [f"selection.json: {p}" for p in native[:20]]
    if not native and json_round_trip(selection) != selection:
        problems.append("selection changes when written as JSON and read back")
    checks.append(_check("scheme_and_json_round_trip", problems))

    problems = []
    if out.final_model["pipeline"] is not None:
        problems += nonstandard_components(out.final_model["pipeline"], "final_model")
    for sid, entry in out.fold_models.items():
        for k, pipeline in enumerate(entry["fold_pipelines"]):
            problems += nonstandard_components(pipeline, f"fold_models[{sid}][{k}]")
    checks.append(_check("standard_classes_only", problems))

    scheme = json_round_trip(selection["scheme"])
    rerun = oof_predict(scheme, data.X, data.y, data.base, data.groups, data.folds[0])
    diff = float(np.max(np.abs(rerun["oof"] - out.final_oof)))
    same = bool(np.allclose(rerun["oof"], out.final_oof, rtol=1e-6, atol=1e-8))
    checks.append(_check("final_oof_reproduced_from_json_scheme",
                         [] if same else [f"recomputed main-fold OOF differs from final_oof (max abs diff {diff:.3g})"],
                         {"max_abs_diff": diff}))

    problems = []
    records = out.tables["fold_records"]
    expected = sorted((r, k) for r in range(data.n_reps) for k in range(data.n_folds))
    for sid, part in records.groupby("scheme_id", sort=False):
        if sorted(zip(part["rep"].tolist(), part["fold"].tolist(), strict=True)) != expected:
            problems.append(f"fold_records of {sid} do not cover the same (rep, fold) pairs")
    locked = records.loc[records["scheme_id"].eq(selection["scheme_id"])].sort_values(["rep", "fold"], kind="mergesort")
    if locked["mae"].tolist() != selection["selection_fold_mae"]:
        problems.append("fold_records MAE of the locked scheme differ from selection_fold_mae")
    row = out.tables["stability_table"].loc[lambda t: t["scheme_id"].eq(selection["scheme_id"])]
    cv = selection["cv_metrics"]
    if len(row) != 1:
        problems.append("stability_table has no single row for the locked scheme")
    else:
        sd = row["mae_sd"].iloc[0]
        sd = None if pd.isna(sd) else float(sd)
        if float(row["mae_mean"].iloc[0]) != cv["mae_mean"] or sd != cv["mae_std"]:
            problems.append("stability_table mae_mean / mae_sd differ from cv_metrics")
    checks.append(_check("stability_matches_selection", problems))
    return checks


# ---------------------------------------------------------------- saving


def _csv_ready(frame: pd.DataFrame) -> pd.DataFrame:
    """Lists and dicts in cells become JSON strings."""
    out = frame.copy()
    for column in out.columns:
        if out[column].dtype == object:
            out[column] = out[column].map(
                lambda v: json.dumps(to_native(v), ensure_ascii=False) if isinstance(v, (list, tuple, dict)) else v
            )
    return out


def save_task(data: TaskData, out: TrainOutput) -> dict:
    """Pre-save checks 1-4, write tables and models, check 5 (reload and predict), then
    development.joblib and selection.json last. Any failure stops with nothing kept."""
    checks = pre_save_checks(data, out)
    failed = [c for c in checks if not c["passed"]]
    if failed:
        raise PreSaveCheckError(data.task_id, [f"{c['check']}: {p}" for c in failed for p in c["problems"]])
    folder = paths.run_dir(data.task_id)
    selection_path = folder / "selection.json"
    selection_path.unlink(missing_ok=True)           # written last: its presence marks a complete save
    written: list[Path] = []
    try:
        for name in TABLE_NAMES:
            written.append(write_csv(_csv_ready(out.tables[name]), folder / "tables" / f"{name}.csv"))
        written.append(write_joblib(out.fold_models, folder / "fold_models.joblib"))
        model_path = write_joblib(out.final_model, folder / "final_model.joblib")
        written.append(model_path)
        loaded = read_joblib(model_path)
        pred = predict_saved(loaded["scheme"], loaded["pipeline"], data.X, data.base)
        problems = []
        if loaded["scheme"] != out.selection["scheme"]:
            problems.append("final_model.joblib scheme differs from selection.json")
        if not np.array_equal(pred, out.final_fit_pred):
            problems.append(f"reloaded final model does not reproduce final_fit_pred exactly "
                            f"(max abs diff {float(np.max(np.abs(pred - out.final_fit_pred))):.3g})")
        checks.append(_check("reload_reproduces_final_fit", problems))
        if problems:
            raise PreSaveCheckError(data.task_id, [f"reload_reproduces_final_fit: {p}" for p in problems])
        out.development["pre_save_checks"] = checks
        written.append(write_joblib(out.development, folder / "development.joblib"))
        write_json(out.selection, selection_path)
        written.append(selection_path)
    except BaseException:
        for path in written:
            path.unlink(missing_ok=True)
        selection_path.unlink(missing_ok=True)
        raise
    out.checks = checks
    log.info("[%s] pre-save checks passed (%s); wrote %s", data.task_id, ", ".join(c["check"] for c in checks),
             ", ".join(paths.rel_to_root(p) for p in written if p.suffix != ".csv") + f" and {len(TABLE_NAMES)} tables")
    return {"files": [paths.rel_to_root(p) for p in written], "checks": checks}


# ------------------------------------------------------------------- run


def _write_summary(cfg: Mapping, summary: Mapping) -> Path:
    record = {
        "spec_version": SPEC_VERSION, "created_at": now_iso(), "config_name": cfg["config_name"],
        "code_commit": code_commit(paths.ROOT), "data_commit": cfg["data"]["commit"], "tasks": dict(summary),
    }
    return write_json(to_native(record), paths.run_dir() / SUMMARY_FILE)


def run(cfg: Mapping, task_ids: Iterable[str] | None = None) -> dict[str, dict]:
    """Train the selected tasks; returns a status record per task (also in runs/train_summary.json)."""
    task_ids = select_tasks(cfg, task_ids)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    summary: dict[str, dict] = {}
    loaded: list[LoadedTask] = []
    for task_id in task_ids:
        try:
            task = load_task(task_id, cfg)
        except TrainInputError as exc:
            log.error("%s", exc)
            summary[task_id] = {"status": "input_check_failed", "reason": "; ".join(exc.problems)}
            continue
        if task.data is None:
            reason = task.info.get("readiness_reason")
            log.info("task %s: not ready for modeling (%s); only the status is recorded", task_id, reason)
            if any((paths.run_dir(task_id) / name).exists() for name in OUTPUT_FILES):
                log.warning("task %s: files from an earlier train run remain in %s", task_id,
                            paths.rel_to_root(paths.run_dir(task_id)))
            summary[task_id] = {"status": "not_ready", "evaluation_scope": task.info.get("evaluation_scope"),
                                "reason": reason}
            continue
        loaded.append(task)
    plans = {t.task_id: plan_fits(t.data, cfg) for t in loaded}
    for t in loaded:
        p = plans[t.task_id]
        log.info("task %s: planned fits ~%d (stage A %d + %d inner Ridge fits, stage B %d, final ~%d, diagnostics ~%d); "
                 "n_reps=%d, K=%d, modes=%s, versions=%s, trials=%d, inner folds %d-%d",
                 t.task_id, p["total"], p["stage_a"], p["stage_a_ridge_inner"], p["stage_b"], p["final"],
                 p["diagnostics"], p["n_reps"], p["n_folds"], p["modes"], p["versions"], p["trials"],
                 p["inner_folds_min"], p["inner_folds_max"])
        if p["n_reps"] == 1:
            log.warning("task %s: repeats = 1, so stability across partitions cannot be checked", t.task_id)
    if loaded:
        log.info("planned fits in total ~%d for %d task(s)", sum(p["total"] for p in plans.values()), len(loaded))
    for t in loaded:
        start = time.perf_counter()
        with timed(log, f"task {t.task_id}"):
            out = train_task(t.data, cfg, plans[t.task_id])
            saved = save_task(t.data, out)
        summary[t.task_id] = {
            "status": out.selection["status"], "scheme_id": out.selection["scheme_id"],
            "floor_control": out.selection["floor_control"], "cv_mae_mean": out.selection["cv_metrics"]["mae_mean"],
            "floor_mae": out.selection["floor_mae"], "improvement_vs_floor_pct": out.selection["improvement_vs_floor_pct"],
            "n_reps": out.selection["n_reps"], "elapsed": format_seconds(time.perf_counter() - start),
            "files": saved["files"],
        }
    _write_summary(cfg, summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = base_parser("train", "Model selection (controls, nested CV, selection, diagnostics, checks).")
    args = parser.parse_args(argv)
    setup_logging("train", args.log_level)
    try:
        return _main(args)
    finally:
        close_logging()


def _main(args) -> int:
    try:
        cfg = resolve_config(args.config)
        task_ids = select_tasks(cfg, args.tasks)
    except ConfigError as exc:
        log.error("%s", exc)
        return 2
    try:
        with timed(log, "train"):
            summary = run(cfg, task_ids)
    except Exception:
        log.exception("train stopped by an error")
        raise
    failed = [t for t, s in summary.items() if s["status"] == "input_check_failed"]
    if failed:
        log.error("input checks failed for: %s (re-run prepare with the same config)", ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
