"""Evaluation and interpretation of the locked schemes: consistency and load
reproduction checks, the single test evaluation, the locked scheme's CV stability against the
test result, error analysis, out-of-fold SHAP, permutation importance and feature effects on the
development records (descriptive), export, the separate-process load check and the
list of usable models.

    python -m mpeaml.evaluate [--config FILE] [--tasks TASK ...] [--log-level LEVEL]

Nothing is fitted or tuned: the model, mode, parameters, features and preprocessing locked by
`train` are evaluated as they are, and only the locked scheme meets the test set. Tasks are
independent: a failed check stops that task only and its reasons are recorded.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from pathlib import Path

import pandas as pd

from . import SPEC_VERSION, paths
from .cli import base_parser, close_logging, setup_logging, timed
from .config import ConfigError, resolve_config, select_tasks
from .evaluation import (
    GROUP_COLUMNS,
    LAYER1_COLUMNS,
    LAYER2_COLUMNS,
    LOCKED_STABILITY_COLUMNS,
    PREDICTION_COLUMNS,
    STATUS_CHECK_FAILED,
    STATUS_EVALUATED,
    STATUS_NOT_PREPARED,
    STATUS_NOT_READY,
    STATUS_NOT_TRAINED,
    consistency_checks,
    coverage_errors,
    development_group_table,
    development_predictions,
    evaluate_test,
    frame_records,
    group_summary,
    int_columns,
    large_errors,
    layer1_row,
    layer2_row,
    locked_stability,
    make_run_id,
    test_reason,
)
from .export import (
    ALL_TARGETS_DIR,
    ALL_TARGETS_FILE,
    RunContext,
    element_dict_records,
    export_bundle,
    deliverables,
    independent_check_samples,
    independent_load_check,
    record_stale,
    usability,
    write_model_card,
)
from .fileio import code_commit, now_iso, read_csv, read_json, software_versions, to_native, write_csv, write_joblib, write_json
from .importance import task_importance
from .interpret import task_shap

log = logging.getLogger("mpeaml.evaluate")  # not __name__: it is "__main__" under `python -m`


# ------------------------------------------------------------- one task


def _status_result(task_id: str, info: Mapping, status: str, reason: str, checks=None) -> dict:
    """Record of a task that is not evaluated: its status and reason only (no results invented).
    `info` is task.json, or the task's target and unit when task.json is missing."""
    repro = next((c["status"] for c in checks or [] if c["check"] == "load_reproduction"), "not_run")
    return {
        "task_id": task_id, "status": status, "reason": reason, "info": info,
        "evaluation_scope": info.get("evaluation_scope"), "selection": None, "checks": list(checks or []),
        "locked_is_control": None, "repro_check": repro, "test": None, "task": None,
        "layer1": layer1_row(task_id, info, None, status, reason),
        "layer2": layer2_row(task_id, None, None, repro) if info.get("modeling_ready") else None,
        "locked_stability": None,
    }


def evaluate_task(task_id: str, cfg: Mapping, ctx: RunContext, elements: list[dict]) -> dict:
    """Checks, test evaluation, stability, error analysis, SHAP and export of one task."""
    folder = paths.run_dir(task_id)
    if not (folder / "task.json").is_file():
        task_cfg = cfg["tasks"][task_id]
        return _status_result(task_id, {"target": task_cfg["target"], "unit": task_cfg["unit"]},
                              STATUS_NOT_PREPARED, "task.json is missing; run prepare")
    info = read_json(folder / "task.json")
    if not info.get("modeling_ready"):
        return _status_result(task_id, info, STATUS_NOT_READY, info.get("readiness_reason") or "not ready")
    if not (folder / "selection.json").is_file():
        return _status_result(task_id, info, STATUS_NOT_TRAINED, "selection.json is missing; run train")

    checks, task = consistency_checks(task_id, info, cfg, ctx.software)
    for c in checks:
        log.info("[%s] check %d %-17s %s%s", task_id, c["item"], c["check"], c["status"],
                 "" if not c["problems"] else ": " + "; ".join(c["problems"]))
    if task is None:
        problems = [f"{c['check']}: {p}" for c in checks for p in c["problems"]]
        log.error("[%s] consistency checks failed; the test evaluation of this task is stopped", task_id)
        return _status_result(task_id, info, STATUS_CHECK_FAILED, "; ".join(problems), checks)

    selection = task.selection
    test = evaluate_test(task) if task.has_test else None
    dev_predictions = development_predictions(task)
    evaluated = test["predictions"] if test is not None else dev_predictions
    groups = pd.concat(([test["group_table"]] if test is not None else []) + [development_group_table(task)],
                       ignore_index=True)[list(GROUP_COLUMNS)]
    large, large_summary = large_errors(evaluated)
    coverage = coverage_errors(evaluated)
    fold_composition = read_csv(folder / "tables" / "fold_composition.csv")
    stability = locked_stability(task_id, selection, fold_composition, test)
    if test is not None:
        log.info("[%s] test (%d records, %d groups): MAE %.4g vs floor %s %.4g (%s); position %s (percentile %.2f)",
                 task_id, test["n_test_records"], test["n_test_groups"], test["metrics"]["mae"],
                 selection["floor_control"], test["floor_mae"], "beats floor" if test["beats_floor"] else "not below floor",
                 test["test_position"], test["test_percentile"])
    else:
        log.info("[%s] %s: no test set; development OOF only (not an independent test)", task_id, task.scope)

    with timed(log, f"[{task_id}] out-of-fold SHAP"):
        shap = task_shap(task.fold_models, selection, task.dev, info["unit"], info["element_classes"], cfg)
    with timed(log, f"[{task_id}] permutation importance and feature effects (development records)"):
        importance = task_importance(task, cfg["evaluation"]["importance"])
    export = export_bundle(task, ctx, elements)
    status = selection["status"]
    return {
        "task_id": task_id, "status": STATUS_EVALUATED, "reason": test_reason(task, test), "info": info,
        "evaluation_scope": task.scope, "selection": selection, "checks": checks,
        "locked_is_control": task.locked_is_control, "repro_check": "passed", "task": task, "test": test,
        "dev_predictions": dev_predictions, "evaluated_predictions": evaluated, "group_comparison": groups,
        "development_groups": group_summary(development_group_table(task)),
        "large_errors": large, "large_error_summary": large_summary, "coverage_errors": coverage,
        "shap": shap, "importance": importance, "export": export,
        "layer1": layer1_row(task_id, info, selection, status, test_reason(task, test), test),
        "layer2": layer2_row(task_id, selection, task.development, "passed"),
        "locked_stability": stability,
    }


# ------------------------------------------------------------- outputs


def _one_row(row: Mapping | None, columns) -> pd.DataFrame:
    return pd.DataFrame([row] if row is not None else [], columns=list(columns))


def task_tables(result: Mapping) -> dict[str, pd.DataFrame]:
    """runs/<task_id>/tables/*.csv written by evaluate."""
    test = result["test"]
    shap = result["shap"]
    return {
        "test_predictions": test["predictions"] if test is not None else pd.DataFrame(columns=list(PREDICTION_COLUMNS)),
        "metrics_layer1": _one_row(result["layer1"], LAYER1_COLUMNS),
        "metrics_layer2": _one_row(result["layer2"], LAYER2_COLUMNS),
        "locked_stability": _one_row(result["locked_stability"], LOCKED_STABILITY_COLUMNS),
        "group_comparison": result["group_comparison"],
        "large_errors": result["large_errors"],
        "coverage_errors": result["coverage_errors"],
        "shap_global": shap["global"],
        "shap_values": shap["values"],
        "tree_shap_agreement": shap["agreement"],
        "perm_importance": result["importance"]["table"],
        "perm_importance_folds": result["importance"]["folds"],
        "feature_effects": result["importance"]["effects"],
        "base_gap_by_system": result["importance"]["base_gap"],
    }


def _test_summary(test: Mapping | None) -> dict | None:
    if test is None:
        return None
    return {k: v for k, v in test.items() if k not in ("predictions", "group_table")}


def _shap_summary(shap: Mapping) -> dict:
    locked = shap["results"].get(shap["locked_scheme_id"]) if shap["status"] == "done" else None
    top = shap["global"].loc[shap["global"]["scheme_id"].eq(shap["locked_scheme_id"]) & shap["global"]["top10"]] \
        if locked is not None else shap["global"].iloc[0:0]
    return {
        "status": shap["status"], "note": shap["note"], "locked_scheme_id": shap["locked_scheme_id"],
        "comparison_ids": shap["comparison_ids"], "explained_records": shap["explained_records"],
        "schemes": {sid: {"roles": r["roles"], "explainer": r["explainer"], "n_folds": r["n_folds"],
                          "n_background": r["n_background"], "additivity": r["additivity"],
                          "dropped_folds": {k: v for k, v in r["dropped_folds"].items() if v}}
                    for sid, r in shap["results"].items()},
        "locked_top10": frame_records(top),
        "tree_agreement": frame_records(shap["agreement"]),
        "limitations": shap["limitations"],
    }


def evaluation_json(result: Mapping, ctx: RunContext) -> dict:
    """runs/<task_id>/evaluation.json: the JSON-native summary read by the report and notebooks."""
    info, selection = result["info"], result["selection"]
    usable, reasons = usability(result)
    return to_native({
        "spec_version": SPEC_VERSION, "run_id": ctx.run_id, "created_at": ctx.created_at,
        "config_name": ctx.config_name, "code_commit": ctx.code_commit, "data_commit": info["data_commit"],
        "task_id": result["task_id"], "target": info["target"], "unit": info["unit"], "status": result["status"],
        "selection_status": selection["status"], "evaluation_scope": result["evaluation_scope"],
        "scheme_id": selection["scheme_id"], "scheme": {k: selection["scheme"][k] for k in ("model", "mode", "feature_version")},
        "tuned": selection["tuned"], "floor_control": selection["floor_control"], "reason": result["reason"],
        "checks": result["checks"], "repro_check": result["repro_check"],
        "layer1": result["layer1"], "layer2": result["layer2"], "locked_stability": result["locked_stability"],
        "test": _test_summary(result["test"]), "development_groups": result["development_groups"],
        "large_errors": {"summary": result["large_error_summary"], "records": frame_records(result["large_errors"])},
        "coverage_errors": frame_records(result["coverage_errors"]),
        "coverage_note": "coverage status is a warning only; no record is dropped because of it",
        "shap": _shap_summary(result["shap"]), "importance": result["importance"]["summary"],
        "export": result["export"], "load_check": result["load_check"],
        "model_card": result.get("model_card"), "usable": usable, "not_usable_reasons": reasons,
        "software": ctx.software,
    })


def write_task_outputs(result: Mapping, ctx: RunContext) -> list[Path]:
    """Tables, evaluation.joblib and evaluation.json of one evaluated task."""
    folder = paths.run_dir(result["task_id"])
    written = [write_csv(int_columns(table), folder / "tables" / f"{name}.csv") for name, table in task_tables(result).items()]
    record = {
        "run_id": ctx.run_id, "spec_version": SPEC_VERSION, "created_at": ctx.created_at, "task_id": result["task_id"],
        "status": result["status"], "checks": result["checks"], "evaluation": {
            "layer1": result["layer1"], "layer2": result["layer2"], "test": _test_summary(result["test"]),
            "development_groups": result["development_groups"],
        },
        "locked_stability": result["locked_stability"],
        "predictions": {"evaluated": result["evaluated_predictions"], "development_oof": result["dev_predictions"]},
        "group_comparison": result["group_comparison"],
        "large_errors": {"table": result["large_errors"], "summary": result["large_error_summary"]},
        "coverage_errors": result["coverage_errors"],
        "shap": result["shap"], "importance": result["importance"]["summary"], "export": result["export"],
        "load_check": result["load_check"], "software": ctx.software,
    }
    written.append(write_joblib(record, folder / "evaluation.joblib"))
    written.append(write_json(evaluation_json(result, ctx), folder / "evaluation.json"))
    return written


def all_targets(results: Mapping[str, Mapping], ctx: RunContext) -> tuple[dict, list[Path]]:
    """runs/all_targets_evaluation.joblib and its CSV copies in runs/all_targets/."""
    layer1 = pd.DataFrame([r["layer1"] for r in results.values()], columns=list(LAYER1_COLUMNS))
    layer2 = pd.DataFrame([r["layer2"] for r in results.values() if r["layer2"] is not None], columns=list(LAYER2_COLUMNS))
    stability = pd.DataFrame([r["locked_stability"] for r in results.values() if r["locked_stability"] is not None],
                             columns=list(LOCKED_STABILITY_COLUMNS))
    evaluated = [r for r in results.values() if r["status"] == STATUS_EVALUATED]
    groups = pd.concat([r["group_comparison"].assign(task_id=r["task_id"]) for r in evaluated], ignore_index=True) \
        if evaluated else pd.DataFrame(columns=["task_id", *GROUP_COLUMNS])
    groups = groups[["task_id", *GROUP_COLUMNS]]
    parts = []
    for r in evaluated:
        parts.append(r["dev_predictions"])
        if r["test"] is not None:
            parts.append(r["test"]["predictions"])
    predictions = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=list(PREDICTION_COLUMNS))
    if predictions.duplicated(["task_id", "record_id"]).any():
        raise AssertionError("the long prediction table must have one row per (task_id, record_id)")
    record = {
        "run_id": ctx.run_id, "spec_version": SPEC_VERSION, "created_at": ctx.created_at,
        "metrics_layer1": layer1, "metrics_layer2": layer2, "locked_stability": stability,
        "group_comparison": groups, "predictions": predictions,
    }
    runs = paths.run_dir()
    written = [write_joblib(record, runs / ALL_TARGETS_FILE)]
    for name in ("metrics_layer1", "metrics_layer2", "locked_stability", "group_comparison", "predictions"):
        written.append(write_csv(int_columns(record[name]), runs / ALL_TARGETS_DIR / f"{name}.csv"))
    return record, written


# ------------------------------------------------------------------- run


def run(cfg: Mapping, task_ids: Iterable[str] | None = None) -> dict:
    """Evaluate the selected tasks; returns the deliverables record (runs/deliverables.json)."""
    task_ids = select_tasks(cfg, task_ids)
    ctx = RunContext(run_id=make_run_id(), created_at=now_iso(), config_name=cfg["config_name"],
                     code_commit=code_commit(paths.ROOT), data_commit=cfg["data"]["commit"],
                     software=software_versions())
    log.info("evaluate run_id %s; software %s", ctx.run_id, ctx.software)
    elements = element_dict_records()
    results: dict[str, dict] = {}
    for task_id in task_ids:
        with timed(log, f"task {task_id}"):
            results[task_id] = evaluate_task(task_id, cfg, ctx, elements)
        log.info("[%s] %s: %s", task_id, results[task_id]["status"], results[task_id]["reason"])

    exported = [r for r in results.values() if r["status"] == STATUS_EVALUATED]
    n_samples = int(cfg["evaluation"]["independent_check_samples"])
    written: list[Path] = []
    independent = {"status": "not_run", "reason": "no bundle was exported", "tasks": {}, "files": []}
    if exported:
        samples = [independent_check_samples(r["task"], r["test"]["predictions"] if r["test"] else None, n_samples)
                   for r in exported]
        with timed(log, "independent load check (one separate process)"):
            independent = independent_load_check(samples, ctx)
        written += independent["files"]
    for r in exported:
        row = independent["tasks"].get(r["task_id"])
        r["load_check"] = {"status": row["status"] if row else "failed", "max_abs_diff": row["max_abs_diff"] if row else None,
                           "n_samples": row["n_samples"] if row else None, "error": row["error"] if row else independent.get("reason"),
                           "versions": independent.get("versions")}
        card = write_model_card(r["task"], r, ctx, cfg)
        r["model_card"] = paths.rel_to_root(card)
        written.append(card)
        written.append(paths.model_dir(r["task_id"]) / "model_bundle.joblib")
        written += write_task_outputs(r, ctx)
    _, files = all_targets(results, ctx)
    written += files
    written.append(paths.run_dir() / "deliverables.json")     # written below, never stale
    stale = record_stale(written, task_ids, ctx)
    return deliverables(results, independent, ctx, written, stale, task_ids, list(cfg["tasks"]))


def main(argv: list[str] | None = None) -> int:
    parser = base_parser("evaluate", "Evaluation of the locked schemes: checks, test, SHAP, export.")
    args = parser.parse_args(argv)
    setup_logging("evaluate", args.log_level)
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
        with timed(log, "evaluate"):
            record = run(cfg, task_ids)
    except Exception:
        log.exception("evaluate stopped by an error")
        raise
    # not_ready is a valid state (only the status is recorded); these are not.
    failing = (STATUS_CHECK_FAILED, STATUS_NOT_TRAINED, STATUS_NOT_PREPARED)
    problems = {t: d["status"] for t, d in record["tasks"].items()
                if d["status"] in failing or (d["status"] == STATUS_EVALUATED and d["load_check"] != "passed")}
    for task_id, d in record["tasks"].items():
        log.info("task %-8s %-13s usable=%s %s", task_id, d["status"], d["usable"],
                 "" if d["usable"] else f"({'; '.join(d['not_usable_reasons'])})")
    if problems:
        log.error("tasks not evaluated or not exported cleanly: %s", problems)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
