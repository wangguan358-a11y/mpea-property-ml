"""Diagnostics and the CV stability assessment of `train`.

Everything here is descriptive: it never changes the locked scheme or the selection rules.
The one exception is the monotone check, whose failure means a wrong constraint mapping and
stops the run as a program error. In the split-sensitivity diagnostic, random KFold is an
explicit counterexample (it ignores the composition groups) and is never used for selection.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .models import fit_predict, monotone_mapping, oof_predict, to_target
from .selection import (
    LABELS,
    NESTED_LABELS,
    TUNED_LABEL,
    FinalScheme,
    SchemeResult,
    TaskData,
    best_result,
    evaluate_scheme,
    improvement_pct,
    sample_sd,
    scheme_id,
)
from .splits import balanced_group_folds, make_groups
from .tasks import task_input_key
from .tuning import bound_mark, relative_position

SPLIT_METHODS = ("random", "comp_key", "doi", "comp_key+doi")
RANDOM_KFOLD_NOTE = "counterexample: random KFold ignores composition groups (leaky); reference only, never used for selection"
STABILITY_GRADES = ("relatively_stable", "intermediate", "relatively_unstable")

STAGE_A_COLUMNS = (
    "scheme_id", "model", "estimator", "mode", "feature_version", "stage", "source", "tuned", "is_control",
    "n_folds", "cv_mae_mean", "cv_mae_std", "cv_rmse_mean", "cv_rmse_std", "cv_r2_mean", "cv_r2_std",
    "n_r2_undefined", "oof_r2", "rep_std", "improvement_vs_floor_pct", "rank", "within_tie", "is_floor",
    "is_locked", "train_mae_mean", "n_convergence_warnings", "gp_std_median", "gp_coverage95", "seconds",
)
FOLD_RECORD_COLUMNS = (
    "scheme_id", "model", "mode", "feature_version", "rep", "fold", "n_val_records", "mae", "rmse", "r2",
    "floor_mae_fold", "fold_impr_vs_floor_pct", "participates", "is_locked",
)
FOLD_COMPOSITION_COLUMNS = (
    "rep", "fold", "n_val_records", "n_val_groups", "n_val_dois", "n_val_systems", "val_group_ids",
    "y_val_std", "y_val_range", "n_train_records", "n_train_groups",
)
OVERALL_COLUMNS = (   # overall_table, with the SDs of the unified metrics table
    "scheme_id", "model", "mode", "feature_version", "is_locked", "n_folds", "cv_mae_mean", "cv_mae_std",
    "cv_rmse_mean", "cv_rmse_std", "cv_r2_mean", "cv_r2_std", "n_r2_undefined", "oof_r2", "rep_std",
    "floor_control", "floor_mae", "improvement_vs_floor_pct",
)
STABILITY_COLUMNS = (
    "scheme_id", "model", "mode", "feature_version", "is_locked", "is_control",
    "mae_mean", "mae_sd", "mae_cv_pct", "mae_max", "worst_fold",
    "rmse_mean", "rmse_sd", "rmse_cv_pct", "rmse_max",
    "r2_mean", "r2_sd", "r2_min", "r2_max", "n_r2_undefined",
    "beat_floor_rate", "fold_impr_median", "fold_impr_min", "rep_std", "worst_fold_shared",
)
ASSESSMENT_COLUMNS = (
    "scheme_id", "model", "mode", "feature_version", "is_locked", "is_control", "cv_mae_mean",
    "beat_floor_rate", "fold_impr_min", "mae_sd", "mae_max", "rank_accuracy", "rank_floor_gain",
    "rank_stability", "composite_rank", "composite_score", "stability_grade", "is_top",
)
TREE_COLUMNS = (
    "model", "scheme_id", "mode", "feature_version", "cv_mae_mean", "diff_mean_vs_rf", "diff_se_vs_rf",
    "rel_diff_pct_vs_rf", "n_folds_better_than_rf", "n_folds", "verdict", "train_mae_mean",
    "n_input_columns", "used_columns_mean", "used_columns_min", "used_columns_max",
)
TUNING_COLUMNS = (
    "mode", "feature_version", "untuned_scheme_id", "tuned_scheme_id", "untuned_cv_mae", "tuned_cv_mae",
    "improvement_pct", "beyond_tie", "one_se_cost_mean_outer", "n_outer_folds", "n_outer_untuned",
    "final_one_se_cost", "final_params",
)
SELECTION_STABILITY_COLUMNS = (
    "rep", "rank", "scheme_id", "model", "mode", "feature_version", "rep_mae_mean", "rep_mae_sd",
    "is_floor", "is_rep_choice", "is_locked",
)
VERSION_COLUMNS = (
    "model", "mode", "feature_version", "scheme_id", "original_scheme_id", "cv_mae", "cv_mae_original",
    "diff_mean", "diff_se", "rel_diff_pct", "n_folds_better", "n_folds", "verdict", "hypothesis",
)
PHYSICS_COLUMNS = (
    "role", "scheme_id", "model", "mode", "feature_version", "cv_mae_mean", "cv_mae_std", "improvement_vs_base_pct",
)
SPLIT_COLUMNS = (
    "method", "is_counterexample", "status", "scheme_id", "n_folds", "n_groups", "largest_group_share",
    "mae", "ratio_to_comp_key", "note",
)
CURVE_COLUMNS = (
    "scheme_id", "fold", "g", "draw", "n_train_groups", "n_train_records", "mae", "floor_mae", "status", "note",
)
PARAM_COLUMNS = (
    "scheme_id", "model", "param", "rep", "fold", "tuned", "n_inner_folds", "value", "low", "high", "log",
    "position", "mark", "spread", "stable", "n_at_strong", "n_at_weak",
)
MONOTONE_COLUMNS = (
    "variant", "scheme_id", "constraints", "cv_mae_mean", "cv_mae_std", "rel_diff_pct_vs_unconstrained",
    "n_folds", "within_tie", "active_by_fold", "inactive_by_fold", "skipped", "check_passed",
)
FINAL_OOF_COLUMNS = (
    "record_id", "comp_key", "group_id", "cv_fold", "y", "base_y", "pred", "pred_std", "residual", "abs_error",
    "scheme_id",
)
GROUP_MAE_COLUMNS = ("group_id", "comp_key", "cv_fold", "n_records", "model_mae", "floor_mae", "improvement_pct")


class MonotoneCheckError(AssertionError):
    """A constrained model is not monotone along a constrained column: the constraint mapping is
    wrong (a program error)."""


def _frame(rows: Sequence[Mapping], columns: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=list(columns))


def _none(value: float) -> float | None:
    return None if value is None or (isinstance(value, float) and math.isnan(value)) else float(value)


def _join(values) -> str | None:
    values = list(values)
    return ";".join(str(v) for v in values) if values else None


def _paired(a: SchemeResult, b: SchemeResult) -> dict:
    """Per-fold MAE differences a - b on the same (rep, fold): mean, SE, folds where a is better."""
    diff = (a.fold_mae - b.fold_mae).ravel()
    sd = sample_sd(diff)
    return {
        "diff_mean": float(diff.mean()),
        "diff_se": None if sd is None else sd / math.sqrt(diff.size),
        "n_better": int((diff < 0).sum()),
        "n": int(diff.size),
        "rel_pct": None if b.mae == 0 else 100.0 * (a.mae - b.mae) / b.mae,
    }


def _verdict(paired: Mapping, tie_pct: float) -> str:
    """comparable if |mean difference| <= 1 SE or |relative difference| <= tie_pct, else better / worse."""
    se, rel = paired["diff_se"], paired["rel_pct"]
    if (se is not None and abs(paired["diff_mean"]) <= se) or (rel is not None and abs(rel) <= tie_pct):
        return "comparable"
    return "better" if paired["diff_mean"] < 0 else "worse"


# ------------------------------------------------------- stage A table


def gp_uncertainty(result: SchemeResult, data: TaskData) -> dict | None:
    """GP out-of-fold predictive SD (units of y; ratio: sigma_y ~ y_hat * sigma_t) and the share
    of |t - t_hat| <= 1.96 sigma_t."""
    if result.t_std is None:
        return None
    t_true = to_target(data.y, data.base, result.mode)
    sd_y = result.t_std if result.mode in ("direct", "delta") else result.oof * result.t_std
    return {
        "std_median": float(np.median(sd_y)),
        "coverage95": float(np.mean(np.abs(t_true[None, :] - result.t_oof) <= 1.96 * result.t_std)),
    }


def stage_a_table(results: Mapping[str, SchemeResult], selection: Mapping, data: TaskData) -> pd.DataFrame:
    """Every evaluated candidate (stage A and the stage B tuned LightGBM), ranked by CV MAE."""
    floor = results[selection["floor_id"]]
    tie_ids = set(selection["rule"].get("tie_ids", []))
    rows = []
    for rank, res in enumerate(sorted(results.values(), key=lambda r: (r.mae, r.key)), 1):
        m = res.metrics
        train = [fi["train_mae"] for fi in res.fold_info if fi.get("train_mae") is not None]
        gp = gp_uncertainty(res, data)
        rows.append({
            "scheme_id": res.scheme_id, "model": res.label, "estimator": res.scheme["model"], "mode": res.mode,
            "feature_version": res.version, "stage": res.stage, "source": res.source,
            "tuned": res.label in NESTED_LABELS, "is_control": res.is_control, "n_folds": m["n_folds"],
            "cv_mae_mean": m["mae_mean"], "cv_mae_std": m["mae_std"], "cv_rmse_mean": m["rmse_mean"],
            "cv_rmse_std": m["rmse_std"], "cv_r2_mean": m["r2_mean"], "cv_r2_std": m["r2_std"],
            "n_r2_undefined": m["n_r2_undefined"], "oof_r2": m["oof_r2"], "rep_std": m["rep_std"],
            "improvement_vs_floor_pct": improvement_pct(floor.mae, res.mae), "rank": rank,
            "within_tie": res.scheme_id in tie_ids, "is_floor": res.scheme_id == selection["floor_id"],
            "is_locked": res.scheme_id == selection["locked_id"],
            "train_mae_mean": float(np.mean(train)) if train else None,
            "n_convergence_warnings": int(sum(fi["n_warnings"] for fi in res.fold_info)),
            "gp_std_median": None if gp is None else gp["std_median"],
            "gp_coverage95": None if gp is None else gp["coverage95"],
            "seconds": res.seconds,
        })
    return _frame(rows, STAGE_A_COLUMNS)


# ---------------------------------------------------- stability


def participants(results: Mapping[str, SchemeResult], locked_id: str) -> list[str]:
    """The best mode x version of every model label, plus the locked scheme if it is not one of them."""
    ids = [best_result(results, label).scheme_id for label in LABELS if any(r.label == label for r in results.values())]
    if locked_id not in ids:
        ids.append(locked_id)
    return sorted(ids, key=lambda i: results[i].key)


def fold_composition(data: TaskData) -> pd.DataFrame:
    """One row per (rep, fold) of the selection folds, independent of the scheme."""
    dev = data.dev
    rows = []
    for rep, folds in enumerate(data.folds):
        for k, (train, val) in enumerate(folds):
            y = data.y[val]
            rows.append({
                "rep": rep, "fold": k, "n_val_records": int(len(val)),
                "n_val_groups": int(len(np.unique(data.groups[val]))),
                "n_val_dois": int(dev["doi"].iloc[val].nunique()),
                "n_val_systems": int(dev["system_key"].iloc[val].nunique()),
                "val_group_ids": _join(sorted(np.unique(data.groups[val]).tolist())),
                "y_val_std": sample_sd(y), "y_val_range": float(y.max() - y.min()),
                "n_train_records": int(len(train)), "n_train_groups": int(len(np.unique(data.groups[train]))),
            })
    return _frame(rows, FOLD_COMPOSITION_COLUMNS)


def fold_records(results: Mapping[str, SchemeResult], floor_id: str, members: Sequence[str],
                 locked_id: str) -> pd.DataFrame:
    """One row per scheme x rep x fold with the floor MAE of the same fold."""
    floor = results[floor_id]
    rows = []
    for res in results.values():
        for rep, k in res.fold_ids():
            mae, floor_mae = float(res.fold_mae[rep, k]), float(floor.fold_mae[rep, k])
            rows.append({
                "scheme_id": res.scheme_id, "model": res.label, "mode": res.mode, "feature_version": res.version,
                "rep": rep, "fold": k, "n_val_records": int(res.fold_n[rep, k]), "mae": mae,
                "rmse": float(res.fold_rmse[rep, k]), "r2": _none(float(res.fold_r2[rep, k])),
                "floor_mae_fold": floor_mae, "fold_impr_vs_floor_pct": improvement_pct(floor_mae, mae),
                "participates": res.scheme_id in members, "is_locked": res.scheme_id == locked_id,
            })
    return _frame(rows, FOLD_RECORD_COLUMNS)


def _stability_row(res: SchemeResult, part: pd.DataFrame) -> dict:
    part = part.sort_values(["rep", "fold"], kind="mergesort")
    mae, rmse = part["mae"].to_numpy(float), part["rmse"].to_numpy(float)
    r2 = part["r2"].to_numpy(dtype=float, na_value=np.nan)
    r2_ok = r2[~np.isnan(r2)]
    impr = part["fold_impr_vs_floor_pct"].to_numpy(dtype=float, na_value=np.nan)
    impr_ok = impr[~np.isnan(impr)]
    worst = int(np.argmax(mae))                      # first maximum = smallest (rep, fold)
    mae_mean, mae_sd = res.metrics["mae_mean"], res.metrics["mae_std"]
    rmse_mean, rmse_sd = float(rmse.mean()), sample_sd(rmse)
    return {
        "scheme_id": res.scheme_id, "model": res.label, "mode": res.mode, "feature_version": res.version,
        "is_control": res.is_control,
        "mae_mean": mae_mean, "mae_sd": mae_sd,
        "mae_cv_pct": None if mae_mean == 0 or mae_sd is None else 100.0 * mae_sd / mae_mean,
        "mae_max": float(mae.max()), "worst_fold": f"{int(part['rep'].iloc[worst])}-{int(part['fold'].iloc[worst])}",
        "rmse_mean": rmse_mean, "rmse_sd": rmse_sd,
        "rmse_cv_pct": None if rmse_mean == 0 or rmse_sd is None else 100.0 * rmse_sd / rmse_mean,
        "rmse_max": float(rmse.max()),
        "r2_mean": float(r2_ok.mean()) if r2_ok.size else None, "r2_sd": sample_sd(r2_ok),
        "r2_min": float(r2_ok.min()) if r2_ok.size else None, "r2_max": float(r2_ok.max()) if r2_ok.size else None,
        "n_r2_undefined": int(np.isnan(r2).sum()),
        "beat_floor_rate": float((impr_ok > 0).mean()) if impr_ok.size else None,
        "fold_impr_median": float(np.median(impr_ok)) if impr_ok.size else None,
        "fold_impr_min": float(impr_ok.min()) if impr_ok.size else None,
        "rep_std": res.metrics["rep_std"],
    }


def _min_rank(keys: Sequence[tuple]) -> list[int]:
    """Competition ranks (1 = best = smallest key; ties share the smaller rank)."""
    return [1 + sum(other < key for other in keys) for key in keys]


def _assessment(stability: pd.DataFrame, results: Mapping[str, SchemeResult], locked_id: str,
                cfg: Mapping) -> tuple[pd.DataFrame, dict]:
    """assessment_table: ranks for non-control schemes; controls are reference rows."""
    weights = cfg["modeling"]["assessment_weights"]
    rows = {r["scheme_id"]: {
        "scheme_id": r["scheme_id"], "model": r["model"], "mode": r["mode"], "feature_version": r["feature_version"],
        "is_locked": r["scheme_id"] == locked_id, "is_control": r["is_control"],
        "cv_mae_mean": r["mae_mean"], "beat_floor_rate": r["beat_floor_rate"], "fold_impr_min": r["fold_impr_min"],
        "mae_sd": r["mae_sd"], "mae_max": r["mae_max"], "rank_accuracy": None, "rank_floor_gain": None,
        "rank_stability": None, "composite_rank": None, "composite_score": None, "stability_grade": None,
        "is_top": False,
    } for r in stability.to_dict("records")}
    ranked = [i for i, r in rows.items() if not r["is_control"]]
    n = len(ranked)
    inf = float("inf")
    if n:
        acc = _min_rank([(rows[i]["cv_mae_mean"],) for i in ranked])
        gain = _min_rank([(-(rows[i]["beat_floor_rate"] if rows[i]["beat_floor_rate"] is not None else -inf),
                           -(rows[i]["fold_impr_min"] if rows[i]["fold_impr_min"] is not None else -inf)) for i in ranked])
        r_sd = _min_rank([(rows[i]["mae_sd"] if rows[i]["mae_sd"] is not None else inf,) for i in ranked])
        r_max = _min_rank([(rows[i]["mae_max"],) for i in ranked])
        stab = _min_rank([((a + b) / 2,) for a, b in zip(r_sd, r_max, strict=True)])
        total = weights["accuracy"] + weights["floor_gain"] + weights["stability"]
        for j, i in enumerate(ranked):
            composite = (weights["accuracy"] * acc[j] + weights["floor_gain"] * gain[j] + weights["stability"] * stab[j]) / total
            rows[i].update(rank_accuracy=acc[j], rank_floor_gain=gain[j], rank_stability=stab[j],
                           composite_rank=float(composite),
                           composite_score=None if n < 2 else float(100.0 * (n - composite) / (n - 1)))
        order = sorted(ranked, key=lambda i: (rows[i]["composite_rank"], results[i].key))
        rows[order[0]]["is_top"] = True
        if n >= 3:
            by_stability = sorted(ranked, key=lambda i: (rows[i]["rank_stability"], results[i].key))
            for grade, chunk in zip(STABILITY_GRADES, np.array_split(np.array(by_stability, dtype=object), 3), strict=True):
                for i in chunk.tolist():
                    rows[i]["stability_grade"] = grade
        top = order[0]
    else:
        top = None
    table = _frame(list(rows.values()), ASSESSMENT_COLUMNS)
    locked = rows[locked_id]
    summary = {
        "composite_rank": None if locked["is_control"] else locked["composite_rank"],
        "composite_score": None if locked["is_control"] else locked["composite_score"],
        "stability_grade": None if locked["is_control"] else locked["stability_grade"],
        "top_scheme": top,
        "differs_from_lock": top is not None and top != locked_id,
    }
    return table, summary


def stability_tables(data: TaskData, results: Mapping[str, SchemeResult], selection: Mapping, cfg: Mapping) -> dict:
    """fold_composition, fold_records, overall_table, stability_table, assessment_table.

    Computed from the existing outer-fold predictions only (no extra fits), after selection.
    """
    locked_id, floor_id = selection["locked_id"], selection["floor_id"]
    members = participants(results, locked_id)
    composition = fold_composition(data)
    records = fold_records(results, floor_id, members, locked_id)
    floor = results[floor_id]
    overall = _frame([{
        "scheme_id": i, "model": results[i].label, "mode": results[i].mode, "feature_version": results[i].version,
        "is_locked": i == locked_id, "n_folds": results[i].metrics["n_folds"],
        **{f"cv_{name}": results[i].metrics[name] for name in
           ("mae_mean", "mae_std", "rmse_mean", "rmse_std", "r2_mean", "r2_std")},
        "n_r2_undefined": results[i].metrics["n_r2_undefined"], "oof_r2": results[i].metrics["oof_r2"],
        "rep_std": results[i].metrics["rep_std"], "floor_control": selection["floor_control"], "floor_mae": floor.mae,
        "improvement_vs_floor_pct": improvement_pct(floor.mae, results[i].mae),
    } for i in members], OVERALL_COLUMNS)
    rows = [_stability_row(results[i], records.loc[records["scheme_id"].eq(i)]) for i in members]
    for row in rows:
        row["is_locked"] = row["scheme_id"] == locked_id
        row["worst_fold_shared"] = sum(other["worst_fold"] == row["worst_fold"] for other in rows)
    stability = _frame(rows, STABILITY_COLUMNS)
    assessment, summary = _assessment(stability, results, locked_id, cfg)
    locked_row = next(r for r in rows if r["scheme_id"] == locked_id)
    rep, fold = (int(v) for v in locked_row["worst_fold"].split("-"))
    worst = composition.loc[composition["rep"].eq(rep) & composition["fold"].eq(fold)].iloc[0]
    cv_stability = {
        **{k: locked_row[k] for k in STABILITY_COLUMNS},
        "worst_fold_detail": {
            "rep": rep, "fold": fold, "n_val_records": int(worst["n_val_records"]),
            "n_val_groups": int(worst["n_val_groups"]),
            "val_group_ids": [int(g) for g in str(worst["val_group_ids"]).split(";")],
        },
    }
    return {
        "participants": members, "fold_composition": composition, "fold_records": records,
        "overall_table": overall, "stability_table": stability, "assessment_table": assessment,
        "cv_stability": cv_stability, "assessment": summary,
    }


# ------------------------------------------------------ comparisons


def tree_comparison(results: Mapping[str, SchemeResult], cfg: Mapping) -> pd.DataFrame:
    """RF, ExtraTrees, LightGBM (untuned, tuned): each best mode x version against RF, fold by fold.
    Folds share training data, so the SE is optimistic; descriptive only, no significance test."""
    tie = cfg["modeling"]["simple_tie_pct"]
    rf = best_result(results, "RF")
    rows = []
    for label in ("RF", "ExtraTrees", "LightGBM", TUNED_LABEL):
        if not any(r.label == label for r in results.values()):
            continue
        res = best_result(results, label)
        paired = _paired(res, rf)
        train = [fi["train_mae"] for fi in res.fold_info if fi.get("train_mae") is not None]
        used = [len(fi["used_columns"]) for fi in res.fold_info if fi.get("used_columns") is not None]
        rows.append({
            "model": label, "scheme_id": res.scheme_id, "mode": res.mode, "feature_version": res.version,
            "cv_mae_mean": res.mae, "diff_mean_vs_rf": paired["diff_mean"], "diff_se_vs_rf": paired["diff_se"],
            "rel_diff_pct_vs_rf": paired["rel_pct"], "n_folds_better_than_rf": paired["n_better"],
            "n_folds": paired["n"], "verdict": "reference" if label == "RF" else _verdict(paired, tie),
            "train_mae_mean": float(np.mean(train)) if train else None, "n_input_columns": len(res.scheme["columns"]),
            "used_columns_mean": float(np.mean(used)) if used else None,
            "used_columns_min": int(min(used)) if used else None, "used_columns_max": int(max(used)) if used else None,
        })
    return _frame(rows, TREE_COLUMNS)


def tuning_effect(results: Mapping[str, SchemeResult], final_tuned: FinalScheme | None, cfg: Mapping) -> tuple[pd.DataFrame, dict]:
    """Untuned vs nested-tuned LightGBM CV MAE, the gain and the 1-SE cost."""
    tie = cfg["modeling"]["simple_tie_pct"]
    tuned = next(r for r in results.values() if r.label == TUNED_LABEL)
    untuned = results[scheme_id("LightGBM", tuned.mode, tuned.version)]
    costs = [rec["one_se_cost"] for rec in tuned.nested if rec["one_se_cost"] is not None]
    gain = improvement_pct(untuned.mae, tuned.mae)
    row = {
        "mode": tuned.mode, "feature_version": tuned.version, "untuned_scheme_id": untuned.scheme_id,
        "tuned_scheme_id": tuned.scheme_id, "untuned_cv_mae": untuned.mae, "tuned_cv_mae": tuned.mae,
        "improvement_pct": gain, "beyond_tie": gain is not None and gain > tie,
        "one_se_cost_mean_outer": float(np.mean(costs)) if costs else None,
        "n_outer_folds": len(tuned.nested), "n_outer_untuned": sum(not rec["tuned"] for rec in tuned.nested),
        "final_one_se_cost": None if final_tuned is None or final_tuned.tuning is None else final_tuned.tuning["one_se_cost"],
        "final_params": None if final_tuned is None or final_tuned.tuning is None else dict(final_tuned.tuning["params"]),
    }
    return _frame([row], TUNING_COLUMNS), row


def selection_stability(results: Mapping[str, SchemeResult], selection: Mapping, n_reps: int, top: int = 5) -> pd.DataFrame:
    """Per partition: the top schemes by that partition's mean fold MAE, plus the floor, that
    partition's own choice and the locked scheme."""
    rows = []
    for rep in range(n_reps):
        ranked = sorted(results.values(), key=lambda r: (float(r.fold_mae[rep].mean()), r.key))
        keep = {r.scheme_id for r in ranked[:top]} | {selection["floor_id"], selection["rep_choices"][rep], selection["locked_id"]}
        for rank, res in enumerate(ranked, 1):
            if res.scheme_id not in keep:
                continue
            rows.append({
                "rep": rep, "rank": rank, "scheme_id": res.scheme_id, "model": res.label, "mode": res.mode,
                "feature_version": res.version, "rep_mae_mean": float(res.fold_mae[rep].mean()),
                "rep_mae_sd": sample_sd(res.fold_mae[rep]), "is_floor": res.scheme_id == selection["floor_id"],
                "is_rep_choice": res.scheme_id == selection["rep_choices"][rep],
                "is_locked": res.scheme_id == selection["locked_id"],
            })
    return _frame(rows, SELECTION_STABILITY_COLUMNS)


def feature_version_comparison(results: Mapping[str, SchemeResult], cfg: Mapping) -> pd.DataFrame:
    """Each participating version against `original` for the same model x mode, fold by fold."""
    tie = cfg["modeling"]["simple_tie_pct"]
    hypothesis = cfg["modeling"]["feature_hypothesis"]
    rows = []
    for res in sorted(results.values(), key=lambda r: r.key):
        if res.is_control or res.version == "original":
            continue
        original = results.get(scheme_id(res.label, res.mode, "original"))
        if original is None:
            continue
        paired = _paired(res, original)
        rows.append({
            "model": res.label, "mode": res.mode, "feature_version": res.version, "scheme_id": res.scheme_id,
            "original_scheme_id": original.scheme_id, "cv_mae": res.mae, "cv_mae_original": original.mae,
            "diff_mean": paired["diff_mean"], "diff_se": paired["diff_se"], "rel_diff_pct": paired["rel_pct"],
            "n_folds_better": paired["n_better"], "n_folds": paired["n"], "verdict": _verdict(paired, tie),
            "hypothesis": (hypothesis.get(res.version) or "").strip() or None,
        })
    return _frame(rows, VERSION_COLUMNS)


def physics_base_comparison(results: Mapping[str, SchemeResult], data: TaskData) -> pd.DataFrame:
    """Tasks with a base value: Base control, best direct, best delta and best ratio."""
    if not data.has_base:
        return _frame([], PHYSICS_COLUMNS)
    base = results[scheme_id("Base", "none", "none")]
    rows = [("base_control", base)]
    for mode in ("direct", "delta", "ratio"):
        pool = [r for r in results.values() if not r.is_control and r.mode == mode]
        if pool:
            rows.append((f"best_{mode}", min(pool, key=lambda r: (r.mae, r.key))))
    return _frame([{
        "role": role, "scheme_id": res.scheme_id, "model": res.label, "mode": res.mode, "feature_version": res.version,
        "cv_mae_mean": res.mae, "cv_mae_std": res.metrics["mae_std"],
        "improvement_vs_base_pct": improvement_pct(base.mae, res.mae),
    } for role, res in rows], PHYSICS_COLUMNS)


# ----------------------------------------------------- split sensitivity


def split_sensitivity(data: TaskData, final: FinalScheme, main_run: Mapping, cfg: Mapping,
                      progress=None) -> tuple[pd.DataFrame, dict | None]:
    """K-fold CV MAE of one fixed scheme (final parameters, not re-tuned) under four splits.

    random: KFold(shuffle=True, random_state) on records -- an explicit counterexample that
    ignores the composition groups; comp_key: the main folds; doi: groups of one reference;
    comp_key+doi: connected components of both (only with at least K groups). Group splits use
    the same balancing with seed random_state. Rare columns are always counted by the training
    records' group_id. Descriptive only; never used for selection.
    """
    if not cfg["modeling"]["split_sensitivity"]:
        return _frame([], SPLIT_COLUMNS), None
    k, seed, n = data.n_folds, data.random_state, data.n
    comp_mae = float(np.mean(main_run["fold_mae"]))
    plans: list[tuple[str, list | None, int | None, float | None, str | None]] = []
    random_folds = list(KFold(n_splits=k, shuffle=True, random_state=seed).split(np.arange(n)))
    plans.append(("random", random_folds, None, None, RANDOM_KFOLD_NOTE))
    plans.append(("comp_key", None, int(len(np.unique(data.groups))),
                  float(pd.Series(data.groups).value_counts().max() / n), "main folds (rep 0)"))
    for method, keys in (("doi", ["doi"]), ("comp_key+doi", ["comp_key", "doi"])):
        groups = make_groups(data.dev, keys).to_numpy()
        n_groups = int(len(np.unique(groups)))
        share = float(np.bincount(groups).max() / n)
        if n_groups < k:
            plans.append((method, None, n_groups, share, f"skipped: {n_groups} groups < K = {k}"))
            continue
        assignment = balanced_group_folds(groups, k, seed)
        folds = [(np.flatnonzero(assignment != f), np.flatnonzero(assignment == f)) for f in range(k)]
        plans.append((method, folds, n_groups, share, None))
    rows, methods = [], {}
    for method, folds, n_groups, share, note in plans:
        status, mae = "done", None
        if method == "comp_key":
            mae = comp_mae
        elif folds is None:
            status = "skipped"
        else:
            run = oof_predict(final.scheme, data.X, data.y, data.base, data.groups, folds)
            if progress is not None:
                progress.add(k)
            mae = float(np.mean(run["fold_mae"]))
        ratio = None if mae is None or comp_mae == 0 else mae / comp_mae
        entry = {
            "method": method, "is_counterexample": method == "random", "status": status, "scheme_id": final.scheme_id,
            "n_folds": k, "n_groups": n_groups, "largest_group_share": share, "mae": mae,
            "ratio_to_comp_key": ratio, "note": note,
        }
        rows.append(entry)
        methods[method] = {key: entry[key] for key in ("status", "is_counterexample", "n_folds", "n_groups",
                                                        "largest_group_share", "mae", "ratio_to_comp_key")}
    summary = {"scheme_id": final.scheme_id, "note": RANDOM_KFOLD_NOTE, "methods": methods,
               "approximate": "final parameters are fixed and not re-tuned for each split"}
    return _frame(rows, SPLIT_COLUMNS), summary


# --------------------------------------------------------- learning curve


def learning_curve(data: TaskData, final: FinalScheme, floor: SchemeResult, cfg: Mapping, note: str | None = None,
                   progress=None) -> tuple[pd.DataFrame, dict]:
    """MAE on each main validation fold when training on g randomly chosen training groups
    (g from 2 to all, at most 6 values, `learning_curve.repeats` draws each; one draw for all).

    still_decreasing if, averaged over folds, the mean MAE at the last g is more than
    simple_tie_pct % below the one at the second-to-last g; otherwise flat.
    """
    lc = cfg["modeling"]["learning_curve"]
    tie = cfg["modeling"]["simple_tie_pct"]
    floor_mae = float(floor.fold_mae[0].mean())
    if not lc["enabled"]:
        return _frame([], CURVE_COLUMNS), {"status": "disabled", "scheme_id": final.scheme_id, "floor_mae": floor_mae,
                                           "mean_last_decrease_pct": None, "note": note}
    rows = []
    for k, (train, val) in enumerate(data.folds[0]):
        train_groups = np.unique(data.groups[train])
        n_groups = len(train_groups)
        sizes = np.unique(np.round(np.linspace(2, n_groups, num=min(6, n_groups - 1))).astype(int)) if n_groups >= 2 else []
        rng = np.random.default_rng([data.random_state, k])
        for g in sizes:
            for draw in range(1 if g == n_groups else lc["repeats"]):
                chosen = train_groups if g == n_groups else rng.choice(train_groups, size=int(g), replace=False)
                sub = train[np.isin(data.groups[train], chosen)]
                res = fit_predict(final.scheme, data.X.iloc[sub], data.y[sub], None if data.base is None else data.base[sub],
                                  data.groups[sub], data.X.iloc[val], None if data.base is None else data.base[val])
                if progress is not None:
                    progress.add(1)
                rows.append({
                    "scheme_id": final.scheme_id, "fold": k, "g": int(g), "draw": draw, "n_train_groups": n_groups,
                    "n_train_records": int(len(sub)), "mae": float(np.mean(np.abs(data.y[val] - res["pred"]))),
                })
    table = pd.DataFrame(rows, columns=["scheme_id", "fold", "g", "draw", "n_train_groups", "n_train_records", "mae"])
    decreases = []
    for _, part in table.groupby("fold"):
        means = part.groupby("g")["mae"].mean().sort_index()
        if len(means) >= 2 and means.iloc[-2] > 0:
            decreases.append(100.0 * (means.iloc[-2] - means.iloc[-1]) / means.iloc[-2])
    mean_decrease = float(np.mean(decreases)) if decreases else None
    if mean_decrease is None:
        status = "not_available"
    else:
        status = "still_decreasing" if mean_decrease > tie else "flat"
    table = table.assign(floor_mae=floor_mae, status=status, note=note)
    return _frame(table.to_dict("records"), CURVE_COLUMNS), {
        "status": status, "scheme_id": final.scheme_id, "floor_mae": floor_mae,
        "mean_last_decrease_pct": mean_decrease, "n_folds_compared": len(decreases), "note": note,
    }


# ------------------------------------------------------- parameter range


def param_stability(results: Mapping[str, SchemeResult], cfg: Mapping) -> pd.DataFrame:
    """Chosen Ridge / LightGBM parameters of every outer fold as positions in that fold's search
    range (0 = low end, 1 = high end; log10 for log scales), with spread, stability and end marks.
    The number of inner folds per outer fold is listed too."""
    modeling = cfg["modeling"]
    tol, limit = modeling["bound_tol"], modeling["param_stable_spread"]
    rows = []
    for res in sorted(results.values(), key=lambda r: r.key):
        if res.source != "nested":
            continue
        for rec in res.nested:
            space = rec["space"]
            for param, value in rec["params"].items():
                spec = None if space is None else space[param]
                position = None if spec is None else relative_position(value, spec)
                rows.append({
                    "scheme_id": res.scheme_id, "model": res.label, "param": param, "rep": rec["rep"], "fold": rec["fold"],
                    "tuned": rec["tuned"], "n_inner_folds": rec["n_inner_folds"], "value": value,
                    "low": None if spec is None else spec["low"], "high": None if spec is None else spec["high"],
                    "log": None if spec is None else spec["log"], "position": position,
                    "mark": bound_mark(param, position, tol),
                })
    table = pd.DataFrame(rows, columns=list(PARAM_COLUMNS[:13]))
    summary = []
    for (sid, param), part in table.groupby(["scheme_id", "param"], sort=False):
        positions = part["position"].dropna().astype(float)
        spread = float(positions.max() - positions.min()) if len(positions) else None
        summary.append({
            "scheme_id": sid, "param": param, "spread": spread, "stable": None if spread is None else spread <= limit,
            "n_at_strong": int(part["mark"].str.startswith("@strong").sum()),
            "n_at_weak": int(part["mark"].str.startswith("@weak").sum()),
        })
    if summary:
        table = table.merge(pd.DataFrame(summary), on=["scheme_id", "param"], how="left")
    return _frame(table.to_dict("records"), PARAM_COLUMNS)


# ------------------------------------------------------------- monotone


def monotone_check(pipeline, scheme: Mapping, X: pd.DataFrame, constraints: Mapping[str, int],
                   n_grid: int = 21) -> list[dict]:
    """Scan each constrained column over its development range with the other inputs of every
    record fixed, and confirm that the model output t moves only in the constrained direction."""
    frame = X[list(scheme["columns"])].reset_index(drop=True)
    n = len(frame)
    rows = []
    for column, sign in constraints.items():
        values = frame[column].to_numpy(dtype=float)
        low, high = float(np.nanmin(values)), float(np.nanmax(values))
        grid = np.linspace(low, high, n_grid)
        scan = frame.loc[frame.index.repeat(n_grid)].reset_index(drop=True)
        scan[column] = np.tile(grid, n)
        t = np.asarray(pipeline.predict(scan), dtype=float).reshape(n, n_grid)
        steps = sign * np.diff(t, axis=1)
        worst = float(steps.min()) if steps.size else 0.0
        tolerance = 1e-9 * max(1.0, float(np.abs(t).max()))
        rows.append({"column": column, "sign": int(sign), "n_rows": n, "n_grid": n_grid, "low": low, "high": high,
                     "max_violation": max(0.0, -worst), "passed": worst >= -tolerance})
    return rows


def monotone_comparison(data: TaskData, results: Mapping[str, SchemeResult], cfg: Mapping,
                        progress=None) -> tuple[pd.DataFrame, dict]:
    """Constrained vs unconstrained LightGBM (untuned) for its best mode x version,
    on the same partitions, plus the monotone check of a constrained fit on all records."""
    modeling = cfg["modeling"]
    tie = modeling["simple_tie_pct"]
    best = best_result(results, "LightGBM")
    confirmed = bool(modeling["monotone_confirmed"].get(data.task_id, False))
    mapping, skipped = monotone_mapping(data.task_id, best.scheme["columns"], best.mode, modeling)
    if not mapping:
        return _frame([], MONOTONE_COLUMNS), {
            "status": "not_applicable", "scheme_id": best.scheme_id, "confirmed": confirmed, "skipped": skipped,
            "note": "no monotone rule maps to an input column of the best LightGBM scheme",
        }
    constrained = {**copy.deepcopy(best.scheme), "monotone": mapping}
    unconstrained = {**copy.deepcopy(best.scheme), "monotone": {}}
    other = evaluate_scheme(data, "LightGBM", unconstrained if confirmed else constrained, cfg, progress=progress)
    with_c, without = (best, other) if confirmed else (other, best)
    fit = fit_predict(constrained, data.X, data.y, data.base, data.groups, data.X, data.base, keep_pipeline=True)
    if progress is not None:
        progress.add(1)
    checks = monotone_check(fit["pipeline"], constrained, data.X, fit["monotone_active"])
    failed = [c for c in checks if not c["passed"]]
    if failed:
        raise MonotoneCheckError(f"{data.task_id}: constrained LightGBM is not monotone along {failed}; "
                                 "the constraint mapping is wrong")
    rel = None if without.mae == 0 else 100.0 * (with_c.mae - without.mae) / without.mae

    def by_fold(res: SchemeResult, key: str) -> str | None:
        parts = [f"{fi['rep']}-{fi['fold']}:{','.join(fi[key]) if fi[key] else '-'}" for fi in res.fold_info]
        return " ".join(parts) if parts else None

    rows = []
    for variant, res, constraints in (("unconstrained", without, {}), ("constrained", with_c, mapping)):
        rows.append({
            "variant": variant, "scheme_id": res.scheme_id, "constraints": dict(constraints) if constraints else None,
            "cv_mae_mean": res.mae, "cv_mae_std": res.metrics["mae_std"],
            "rel_diff_pct_vs_unconstrained": 0.0 if variant == "unconstrained" else rel, "n_folds": res.metrics["n_folds"],
            "within_tie": None if variant == "unconstrained" else (rel is not None and rel <= tie),
            "active_by_fold": None if variant == "unconstrained" else by_fold(res, "monotone_active"),
            "inactive_by_fold": None if variant == "unconstrained" else by_fold(res, "monotone_inactive"),
            "skipped": list(skipped) if skipped else None,
            "check_passed": None if variant == "unconstrained" else all(c["passed"] for c in checks),
        })
    summary = {"status": "done", "scheme_id": best.scheme_id, "confirmed": confirmed, "constraints": mapping,
               "skipped": skipped, "rel_diff_pct": rel, "within_tie": rel is not None and rel <= tie, "checks": checks}
    return _frame(rows, MONOTONE_COLUMNS), summary


# ------------------------------------------------------ per-record views


def top_group_error_share(result: SchemeResult, data: TaskData) -> dict:
    """Share of the total absolute out-of-fold error (all partitions) from the worst group."""
    per_record = np.abs(data.y[None, :] - result.oof).sum(axis=0)
    by_group = pd.Series(per_record).groupby(data.groups).sum()
    total = float(by_group.sum())
    if total <= 0:
        return {"share": None, "group_id": None, "comp_key": None}
    group = int(by_group.idxmax())
    return {"share": float(by_group.max() / total), "group_id": group,
            "comp_key": str(data.dev.loc[data.groups == group, "comp_key"].iloc[0])}


def within_key_reference(data: TaskData, cv_mae: float) -> dict:
    """Median spread of y among development records with the same task input key,
    next to the locked CV MAE: a rough floor for the error, not a target."""
    task = data.info["config"]["tasks"][data.task_id]
    rows = data.dev.loc[data.dev["ref_within_key_sd"].notna()]
    per_key = rows.groupby(task_input_key(task), sort=False, dropna=False)["ref_within_key_sd"].first()
    median = float(per_key.median()) if len(per_key) else None
    return {"median_sd": median, "n_keys": int(len(per_key)), "n_records": int(len(rows)), "cv_mae_mean": cv_mae,
            "mae_to_sd_ratio": None if not median else cv_mae / median}


def final_oof_table(data: TaskData, final: FinalScheme, run: Mapping) -> pd.DataFrame:
    """final_oof: main-fold out-of-fold predictions of the locked scheme with final parameters."""
    pred = np.asarray(run["oof"], dtype=float)
    std = None
    if run.get("t_std_oof") is not None:
        std = run["t_std_oof"] if final.scheme["mode"] in ("direct", "delta") else pred * run["t_std_oof"]
    return _frame([{
        "record_id": rid, "comp_key": ck, "group_id": int(g), "cv_fold": int(k), "y": float(y),
        "base_y": None if data.base is None else float(data.base[i]), "pred": float(pred[i]),
        "pred_std": None if std is None else float(std[i]), "residual": float(y - pred[i]),
        "abs_error": float(abs(y - pred[i])), "scheme_id": final.scheme_id,
    } for i, (rid, ck, g, k, y) in enumerate(zip(data.dev["record_id"], data.dev["comp_key"], data.groups,
                                                 data.dev["cv_fold"], data.y, strict=True))], FINAL_OOF_COLUMNS)


def group_mae(data: TaskData, run: Mapping, floor: SchemeResult) -> pd.DataFrame:
    """Per development group: final_oof MAE against the floor control on the main folds."""
    frame = pd.DataFrame({
        "group_id": data.groups, "comp_key": data.dev["comp_key"].to_numpy(), "cv_fold": data.dev["cv_fold"].to_numpy(),
        "model_err": np.abs(data.y - np.asarray(run["oof"], dtype=float)), "floor_err": np.abs(data.y - floor.oof[0]),
    })
    out = frame.groupby("group_id", sort=True).agg(
        comp_key=("comp_key", "first"), cv_fold=("cv_fold", "first"), n_records=("model_err", "size"),
        model_mae=("model_err", "mean"), floor_mae=("floor_err", "mean"),
    ).reset_index()
    out["improvement_pct"] = [improvement_pct(f, m) for f, m in zip(out["floor_mae"], out["model_mae"], strict=True)]
    return _frame(out.to_dict("records"), GROUP_MAE_COLUMNS)
