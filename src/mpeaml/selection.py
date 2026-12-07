"""Candidate comparison and the model selection rules (stages A-E).

Every candidate is evaluated on the same n_reps saved partitions: controls and fixed-setting
models directly, Ridge and tuned LightGBM by nested CV. Only development records are accepted;
any other record stops the run.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .features import FEATURE_VERSIONS
from .models import (
    CONTROL_MODELS,
    MODES,
    NO_MODE,
    fit_predict,
    full_params,
    make_scheme,
    monotone_mapping,
    oof_predict,
    regression_metrics,
    with_params,
)
from .splits import fold_indices
from .tuning import nested_cv, tune

log = logging.getLogger("mpeaml.selection")

# Candidate labels in order of complexity (Base comes before Mean when they tie).
LABELS = ("Base", "Mean", "LinearRegression", "Ridge", "GP", "RF", "ExtraTrees", "LightGBM", "LightGBM_tuned")
TUNED_LABEL = "LightGBM_tuned"
STAGE_A_MODELS = ("LinearRegression", "Ridge", "GP", "RF", "ExtraTrees", "LightGBM")
NESTED_LABELS = ("Ridge", TUNED_LABEL)                 # scored by nested CV, final parameters tuned
COMPARISON_LABELS = ("RF", "ExtraTrees", TUNED_LABEL)  # fold models kept for the SHAP comparison
COMPARISON_NAMES = {"RF": "RF", "ExtraTrees": "ExtraTrees", TUNED_LABEL: "LightGBM"}
STATUS_SELECTED = "model_selected"
STATUS_FLOOR = "model_not_better_than_floor"           # a valid conclusion, not a failure
STATUS_CONTROL = "control_selected"                    # a control within the tie range of the best


class HoldoutRecordError(RuntimeError):
    """A record that is not a development record reached train."""


def require_dev_only(frame: pd.DataFrame) -> None:
    """Stop unless every row is a development record (role == 'dev' with a cv_fold)."""
    if "role" not in frame.columns or "cv_fold" not in frame.columns:
        raise HoldoutRecordError("train needs the role and cv_fold columns to confirm development records")
    bad = ~frame["role"].eq("dev") | frame["cv_fold"].isna()
    if bad.any():
        shown = frame.loc[bad, "record_id"].astype(str).tolist()[:5] if "record_id" in frame.columns else []
        raise HoldoutRecordError(
            f"{int(bad.sum())} record(s) passed to train are not development records "
            f"(role != 'dev' or no cv_fold), e.g. {shown}; test records must never reach train"
        )


# --------------------------------------------------------------- task data


@dataclass
class TaskData:
    """Development records of one task, ready for modeling (positions index every array)."""

    task_id: str
    info: dict
    dev: pd.DataFrame
    X: pd.DataFrame
    y: np.ndarray
    base: np.ndarray | None
    groups: np.ndarray
    folds: list[list[tuple[np.ndarray, np.ndarray]]]   # [rep][fold] -> (train, validation)
    n_reps: int
    n_folds: int
    versions: dict[str, list[str]]                     # feature versions taking part
    modes: list[str]
    unavailable_modes: dict[str, str]
    categorical: list[str]
    min_element_groups: int
    random_state: int

    @property
    def has_base(self) -> bool:
        return self.base is not None

    @property
    def floor(self) -> str:
        return "Base" if self.has_base else "Mean"

    @property
    def n(self) -> int:
        return len(self.y)


def make_task_data(info: Mapping, dev: pd.DataFrame, folds: pd.DataFrame, cfg: Mapping) -> TaskData:
    """TaskData from task.json, the development rows of dataset.csv and folds.csv.

    Raises HoldoutRecordError if any row is not a development record.
    """
    require_dev_only(dev)
    dev = dev.reset_index(drop=True)
    modeling = cfg["modeling"]
    groups_by_version = info["feature_groups"]
    if "original" not in groups_by_version:
        raise ValueError(f"{info['task_id']}: task.json has no 'original' feature version")
    columns = list(dict.fromkeys(c for v in FEATURE_VERSIONS if v in groups_by_version for c in groups_by_version[v]))
    absent = [c for c in (*columns, "record_id", "group_id", "y") if c not in dev.columns]
    if absent:
        raise KeyError(f"{info['task_id']}: dataset.csv lacks columns {absent}")
    y = dev["y"].to_numpy(dtype=float)
    if not np.isfinite(y).all():
        raise ValueError(f"{info['task_id']}: non-finite target values in development records")
    base = None
    if info["base_rule"] is not None:
        base = dev["base_y"].to_numpy(dtype=float)   # also the base_y input column of X
        if not np.isfinite(base).all():
            raise ValueError(f"{info['task_id']}: non-finite base_y in development records")
    split = info["split"]
    n_reps = min(int(modeling["repeats"]), int(split["n_unique_partitions"]))
    fold_sets = [fold_indices(dev["record_id"], folds, r) for r in range(n_reps)]
    if any(len(f) != split["n_folds"] for f in fold_sets):
        raise ValueError(f"{info['task_id']}: folds.csv partitions do not have K = {split['n_folds']} folds")
    hypothesis = modeling["feature_hypothesis"]
    versions = {
        v: list(groups_by_version[v]) for v in FEATURE_VERSIONS
        if v in groups_by_version and (v == "original" or (hypothesis.get(v) or "").strip())
    }
    requested = modeling["modes_with_base"] if base is not None else modeling["modes_no_base"]
    modes = [m for m in MODES if m in requested]
    unavailable = {}
    if "ratio" in modes and not ((y > 0).all() and (base > 0).all()):
        modes.remove("ratio")
        unavailable["ratio"] = "needs y > 0 and base_y > 0 for every development record"
    return TaskData(
        task_id=info["task_id"], info=dict(info), dev=dev, X=dev[columns].copy(), y=y, base=base,
        groups=dev["group_id"].to_numpy(dtype=np.int64), folds=fold_sets, n_reps=n_reps,
        n_folds=int(split["n_folds"]), versions=versions, modes=modes, unavailable_modes=unavailable,
        categorical=list(info["categorical_inputs"]), min_element_groups=int(cfg["split"]["min_element_groups"]),
        random_state=int(cfg["split"]["random_state"]),
    )


# ---------------------------------------------------------------- results


def scheme_id(label: str, mode: str, version: str) -> str:
    return f"{label}|{mode}|{version}"


def complexity_key(label: str, mode: str, version: str) -> tuple[int, int, int]:
    """Rule 4 order: model (LABELS), then original < grouped < engineered, then direct < delta < ratio."""
    return (
        LABELS.index(label),
        FEATURE_VERSIONS.index(version) if version in FEATURE_VERSIONS else -1,
        MODES.index(mode) if mode in MODES else -1,
    )


def sample_sd(values) -> float | None:
    values = np.asarray(values, dtype=float)
    return float(np.std(values, ddof=1)) if values.size >= 2 else None


def improvement_pct(floor_mae: float, mae: float) -> float | None:
    """100 x (floor - model) / floor; None when the floor MAE is 0."""
    return None if floor_mae == 0 else 100.0 * (floor_mae - mae) / floor_mae


@dataclass
class SchemeResult:
    """One candidate evaluated on the n_reps x K outer folds (arrays are rep-major)."""

    scheme_id: str
    label: str
    stage: str
    source: str                  # direct / nested
    scheme: dict                 # nested: the untuned base scheme
    oof: np.ndarray              # (n_reps, n), units of y
    fold_mae: np.ndarray         # (n_reps, K)
    fold_rmse: np.ndarray
    fold_r2: np.ndarray          # NaN where undefined
    fold_n: np.ndarray
    fold_info: list[dict]        # one per (rep, fold): kept/dropped columns, train MAE, ...
    t_oof: np.ndarray | None = None
    t_std: np.ndarray | None = None
    nested: list[dict] | None = None
    metrics: dict = field(default_factory=dict)
    seconds: float = 0.0

    @property
    def mode(self) -> str:
        return self.scheme["mode"]

    @property
    def version(self) -> str:
        return self.scheme["feature_version"]

    @property
    def is_control(self) -> bool:
        return self.label in CONTROL_MODELS

    @property
    def key(self) -> tuple[int, int, int]:
        return complexity_key(self.label, self.mode, self.version)

    @property
    def mae(self) -> float:
        return self.metrics["mae_mean"]

    def fold_ids(self) -> list[tuple[int, int]]:
        return [(r, k) for r in range(self.fold_mae.shape[0]) for k in range(self.fold_mae.shape[1])]


def cv_summary(result: SchemeResult, y: np.ndarray) -> dict:
    """cv_metrics over all n_reps x K validation folds (SD with ddof=1)."""
    mae, rmse, r2 = result.fold_mae.ravel(), result.fold_rmse.ravel(), result.fold_r2.ravel()
    defined = r2[~np.isnan(r2)]
    oof_r2 = [regression_metrics(y, oof)["r2"] for oof in result.oof]
    oof_r2 = [v for v in oof_r2 if v is not None]
    return {
        "mae_mean": float(mae.mean()),
        "mae_std": sample_sd(mae),
        "rmse_mean": float(rmse.mean()),
        "rmse_std": sample_sd(rmse),
        "r2_mean": float(defined.mean()) if defined.size else None,
        "r2_std": sample_sd(defined),
        "n_r2_undefined": int(np.isnan(r2).sum()),
        "oof_r2": float(np.mean(oof_r2)) if oof_r2 else None,
        "rep_std": sample_sd(result.fold_mae.mean(axis=1)),
        "n_folds": int(mae.size),
    }


def _from_reps(label: str, stage: str, source: str, scheme: dict, reps: Sequence[Mapping], y: np.ndarray,
               nested: list[dict] | None = None, seconds: float = 0.0) -> SchemeResult:
    gp = scheme["model"] == "GP"
    result = SchemeResult(
        scheme_id=scheme_id(label, scheme["mode"], scheme["feature_version"]),
        label=label, stage=stage, source=source, scheme=scheme,
        oof=np.vstack([r["oof"] for r in reps]),
        fold_mae=np.array([r["fold_mae"] for r in reps], dtype=float),
        fold_rmse=np.array([r["fold_rmse"] for r in reps], dtype=float),
        fold_r2=np.array([[np.nan if v is None else v for v in r["fold_r2"]] for r in reps], dtype=float),
        fold_n=np.array([r["fold_n"] for r in reps], dtype=np.int64),
        fold_info=[{"rep": i, "fold": k, **info} for i, r in enumerate(reps) for k, info in enumerate(r["fold_info"])],
        t_oof=np.vstack([r["t_oof"] for r in reps]) if gp else None,
        t_std=np.vstack([r["t_std_oof"] for r in reps]) if gp else None,
        nested=nested, seconds=seconds,
    )
    result.metrics = cv_summary(result, y)
    return result


def best_result(results: Mapping[str, SchemeResult], label: str | None = None,
                predicate: Callable[[SchemeResult], bool] | None = None) -> SchemeResult:
    """Lowest CV MAE mean (ties: the simpler scheme) among results with `label` / `predicate`."""
    pool = [r for r in results.values() if (label is None or r.label == label) and (predicate is None or predicate(r))]
    if not pool:
        raise LookupError(f"no evaluated scheme with label {label!r}")
    return min(pool, key=lambda r: (r.mae, r.key))


# ----------------------------------------------------------------- schemes


def control_scheme(data: TaskData, model: str) -> dict:
    return make_scheme(model, NO_MODE, NO_MODE, {}, [], [], data.min_element_groups, data.random_state)


def model_scheme(data: TaskData, model: str, mode: str, version: str, cfg: Mapping,
                 monotone: Mapping[str, int] | None = None) -> dict:
    """A candidate with full parameters; LightGBM gets monotone constraints only when
    monotone_confirmed is true for the task, unless `monotone` is given."""
    modeling = cfg["modeling"]
    columns = data.versions[version]
    if monotone is None:
        monotone = {}
        if model == "LightGBM" and modeling["monotone_confirmed"].get(data.task_id, False):
            monotone, _ = monotone_mapping(data.task_id, columns, mode, modeling)
    return make_scheme(
        model, mode, version, full_params(model, modeling, data.random_state), columns, data.categorical,
        data.min_element_groups, data.random_state, monotone,
    )


def stage_a_candidates(data: TaskData, cfg: Mapping) -> list[tuple[str, dict]]:
    """Controls, then LinearRegression, Ridge, GP, RF, ExtraTrees, LightGBM (untuned) for every
    available mode and participating feature version."""
    out = [("Base", control_scheme(data, "Base"))] if data.has_base else []
    out.append(("Mean", control_scheme(data, "Mean")))
    for version in data.versions:
        for mode in data.modes:
            out += [(model, model_scheme(data, model, mode, version, cfg)) for model in STAGE_A_MODELS]
    return out


def evaluate_scheme(data: TaskData, label: str, scheme: dict, cfg: Mapping, *, stage: str = "A",
                    progress=None) -> SchemeResult:
    """Score one candidate on every saved partition: nested CV for Ridge and tuned LightGBM."""
    start = time.perf_counter()
    if label in NESTED_LABELS:
        level = logging.INFO if label == TUNED_LABEL else logging.DEBUG
        nested = nested_cv(scheme, data.X, data.y, data.base, data.groups, data.folds, cfg,
                           progress=progress, label=scheme_id(label, scheme["mode"], scheme["feature_version"]),
                           log_level=level)
        return _from_reps(label, stage, "nested", scheme, nested["reps"], data.y, nested["folds"],
                          time.perf_counter() - start)
    reps = []
    for folds in data.folds:
        reps.append(oof_predict(scheme, data.X, data.y, data.base, data.groups, folds, extras=True))
        if progress is not None:
            progress.add(len(folds))
    return _from_reps(label, stage, "direct", scheme, reps, data.y, None, time.perf_counter() - start)


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4g}"


def run_stage_a(data: TaskData, cfg: Mapping, progress) -> dict[str, SchemeResult]:
    """Stage A: controls and candidate models on the same n_reps partitions."""
    candidates = stage_a_candidates(data, cfg)
    results: dict[str, SchemeResult] = {}
    for i, (label, scheme) in enumerate(candidates, 1):
        result = evaluate_scheme(data, label, scheme, cfg, progress=progress)
        results[result.scheme_id] = result
        progress.log("stage A %d/%d %s: CV MAE %s ± %s (%.1f s)", i, len(candidates), result.scheme_id,
                     _fmt(result.mae), _fmt(result.metrics["mae_std"]), result.seconds)
        n_warnings = sum(info["n_warnings"] for info in result.fold_info)
        if n_warnings:
            log.info("[%s] %s: %d GP convergence warning(s) in %d fits (counted, not suppressed globally)",
                     data.task_id, result.scheme_id, n_warnings, len(result.fold_info))
    return results


def run_stage_b(data: TaskData, results: Mapping[str, SchemeResult], cfg: Mapping, progress) -> SchemeResult:
    """Stage B: nested Optuna tuning of LightGBM for its best mode x version of stage A."""
    best = best_result(results, "LightGBM")
    progress.log("stage B: nested tuning of LightGBM for %s|%s (best untuned: CV MAE %s)",
                 best.mode, best.version, _fmt(best.mae))
    result = evaluate_scheme(data, TUNED_LABEL, best.scheme, cfg, stage="B", progress=progress)
    progress.log("stage B %s: CV MAE %s ± %s (%.1f s)", result.scheme_id, _fmt(result.mae),
                 _fmt(result.metrics["mae_std"]), result.seconds)
    return result


# ------------------------------------------------------------------- rules


def _entry(result: SchemeResult, mae: float, sd: float | None) -> dict:
    return {"id": result.scheme_id, "key": result.key, "is_control": result.is_control, "mae": mae, "sd": sd}


def apply_rules(entries: Sequence[Mapping], floor_id: str, tie_pct: float, stable_ratio: float) -> tuple[str, dict]:
    """Rules 3-5 on entries {id, key, is_control, mae, sd}.

    3: the best non-control must be more than tie_pct % below the floor, else the floor is locked.
    4: among schemes within tie_pct % of the best MAE, the simplest.
    5: if that scheme's fold MAE SD is >= stable_ratio x the SD of others in the range, the
       simplest of those more stable schemes instead.
    """
    by_id = {e["id"]: e for e in entries}
    floor = by_id[floor_id]
    models = [e for e in entries if not e["is_control"]]
    best_model = min(models, key=lambda e: (e["mae"], e["key"]))
    gain = improvement_pct(floor["mae"], best_model["mae"])
    detail = {
        "floor_id": floor_id, "floor_mae": floor["mae"], "best_model_id": best_model["id"],
        "best_model_mae": best_model["mae"], "best_model_gain_pct": gain,
    }
    if gain is None or not gain > tie_pct:
        return floor_id, {**detail, "rule": "floor", "tie_ids": [], "simplest_id": floor_id}
    best = min(entries, key=lambda e: (e["mae"], e["key"]))
    if best["mae"] == 0:
        tie = [e for e in entries if e["mae"] == 0]
    else:
        tie = [e for e in entries if 100.0 * (e["mae"] - best["mae"]) / best["mae"] <= tie_pct]
    tie.sort(key=lambda e: e["key"])
    first = tie[0]
    stable = [
        e for e in tie[1:]
        if first["sd"] is not None and e["sd"] is not None and first["sd"] > 0
        and e["sd"] < first["sd"] and first["sd"] >= stable_ratio * e["sd"]
    ]
    detail.update(best_id=best["id"], best_mae=best["mae"], tie_ids=[e["id"] for e in tie], simplest_id=first["id"],
                  simplest_sd=first["sd"])
    if stable:
        chosen = min(stable, key=lambda e: e["key"])
        return chosen["id"], {**detail, "rule": "stability_switch", "chosen_sd": chosen["sd"]}
    return first["id"], {**detail, "rule": "best" if first["id"] == best["id"] else "tie_simplest",
                         "chosen_sd": first["sd"]}


def rep_choices(results: Mapping[str, SchemeResult], floor_id: str, n_reps: int, cfg: Mapping) -> list[str]:
    """Rule 6: rules 3-5 applied to each partition separately."""
    modeling = cfg["modeling"]
    out = []
    for rep in range(n_reps):
        entries = [_entry(r, float(r.fold_mae[rep].mean()), sample_sd(r.fold_mae[rep])) for r in results.values()]
        out.append(apply_rules(entries, floor_id, modeling["simple_tie_pct"], modeling["stable_std_ratio"])[0])
    return out


def select_scheme(data: TaskData, results: Mapping[str, SchemeResult], cfg: Mapping) -> dict:
    """Stage D: the locked scheme, its status, per-partition choices and agreement (rules 1-6)."""
    modeling = cfg["modeling"]
    tie = modeling["simple_tie_pct"]
    floor_id = scheme_id(data.floor, NO_MODE, NO_MODE)
    entries = [_entry(r, r.mae, r.metrics["mae_std"]) for r in results.values()]
    locked_id, rule = apply_rules(entries, floor_id, tie, modeling["stable_std_ratio"])
    choices = rep_choices(results, floor_id, data.n_reps, cfg)
    locked, floor = results[locked_id], results[floor_id]
    beats = 0
    if locked_id != floor_id:
        for rep in range(data.n_reps):
            gain = improvement_pct(float(floor.fold_mae[rep].mean()), float(locked.fold_mae[rep].mean()))
            beats += int(gain is not None and gain > tie)
    if rule["rule"] == "floor":
        status = STATUS_FLOOR
    elif locked.is_control:
        status = STATUS_CONTROL
    else:
        status = STATUS_SELECTED
    return {
        "locked_id": locked_id,
        "floor_id": floor_id,
        "floor_control": data.floor,
        "status": status,
        "rule": rule,
        "rep_choices": choices,
        "selection_agreement": sum(c == locked_id for c in choices) / data.n_reps,
        "beats_floor_reps": beats,
        "floor_mae": floor.mae,
        "improvement_vs_floor_pct": improvement_pct(floor.mae, locked.mae),
    }


def tuning_text(gain: float | None, tie: float) -> str:
    """How nested tuning changed the CV MAE of LightGBM, in words. `gain` is the improvement of tuned on
    untuned, 100 x (untuned - tuned) / untuned: positive when tuning lowered the MAE, negative when it raised it."""
    if gain is None:
        return "the effect of tuning LightGBM on its CV MAE was not computed"
    if gain > 0:
        verdict = "more" if gain > tie else "not more"
        return f"tuning lowered the CV MAE of LightGBM by {_fmt(gain)}% versus untuned ({verdict} than {tie:g}%)"
    if gain < 0:
        return f"tuning raised the CV MAE of LightGBM by {_fmt(-gain)}% versus untuned (no improvement)"
    return "tuning left the CV MAE of LightGBM unchanged (no improvement)"


def selection_reason(selection: Mapping, results: Mapping[str, SchemeResult], data: TaskData, cfg: Mapping,
                     tuning_effect: Mapping | None, top_share: Mapping) -> str:
    """Rule 7: which rule decided, the floor gap, the tuning gain, stability and agreement."""
    modeling = cfg["modeling"]
    tie, ratio = modeling["simple_tie_pct"], modeling["stable_std_ratio"]
    rule = selection["rule"]
    locked = results[selection["locked_id"]]
    parts = []
    if rule["rule"] == "floor":
        parts.append(
            f"floor rule: the best non-control scheme {rule['best_model_id']} (CV MAE {_fmt(rule['best_model_mae'])}) "
            f"is not more than {tie:g}% below the floor {rule['floor_id']} (CV MAE {_fmt(rule['floor_mae'])}; "
            f"gain {_fmt(rule['best_model_gain_pct'])}%), so the floor control is locked"
        )
    else:
        parts.append(f"best CV MAE {_fmt(rule['best_mae'])} by {rule['best_id']}; "
                     f"{len(rule['tie_ids'])} scheme(s) within {tie:g}% of it")
        if rule["rule"] == "best":
            parts.append("the best scheme is also the simplest in that range")
        elif rule["rule"] == "tie_simplest":
            gap = 100.0 * (locked.mae - rule["best_mae"]) / rule["best_mae"] if rule["best_mae"] else 0.0
            parts.append(f"simplest in that range: {locked.scheme_id} (+{gap:.2f}% vs the best)")
        else:
            parts.append(
                f"stability rule: the simplest in range, {rule['simplest_id']}, has fold MAE SD {_fmt(rule['simplest_sd'])} "
                f">= {ratio:g} x that of {locked.scheme_id} (SD {_fmt(rule['chosen_sd'])}); switched to the simplest "
                f"more stable scheme"
            )
        parts.append(f"floor {rule['floor_id']} CV MAE {_fmt(rule['floor_mae'])}; the locked scheme improves on it by "
                     f"{_fmt(selection['improvement_vs_floor_pct'])}%")
        if locked.is_control:
            parts.append("a control lies within the tie range of the best model, so the control is locked")
    if tuning_effect is not None:
        parts.append(tuning_text(tuning_effect.get("improvement_pct"), tie))
    parts.append(f"locked fold MAE SD {_fmt(locked.metrics['mae_std'])}")
    agree = selection["selection_agreement"]
    parts.append(f"per-partition agreement {round(agree * data.n_reps)}/{data.n_reps}; the locked scheme beats the floor "
                 f"by more than {tie:g}% in {selection['beats_floor_reps']}/{data.n_reps} partition(s)")
    if data.n_reps == 1:
        parts.append("repeats = 1: stability across partitions cannot be checked")
    elif agree <= 0.5:
        parts.append("the selection is sensitive to the partition (agreement at most half)")
    if top_share.get("share") is not None:
        parts.append(f"largest share of absolute error from one group: {100 * top_share['share']:.1f}% "
                     f"(group {top_share['group_id']}), noted only")
    return "; ".join(parts) + "."


# ------------------------------------------------------------- final stage


@dataclass
class FinalScheme:
    """A stage A/B candidate with its final parameters (tuned on the main folds if Ridge or
    tuned LightGBM, else the fixed settings)."""

    result: SchemeResult
    scheme: dict
    tuning: dict | None
    trials: pd.DataFrame | None

    @property
    def scheme_id(self) -> str:
        return self.result.scheme_id


def tuning_record(choice: Mapping) -> dict:
    """selection.json `tuning` from a tune() choice."""
    return {
        "method": choice["method"], "seed": choice["seed"], "n_trials": choice["n_trials"],
        "n_folds": choice["n_folds"], "n_train": choice["n_train"], "search_space": choice["space"],
        "one_se_rule": choice["one_se_rule"], "threshold": choice["threshold"], "se": choice["se"],
        "one_se_cost": choice["one_se_cost"], "best_params": choice["best_params"], "params": choice["params"],
        "chosen_trial": choice["chosen_trial"], "best_trial": choice["best_trial"],
        "best_mae": choice["best_mae"], "chosen_mae": choice["chosen_mae"],
    }


def final_scheme(data: TaskData, result: SchemeResult, cfg: Mapping, progress=None) -> FinalScheme:
    """Final parameters: Ridge and tuned LightGBM are tuned once more on the main folds of all
    development records (seed = optuna.seed); other schemes keep their fixed settings."""
    if result.label not in NESTED_LABELS:
        return FinalScheme(result, result.scheme, None, None)
    choice, trials = tune(result.scheme, data.X, data.y, data.base, data.groups, data.folds[0],
                          cfg["modeling"]["optuna"]["seed"], cfg, progress=progress)
    return FinalScheme(result, with_params(result.scheme, choice["params"]), tuning_record(choice), trials)


@dataclass
class FinalStage:
    locked: FinalScheme
    final_run: dict                       # oof_predict on the main folds, with fold pipelines
    final_fit: dict                       # fit on every development record (pipeline, pred)
    comparison: dict[str, FinalScheme]    # RF / ExtraTrees / LightGBM (tuned)
    main_runs: dict[str, dict]            # scheme_id -> main-fold oof_predict result
    diagnostic: FinalScheme               # locked, or the best non-control if a control is locked
    finals: dict[str, FinalScheme]


def finalize(data: TaskData, results: Mapping[str, SchemeResult], selection: Mapping, cfg: Mapping,
             progress) -> FinalStage:
    """Stage E: final parameters, final_oof on the main folds, comparison schemes and the final fit."""
    finals: dict[str, FinalScheme] = {}
    main_runs: dict[str, dict] = {}

    def final_of(result: SchemeResult) -> FinalScheme:
        if result.scheme_id not in finals:
            finals[result.scheme_id] = final_scheme(data, result, cfg, progress)
        return finals[result.scheme_id]

    def main_run(final: FinalScheme) -> dict:
        if final.scheme_id not in main_runs:
            main_runs[final.scheme_id] = oof_predict(final.scheme, data.X, data.y, data.base, data.groups,
                                                     data.folds[0], extras=True, keep_pipelines=True)
            progress.add(data.n_folds)
        return main_runs[final.scheme_id]

    locked = final_of(results[selection["locked_id"]])
    final_run = main_run(locked)
    progress.log("stage E: final parameters and final_oof of %s", locked.scheme_id)
    comparison = {}
    for label in COMPARISON_LABELS:
        final = final_of(best_result(results, label))
        main_run(final)
        comparison[COMPARISON_NAMES[label]] = final
    final_fit = fit_predict(locked.scheme, data.X, data.y, data.base, data.groups, data.X, data.base,
                            keep_pipeline=True, extras=True)
    progress.add(1)
    diag_result = locked.result if not locked.result.is_control else best_result(results, predicate=lambda r: not r.is_control)
    diagnostic = final_of(diag_result)
    main_run(diagnostic)
    progress.log("stage E done: comparison schemes %s", ", ".join(f.scheme_id for f in comparison.values()))
    return FinalStage(locked=locked, final_run=final_run, final_fit=final_fit, comparison=comparison,
                      main_runs=main_runs, diagnostic=diagnostic, finals=finals)
