"""Search spaces, tuning with the 1-SE rule, and nested CV.

LightGBM is tuned with Optuna's TPE sampler and Ridge over the ridge_alphas grid, in both
cases only on the inner group folds of the training part that `tune` receives, and always
through oof_predict. No early stopping (no eval_set is ever passed to LightGBM) and no
LightGBMTuner / LightGBMTunerCV: the number of trees is an ordinary hyperparameter.
"""

from __future__ import annotations

import logging
import math
import time
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import optuna
import pandas as pd

from .models import fit_predict, oof_predict, regression_metrics, with_params
from .splits import inner_group_folds

TUNED_PARAMS = {
    # Order used by the 1-SE rule to find the most regularized trial.
    "LightGBM": ("min_child_samples", "num_leaves", "n_estimators", "reg_lambda", "subsample"),
    "Ridge": ("alpha",),
}
# End of each range with the stronger regularization ("STRONGER").
STRONGER = {
    "min_child_samples": "high", "num_leaves": "low", "n_estimators": "low",
    "reg_lambda": "high", "subsample": "low", "alpha": "high",
}
# Range ends with a natural limit (subsample 1.0, reg_lambda near 0): marked with '*'.
NATURAL_LIMITS = {"subsample": "high", "reg_lambda": "low"}
# Fixed while LightGBM is tuned.
LGBM_TUNING_FIXED = {"learning_rate": 0.05, "colsample_bytree": 0.8, "subsample_freq": 1}
METHODS = {"LightGBM": "optuna_tpe", "Ridge": "grid"}


def ridge_alphas(modeling: Mapping) -> list[float]:
    """The Ridge grid: logspace(log10_min, log10_max, num) rounded to 3 significant digits."""
    spec = modeling["ridge_alphas"]
    values = np.logspace(spec["log10_min"], spec["log10_max"], int(spec["num"]))
    return sorted({float(f"{v:.3g}") for v in values})


def search_space(model: str, n_train: int, modeling: Mapping | None = None) -> dict:
    """JSON-native search space. LightGBM: the min_child_samples upper bound depends on n_train,
    the smallest training fold of this tuning. Ridge needs `modeling` for its grid."""
    if model == "LightGBM":
        return {
            "min_child_samples": {"type": "int", "low": 2, "high": max(3, min(20, int(n_train) // 5)), "log": False},
            "num_leaves": {"type": "int", "low": 2, "high": 16, "log": False},
            "n_estimators": {"type": "int", "low": 20, "high": 500, "log": True},
            "reg_lambda": {"type": "float", "low": 1e-3, "high": 10.0, "log": True},
            "subsample": {"type": "float", "low": 0.5, "high": 1.0, "log": False},
        }
    if model == "Ridge":
        if modeling is None:
            raise ValueError("the Ridge search space needs cfg['modeling'] (ridge_alphas)")
        values = ridge_alphas(modeling)
        return {"alpha": {"type": "grid", "values": values, "low": values[0], "high": values[-1], "log": True}}
    raise ValueError(f"{model} is not tuned (only {sorted(TUNED_PARAMS)})")


def suggest_params(
    trial: optuna.Trial, model: str, n_train: int, base_params: Mapping | None = None, modeling: Mapping | None = None
) -> dict:
    """Parameters of one trial (JSON-native); LightGBM also gets LGBM_TUNING_FIXED."""
    params: dict[str, Any] = {}
    for name, spec in search_space(model, n_train, modeling).items():
        if spec["type"] == "int":
            params[name] = int(trial.suggest_int(name, spec["low"], spec["high"], log=spec["log"]))
        elif spec["type"] == "float":
            params[name] = float(trial.suggest_float(name, spec["low"], spec["high"], log=spec["log"]))
        else:
            params[name] = float(trial.suggest_categorical(name, spec["values"]))
    if model == "LightGBM":
        params.update(LGBM_TUNING_FIXED)
    if base_params is not None:
        unknown = sorted(set(params) - set(base_params))
        if unknown:
            raise ValueError(f"{model}: suggested parameter(s) missing from the scheme: {unknown}")
    return params


def make_sampler(model: str, seed: int, modeling: Mapping | None = None) -> optuna.samplers.BaseSampler:
    """LightGBM: TPESampler(multivariate=True, seed); Ridge: GridSampler over ridge_alphas."""
    if model == "LightGBM":
        with warnings.catch_warnings():
            # multivariate TPE is flagged experimental by Optuna; the flag is not a problem here
            warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
            return optuna.samplers.TPESampler(multivariate=True, seed=int(seed))
    if model == "Ridge":
        return optuna.samplers.GridSampler({"alpha": ridge_alphas(modeling)}, seed=int(seed))
    raise ValueError(f"{model} is not tuned")


def n_trials_for(model: str, cfg: Mapping) -> int:
    """Optuna trials for LightGBM; every grid point once for Ridge."""
    if model == "LightGBM":
        return int(cfg["modeling"]["optuna"]["trials"])
    if model == "Ridge":
        return len(ridge_alphas(cfg["modeling"]))
    raise ValueError(f"{model} is not tuned")


def tune(
    scheme: Mapping,
    X: pd.DataFrame,
    y: Any,
    base: Any,
    groups: Any,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    seed: int,
    cfg: Mapping,
    *,
    progress=None,
) -> tuple[dict, pd.DataFrame]:
    """One tuning on the given folds: LightGBM with Optuna TPE, Ridge over its grid.

    `folds` are positions into X (for nested CV: the inner folds of one outer training part,
    which is all that X holds). Returns the 1-SE choice (with the search space actually used)
    and the trial table.
    """
    model = scheme["model"]
    if model not in TUNED_PARAMS:
        raise ValueError(f"{model} is not tuned")
    if len(folds) < 2:
        raise ValueError("tuning needs at least 2 folds")
    modeling = cfg["modeling"]
    n_train = int(min(len(train) for train, _ in folds))

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, model, n_train, base_params=scheme["params"], modeling=modeling)
        result = oof_predict(with_params(scheme, params), X, y, base, groups, folds)
        if progress is not None:
            progress.add(len(folds))
        trial.set_user_attr("params", params)
        trial.set_user_attr("fold_mae", [float(v) for v in result["fold_mae"]])
        return float(np.mean(result["fold_mae"]))

    study = optuna.create_study(direction="minimize", sampler=make_sampler(model, seed, modeling))
    study.optimize(objective, n_trials=n_trials_for(model, cfg), n_jobs=1)
    trials = [
        {"number": int(t.number), "params": t.user_attrs["params"], "fold_mae": t.user_attrs["fold_mae"],
         "mean_mae": float(t.value)}
        for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE
    ]
    choice = one_se_choice(trials, model, modeling["optuna"]["one_se_rule"])
    choice.update(
        method=METHODS[model], seed=int(seed), n_trials=len(trials), n_folds=len(folds), n_train=n_train,
        space=search_space(model, n_train, modeling),
    )
    return choice, trials_table(trials, choice, model)


def one_se_choice(trials: Sequence[Mapping], model: str, one_se_rule: bool) -> dict:
    """1-SE rule over trial records {number, params, fold_mae, mean_mae}.

    b = trial with the smallest mean MAE (ties: lower number); se = SD(fold MAE of b, ddof=1) /
    sqrt(k); among trials with mean <= mean_b + se, the most regularized one in TUNED_PARAMS
    order (LightGBM: min_child_samples high, num_leaves low, n_estimators low, reg_lambda high,
    subsample low; Ridge: alpha high). With one_se_rule false b is chosen; both are recorded.
    """
    if not trials:
        raise ValueError("no completed trials")
    order = TUNED_PARAMS[model]
    means = [float(t["mean_mae"]) for t in trials]
    best = min(range(len(trials)), key=lambda i: (means[i], trials[i]["number"]))
    fold = np.asarray(trials[best]["fold_mae"], dtype=float)
    se = float(np.std(fold, ddof=1) / math.sqrt(len(fold))) if len(fold) >= 2 else 0.0
    threshold = means[best] + se
    within = [i for i in range(len(trials)) if means[i] <= threshold]

    def strength(i: int) -> tuple:
        params = trials[i]["params"]
        return (*(-params[p] if STRONGER[p] == "high" else params[p] for p in order), trials[i]["number"])

    chosen = min(within, key=strength) if one_se_rule else best
    return {
        "params": dict(trials[chosen]["params"]),
        "best_params": dict(trials[best]["params"]),
        "chosen_trial": int(trials[chosen]["number"]),
        "best_trial": int(trials[best]["number"]),
        "chosen_mae": means[chosen],
        "best_mae": means[best],
        "se": se,
        "threshold": float(threshold),
        "one_se_cost": means[chosen] - means[best],
        "one_se_rule": bool(one_se_rule),
        "n_within_one_se": len(within),
    }


def trials_table(trials: Sequence[Mapping], choice: Mapping, model: str) -> pd.DataFrame:
    """One row per trial: number, tuned parameters, mean and per-fold MAE, 1-SE flags."""
    rows = []
    for t in trials:
        rows.append({
            "number": t["number"],
            **{p: t["params"][p] for p in TUNED_PARAMS[model]},
            "mean_mae": t["mean_mae"],
            "fold_mae": ";".join(f"{v:.10g}" for v in t["fold_mae"]),
            "within_one_se": t["mean_mae"] <= choice["threshold"],
            "is_best": t["number"] == choice["best_trial"],
            "is_chosen": t["number"] == choice["chosen_trial"],
        })
    return pd.DataFrame(rows)


def tuned_values(scheme: Mapping) -> dict:
    """The tuned parameters of a scheme (TUNED_PARAMS order)."""
    return {p: scheme["params"][p] for p in TUNED_PARAMS[scheme["model"]]}


def nested_cv(
    scheme: Mapping,
    X: pd.DataFrame,
    y: Any,
    base: Any,
    groups: Any,
    folds_by_rep: Sequence[Sequence[tuple[np.ndarray, np.ndarray]]],
    cfg: Mapping,
    *,
    progress=None,
    label: str | None = None,
    log_level: int = logging.DEBUG,
) -> dict:
    """Nested CV of a tuned scheme (LightGBM or Ridge).

    Outer folds are the saved partitions. For each outer fold the training part is split into
    inner group folds (inner_group_folds) and tuned there only, with seed optuna.seed + 100 r + k;
    the chosen parameters are refit on the whole training part and scored on the outer
    validation fold. With fewer than 2 training groups the untuned settings are used and
    recorded. Returns {"reps": per-partition results shaped like oof_predict's, "folds": one
    record per outer fold (parameters, search space, inner folds, 1-SE details)}.
    """
    model = scheme["model"]
    label = label or model
    optuna_cfg = cfg["modeling"]["optuna"]
    y = np.asarray(y, dtype=float)
    groups = np.asarray(groups)
    base = None if base is None else np.asarray(base, dtype=float)
    reps, records = [], []
    for r, folds in enumerate(folds_by_rep):
        rep = {"oof": np.full(len(y), np.nan), "t_oof": np.full(len(y), np.nan),
               "t_std_oof": np.full(len(y), np.nan) if model == "GP" else None,
               "fold_mae": [], "fold_rmse": [], "fold_r2": [], "fold_n": [], "fold_info": []}
        for k, (train, val) in enumerate(folds):
            start = time.perf_counter()
            inner = inner_group_folds(groups[train], optuna_cfg["inner_max_folds"])
            base_train = None if base is None else base[train]
            base_val = None if base is None else base[val]
            choice, fitted = None, scheme
            if inner:
                choice, _ = tune(
                    scheme, X.iloc[train], y[train], base_train, groups[train], inner,
                    optuna_cfg["seed"] + 100 * r + k, cfg, progress=progress,
                )
                fitted = with_params(scheme, choice["params"])
            res = fit_predict(fitted, X.iloc[train], y[train], base_train, groups[train], X.iloc[val], base_val, extras=True)
            if progress is not None:
                progress.add(1)
            metrics = regression_metrics(y[val], res["pred"])
            rep["oof"][val] = res["pred"]
            rep["t_oof"][val] = res["t_pred"]
            for key, value in (("fold_mae", metrics["mae"]), ("fold_rmse", metrics["rmse"]),
                               ("fold_r2", metrics["r2"]), ("fold_n", metrics["n"])):
                rep[key].append(value)
            rep["fold_info"].append({
                "kept_columns": res["kept_columns"], "dropped_columns": res["dropped_columns"],
                "monotone_active": res["monotone_active"], "monotone_inactive": res["monotone_inactive"],
                "n_warnings": res["n_warnings"], "train_mae": res["train_mae"], "used_columns": res["used_columns"],
            })
            records.append({
                "rep": r, "fold": k, "tuned": choice is not None, "n_inner_folds": len(inner),
                "n_train": int(len(train)), "n_train_groups": int(len(np.unique(groups[train]))),
                "n_train_inner_min": None if choice is None else choice["n_train"],
                "seed": None if choice is None else choice["seed"],
                "params": tuned_values(fitted),
                "best_params": None if choice is None else {p: choice["best_params"][p] for p in TUNED_PARAMS[model]},
                "space": None if choice is None else choice["space"],
                "se": None if choice is None else choice["se"],
                "threshold": None if choice is None else choice["threshold"],
                "one_se_cost": None if choice is None else choice["one_se_cost"],
                "inner_best_mae": None if choice is None else choice["best_mae"],
                "inner_chosen_mae": None if choice is None else choice["chosen_mae"],
                "chosen_trial": None if choice is None else choice["chosen_trial"],
                "best_trial": None if choice is None else choice["best_trial"],
                "n_trials": None if choice is None else choice["n_trials"],
                "val_mae": metrics["mae"],
            })
            if progress is not None:
                what = f"{len(inner)} inner folds" if choice else "not tuned (fewer than 2 training groups)"
                progress.log("%s rep %d fold %d/%d: %s, val MAE %.4g (%.1f s)", label, r, k + 1, len(folds), what,
                             metrics["mae"], time.perf_counter() - start, level=log_level)
        reps.append(rep)
    return {"reps": reps, "folds": records}


def relative_position(value: float, spec: Mapping) -> float | None:
    """Position of a chosen value in its search range: 0 = low end, 1 = high end (log10 for log
    scales). None when the range has a single value."""
    low, high = float(spec["low"]), float(spec["high"])
    if high == low:
        return None
    if spec["log"]:
        return (math.log10(value) - math.log10(low)) / (math.log10(high) - math.log10(low))
    return (float(value) - low) / (high - low)


def bound_mark(param: str, position: float | None, bound_tol: float) -> str:
    """'@strong' / '@weak' when within bound_tol of the stronger / weaker regularization end,
    with '*' for an end that is a natural limit; '' otherwise."""
    if position is None:
        return ""
    end = "low" if position <= bound_tol else "high" if position >= 1 - bound_tol else None
    if end is None:
        return ""
    mark = "@strong" if STRONGER[param] == end else "@weak"
    return mark + ("*" if NATURAL_LIMITS.get(param) == end else "")
