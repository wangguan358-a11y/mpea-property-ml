"""Schemes, pipelines, target modes, in-fold fitting and out-of-fold prediction.

A scheme is a plain JSON-native dict that fully describes one reproducible model. Every fit
in `train` (comparison, nested tuning, final fit) goes through fit_predict / oof_predict, and
every pipeline is built from standard scikit-learn and LightGBM classes only, so a saved model
loads without this package. The target-mode inversion is done by the caller from
scheme["mode"] (from_target), never inside the pipeline.
"""

from __future__ import annotations

import copy
import warnings
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder, StandardScaler

from .features import BASE_COLUMN, CATEGORICAL_INPUTS, ELEMENT_PREFIX, FEATURE_VERSIONS
from .features import frequent_composition_columns, is_composition_column
from .fileio import json_problems, json_round_trip, to_native

MODEL_NAMES = ("Mean", "Base", "LinearRegression", "Ridge", "GP", "RF", "ExtraTrees", "LightGBM")
CONTROL_MODELS = ("Mean", "Base")
SCALED_MODELS = ("LinearRegression", "Ridge", "GP")       # MinMax / Standard scaling
TREE_MODELS = ("RF", "ExtraTrees", "LightGBM")             # no scaling, same preprocessing
MODES = ("direct", "delta", "ratio")
NO_MODE = "none"                                           # mode and feature_version of controls
SCHEME_KEYS = (
    "model", "mode", "feature_version", "params", "columns", "categorical",
    "min_element_groups", "random_state", "monotone",
)
ESTIMATORS = {
    "LinearRegression": LinearRegression,
    "Ridge": Ridge,
    "RF": RandomForestRegressor,
    "ExtraTrees": ExtraTreesRegressor,
    "LightGBM": LGBMRegressor,
}
# GP parameters are recorded in full and the kernel is rebuilt from them only.
GP_PARAM_KEYS = (
    "alpha", "ard", "bounds", "constant_init", "length_scale_init", "n_restarts_optimizer",
    "noise_init", "normalize_y", "nu", "optimizer", "random_state",
)
GP_BOUND_KEYS = ("constant", "length_scale", "noise")
STANDARD_MODULES = ("sklearn", "lightgbm")
TRANSFORMER_STRINGS = ("passthrough", "drop")


class SchemeError(ValueError):
    """A scheme is incomplete or inconsistent; `problems` lists every issue."""

    def __init__(self, problems: Sequence[str]):
        self.problems = list(problems)
        super().__init__("invalid scheme:\n" + "\n".join(f"  - {p}" for p in self.problems))


def is_control(scheme: Mapping) -> bool:
    return scheme["model"] in CONTROL_MODELS


# ------------------------------------------------------------ parameters


def full_params(model: str, modeling: Mapping, random_state: int, overrides: Mapping | None = None) -> dict:
    """Complete JSON-native constructor parameters of `model` (untuned parts written out).

    `modeling` is cfg["modeling"]; `overrides` (e.g. tuned values) replace config values; the
    scheme's `random_state` replaces any other value. Controls have no parameters.
    """
    overrides = to_native(dict(overrides or {}))
    if model in CONTROL_MODELS:
        if overrides:
            raise ValueError(f"{model} control takes no parameters")
        return {}
    if model == "GP":
        gp = modeling["gp"]
        params = {
            "alpha": 1e-10,                     # jitter added to the kernel diagonal
            "ard": False,                       # isotropic length scale (fixed)
            "bounds": {k: [float(v) for v in gp["bounds"][k]] for k in GP_BOUND_KEYS},
            "constant_init": 1.0,
            "length_scale_init": 1.0,
            "n_restarts_optimizer": int(gp["n_restarts_optimizer"]),
            "noise_init": float(gp["noise_init"]),
            "normalize_y": True,
            "nu": float(gp["nu"]),
            "optimizer": "fmin_l_bfgs_b",
        }
        unknown = sorted(set(overrides) - set(params))
        if unknown:
            raise ValueError(f"unknown GP parameter(s): {unknown}")
        params.update(overrides)
        params["random_state"] = int(random_state)
        return dict(sorted(params.items()))
    if model not in ESTIMATORS:
        raise ValueError(f"unknown model {model!r}; expected one of {MODEL_NAMES}")
    given: dict[str, Any] = {
        "RF": dict(modeling["rf_params"]),
        "ExtraTrees": dict(modeling["et_params"]),
        "LightGBM": {**modeling["lgbm_untuned"], **modeling["lgbm_fixed"]},
    }.get(model, {})
    given.update(overrides)
    defaults = ESTIMATORS[model]().get_params()
    if "n_jobs" in defaults or model == "LightGBM":
        given["n_jobs"] = 1                     # single thread for reproducibility
    if "random_state" in defaults:
        given["random_state"] = int(random_state)
    params = ESTIMATORS[model](**given).get_params()
    return to_native(dict(sorted(params.items())))


def make_scheme(
    model: str,
    mode: str,
    feature_version: str,
    params: Mapping,
    columns: Sequence[str],
    categorical: Sequence[str],
    min_element_groups: int,
    random_state: int,
    monotone: Mapping[str, int] | None = None,
) -> dict:
    """A scheme dict. `categorical` may list every categorical input of the task;
    only those among `columns` are kept. Raises SchemeError on structural problems."""
    columns = list(columns)
    scheme = {
        "model": model,
        "mode": mode,
        "feature_version": feature_version,
        "params": to_native(dict(params)),
        "columns": columns,
        "categorical": [c for c in columns if c in set(categorical)],
        "min_element_groups": int(min_element_groups),
        "random_state": int(random_state),
        "monotone": {str(k): int(v) for k, v in (monotone or {}).items()},
    }
    problems = check_scheme(scheme)
    if problems:
        raise SchemeError(problems)
    return scheme


def with_params(scheme: Mapping, overrides: Mapping) -> dict:
    """Copy of `scheme` with some parameters replaced (keys must already exist)."""
    unknown = sorted(set(overrides) - set(scheme["params"]))
    if unknown:
        raise ValueError(f"{scheme['model']}: unknown parameter(s) {unknown}")
    out = copy.deepcopy(dict(scheme))
    out["params"].update(to_native(dict(overrides)))
    return out


def check_scheme(
    scheme: Mapping, feature_groups: Mapping[str, Sequence[str]] | None = None, has_base: bool | None = None
) -> list[str]:
    """Problems with a scheme (empty when valid).

    Always: keys, model and mode, controls use "none", monotone only for LightGBM, complete
    JSON-native parameters, JSON round trip. With `feature_groups` (task.json): columns equal the
    version's column list. With `has_base`: tasks without a base value use direct mode only.
    """
    problems: list[str] = []
    if not isinstance(scheme, Mapping):
        return [f"scheme must be a dict, got {type(scheme).__name__}"]
    keys = list(scheme)
    if sorted(keys) != sorted(SCHEME_KEYS):
        missing = [k for k in SCHEME_KEYS if k not in scheme]
        extra = [k for k in keys if k not in SCHEME_KEYS]
        problems.append(f"keys differ from {list(SCHEME_KEYS)} (missing {missing}, unknown {extra})")
        return problems
    model, mode, version = scheme["model"], scheme["mode"], scheme["feature_version"]
    columns, categorical, monotone = scheme["columns"], scheme["categorical"], scheme["monotone"]
    if model not in MODEL_NAMES:
        problems.append(f"unknown model {model!r}")
        return problems
    if not (isinstance(columns, list) and all(type(c) is str for c in columns)):
        problems.append("columns must be a list of strings")
        columns = []
    if len(set(columns)) != len(columns):
        problems.append("duplicate columns")
    if model in CONTROL_MODELS:
        if (mode, version) != (NO_MODE, NO_MODE):
            problems.append(f"{model} control needs mode and feature_version 'none', got {mode!r}/{version!r}")
        if columns or categorical or scheme["params"] or monotone:
            problems.append(f"{model} control takes no columns, categorical columns, parameters or monotone constraints")
        if model == "Base" and has_base is False:
            problems.append("Base control needs a task with a base value")
    else:
        if mode not in MODES:
            problems.append(f"unknown mode {mode!r}; expected one of {MODES}")
        if version not in FEATURE_VERSIONS:
            problems.append(f"unknown feature_version {version!r}; expected one of {FEATURE_VERSIONS}")
        if has_base is False and mode != "direct":
            problems.append(f"mode {mode!r} needs a base value; tasks without one use direct only")
        if has_base is False and BASE_COLUMN in columns:
            problems.append("base_y is an input but the task has no base value")
        if feature_groups is not None and version in FEATURE_VERSIONS:
            expected = feature_groups.get(version)
            if expected is None:
                problems.append(f"feature version {version!r} is not available in task.json")
            elif list(expected) != columns:
                problems.append(f"columns differ from task.json feature_groups[{version!r}]")
        if not columns:
            problems.append("a model needs at least one input column")
    if categorical != [c for c in columns if c in CATEGORICAL_INPUTS]:
        problems.append(f"categorical must list the {CATEGORICAL_INPUTS} input columns in column order")
    for key in ("min_element_groups", "random_state"):
        value = scheme[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < (1 if key == "min_element_groups" else 0):
            problems.append(f"{key} must be a non-negative integer (min_element_groups >= 1), got {value!r}")
    if not isinstance(monotone, Mapping):
        problems.append("monotone must be a dict")
    elif monotone:
        if model != "LightGBM":
            problems.append("monotone constraints are for LightGBM only")
        for column, sign in monotone.items():
            if column not in columns:
                problems.append(f"monotone column {column!r} is not an input column")
            if column in categorical:
                problems.append(f"monotone column {column!r} is categorical")
            if isinstance(sign, bool) or sign not in (-1, 1):
                problems.append(f"monotone sign for {column!r} must be +1 or -1, got {sign!r}")
    problems += [f"params{p[1:]}" for p in json_problems(scheme["params"])]
    if model not in CONTROL_MODELS and not problems:
        problems += _param_problems(model, scheme["params"], scheme["random_state"])
    if not json_problems(dict(scheme)) and json_round_trip(dict(scheme)) != dict(scheme):
        problems.append("scheme changes when written as JSON and read back")
    return problems


def _param_problems(model: str, params: Mapping, random_state: int) -> list[str]:
    if model == "GP":
        problems = []
        if sorted(params) != sorted(GP_PARAM_KEYS):
            problems.append(f"GP params must have exactly {list(GP_PARAM_KEYS)}")
            return problems
        if params["ard"] is not False:
            problems.append("GP ard must be False (isotropic kernel)")
        bounds = params["bounds"]
        if not isinstance(bounds, Mapping) or sorted(bounds) != sorted(GP_BOUND_KEYS):
            problems.append(f"GP bounds must have {list(GP_BOUND_KEYS)}")
        else:
            for key, pair in bounds.items():
                if not (isinstance(pair, list) and len(pair) == 2 and 0 < pair[0] < pair[1]):
                    problems.append(f"GP bounds.{key} must be [low, high] with 0 < low < high")
        if params["random_state"] != random_state:
            problems.append("GP random_state differs from the scheme's random_state")
        return problems
    try:
        rebuilt = to_native(ESTIMATORS[model](**params).get_params())
    except TypeError as exc:
        return [f"{model} params rejected by the estimator: {exc}"]
    if rebuilt != dict(params):
        diff = sorted(set(rebuilt) ^ set(params)) or sorted(k for k in params if rebuilt.get(k) != params[k])
        return [f"{model} params are not complete constructor parameters (differ in {diff})"]
    if "random_state" in params and params["random_state"] != random_state:
        return [f"{model} random_state differs from the scheme's random_state"]
    return []


# --------------------------------------------------------------- targets


def _array(values: Any, name: str) -> np.ndarray:
    out = np.asarray(values, dtype=float)
    if out.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    return out


def to_target(y: Any, base: Any, mode: str) -> np.ndarray:
    """The quantity a model learns: direct y; delta y - base; ratio log(y / base).
    Controls ("none") use y. delta and ratio need `base`; ratio needs y > 0 and base > 0."""
    y = _array(y, "y")
    if mode in ("direct", NO_MODE):
        return y.copy()
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    if base is None:
        raise ValueError(f"mode {mode!r} needs base values (base is None)")
    base = _array(base, "base")
    if base.shape != y.shape:
        raise ValueError("y and base differ in length")
    if mode == "delta":
        return y - base
    if (y <= 0).any() or (base <= 0).any():
        raise ValueError("ratio mode needs positive y and base_y")
    return np.log(y / base)


def from_target(t: Any, base: Any, mode: str) -> np.ndarray:
    """Inverse of to_target: direct t; delta base + t; ratio base * exp(t)."""
    t = _array(t, "t")
    if mode in ("direct", NO_MODE):
        return t.copy()
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    if base is None:
        raise ValueError(f"mode {mode!r} needs base values (base is None)")
    base = _array(base, "base")
    if base.shape != t.shape:
        raise ValueError("t and base differ in length")
    return base + t if mode == "delta" else base * np.exp(t)


def _require_base(scheme: Mapping, *bases: Any) -> None:
    """Base values are optional only for direct mode and the Mean control."""
    needs = scheme["model"] == "Base" or scheme["mode"] in ("delta", "ratio")
    if needs and any(b is None for b in bases):
        raise ValueError(f"{scheme['model']} ({scheme['mode']}) needs base values; got None")


# -------------------------------------------------------------- metrics


def regression_metrics(y_true: Any, y_pred: Any) -> dict:
    """n, MAE, RMSE and R² (None for fewer than 2 records or a constant y)."""
    y_true, y_pred = _array(y_true, "y_true"), _array(y_pred, "y_pred")
    if y_true.shape != y_pred.shape or not len(y_true):
        raise ValueError("y_true and y_pred must be non-empty and of equal length")
    err = y_true - y_pred
    r2 = None
    if len(y_true) >= 2 and not np.all(y_true == y_true[0]):
        r2 = 1.0 - float(np.sum(err**2)) / float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "n": int(len(y_true)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "r2": r2,
    }


# ------------------------------------------------------------ monotone


def monotone_mapping(
    task_id: str, columns: Sequence[str], mode: str, modeling: Mapping
) -> tuple[dict[str, int], list[dict]]:
    """Monotone constraints of one LightGBM scheme and the rules that were skipped.

    monotone_by_element -> x_<El>; monotone_rules -> listed columns; monotone_base_y -> base_y
    (+1) in direct mode only. Categorical columns and columns that are not inputs are skipped.
    """
    columns = list(columns)
    mapping: dict[str, int] = {}
    skipped: list[dict] = []

    def add(column: str, sign: int, rule: str) -> None:
        if column in CATEGORICAL_INPUTS:
            skipped.append({"column": column, "rule": rule, "reason": "categorical column"})
        elif column not in columns:
            skipped.append({"column": column, "rule": rule, "reason": "not an input of this scheme"})
        else:
            mapping[column] = int(sign)

    for element, sign in modeling["monotone_by_element"].get(task_id, {}).items():
        add(f"{ELEMENT_PREFIX}{element}", sign, "monotone_by_element")
    for column, sign in modeling["monotone_rules"].get(task_id, {}).items():
        add(column, sign, "monotone_rules")
    if modeling["monotone_base_y"]:
        if mode == "direct":
            add(BASE_COLUMN, 1, "monotone_base_y")
        elif BASE_COLUMN in columns:
            skipped.append({
                "column": BASE_COLUMN, "rule": "monotone_base_y",
                "reason": f"not used in {mode} mode (it would constrain the difference or log ratio)",
            })
    return mapping, skipped


def output_sources(prep: ColumnTransformer, categorical: Sequence[str]) -> list[tuple[str, str, bool]]:
    """(output name, source input column, is one-hot) for every output column of a fitted
    ColumnTransformer built by build_pipeline."""
    by_length = sorted(categorical, key=len, reverse=True)
    out = []
    for full in prep.get_feature_names_out():
        part, _, feature = str(full).partition("__")
        if part == "cat":
            source = next((c for c in by_length if feature.startswith(f"{c}_")), None)
            if source is None:
                raise ValueError(f"cannot map one-hot column {full!r} to a categorical input")
            out.append((str(full), source, True))
        else:
            out.append((str(full), feature, False))
    return out


def monotone_vector(mapping: Mapping[str, int], sources: Sequence[tuple[str, str, bool]]) -> list[int]:
    """LightGBM monotone_constraints for the preprocessed columns; one-hot columns are always 0."""
    return [0 if onehot else int(mapping.get(source, 0)) for _, source, onehot in sources]


# ------------------------------------------------------------- pipeline


def _gp_estimator(params: Mapping) -> GaussianProcessRegressor:
    bounds = params["bounds"]
    kernel = ConstantKernel(
        constant_value=params["constant_init"], constant_value_bounds=tuple(bounds["constant"])
    ) * Matern(
        length_scale=params["length_scale_init"], length_scale_bounds=tuple(bounds["length_scale"]),
        nu=params["nu"],
    ) + WhiteKernel(noise_level=params["noise_init"], noise_level_bounds=tuple(bounds["noise"]))
    return GaussianProcessRegressor(
        kernel=kernel, alpha=params["alpha"], optimizer=params["optimizer"],
        n_restarts_optimizer=params["n_restarts_optimizer"], normalize_y=params["normalize_y"],
        copy_X_train=True, random_state=params["random_state"],
    )


def _estimator(scheme: Mapping, monotone: Sequence[int] | None = None):
    model, params = scheme["model"], scheme["params"]
    if model == "Mean":
        return DummyRegressor(strategy="mean")
    if model == "GP":
        return _gp_estimator(params)
    if model == "LightGBM" and monotone is not None and any(monotone):
        return LGBMRegressor(**params, monotone_constraints=list(monotone))
    return ESTIMATORS[model](**params)


def _preprocessor(model: str, composition: list[str], continuous: list[str], categorical: list[str]) -> ColumnTransformer:
    scaled = model in SCALED_MODELS
    transformers = []
    if composition:
        transformers.append(("comp", MinMaxScaler() if scaled else "passthrough", composition))
    if continuous:
        impute = SimpleImputer(strategy="median")
        transformers.append((
            "cont", Pipeline([("impute", impute), ("scale", StandardScaler())]) if scaled else impute, continuous,
        ))
    if categorical:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical))
    return ColumnTransformer(transformers, remainder="drop")


def build_pipeline(scheme: Mapping, X_train: pd.DataFrame, groups_train: Any) -> tuple[Pipeline | None, dict]:
    """Unfitted Pipeline (ColumnTransformer + model) for one training fold, and what it kept.

    Composition columns are kept only if at least min_element_groups distinct groups of the
    training rows use them (the target is never looked at). Linear / Ridge / GP: MinMax for
    composition, median + Standard for continuous; trees: no scaling. Categoricals: most
    frequent + one-hot (unknown categories ignored). LightGBM monotone constraints are mapped to
    the preprocessed columns; a constrained column dropped in this fold is left unconstrained.
    The Base control has no pipeline (None); the Mean control is a DummyRegressor.
    """
    info = {"kept_columns": [], "dropped_columns": [], "monotone_active": {}, "monotone_inactive": []}
    model = scheme["model"]
    if model == "Base":
        return None, info
    if model == "Mean":
        return Pipeline([("model", _estimator(scheme))]), info
    columns = list(scheme["columns"])
    absent = [c for c in columns if c not in X_train.columns]
    if absent:
        raise KeyError(f"input columns missing from X: {absent}")
    groups_train = np.asarray(groups_train)
    if len(groups_train) != len(X_train):
        raise ValueError("groups_train and X_train differ in length")
    composition = [c for c in columns if is_composition_column(c)]
    frequent = set(frequent_composition_columns(X_train[composition], groups_train, scheme["min_element_groups"])) \
        if composition else set()
    kept_comp = [c for c in composition if c in frequent]
    categorical = [c for c in columns if c in scheme["categorical"]]
    continuous = [c for c in columns if c not in composition and c not in categorical]
    prep = _preprocessor(model, kept_comp, continuous, categorical)
    vector = None
    if model == "LightGBM" and scheme["monotone"]:
        sources = output_sources(clone(prep).fit(X_train[columns]), categorical)
        vector = monotone_vector(scheme["monotone"], sources)
        present = {source for _, source, onehot in sources if not onehot}
        info["monotone_active"] = {c: s for c, s in scheme["monotone"].items() if c in present}
        info["monotone_inactive"] = [c for c in scheme["monotone"] if c not in present]
    info["kept_columns"] = [c for c in columns if c in frequent or c not in composition]
    info["dropped_columns"] = [c for c in composition if c not in frequent]
    return Pipeline([("prep", prep), ("model", _estimator(scheme, vector))]), info


@contextmanager
def count_warnings(category: type[Warning]) -> Iterator[dict]:
    """Count warnings of `category` raised in the block (the count is in result["n"] afterwards);
    other warnings are re-issued unchanged. Nothing is filtered outside the block."""
    result = {"n": 0}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield result
        records = list(caught)
    result["n"] = sum(issubclass(w.category, category) for w in records)
    for w in records:
        if not issubclass(w.category, category):
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno, source=w.source)


def used_input_columns(pipeline: Pipeline, scheme: Mapping) -> list[str] | None:
    """Input columns (before preprocessing) that a fitted tree model actually splits on."""
    model = pipeline.named_steps["model"]
    sources = output_sources(pipeline.named_steps["prep"], scheme["categorical"])
    if scheme["model"] in ("RF", "ExtraTrees"):
        used = set()
        for tree in model.estimators_:
            features = tree.tree_.feature
            used.update(features[features >= 0].tolist())
    elif scheme["model"] == "LightGBM":
        used = set(np.flatnonzero(model.booster_.feature_importance(importance_type="split") > 0).tolist())
    else:
        return None
    names = {sources[i][1] for i in used}
    return [c for c in scheme["columns"] if c in names]


def _predict_t(pipeline: Pipeline, scheme: Mapping, X: pd.DataFrame, return_std: bool = False):
    data = X[list(scheme["columns"])]
    if return_std:
        return pipeline.predict(data, return_std=True)
    return pipeline.predict(data), None


def fit_predict(
    scheme: Mapping,
    X_train: pd.DataFrame,
    y_train: Any,
    base_train: Any,
    groups_train: Any,
    X_val: pd.DataFrame,
    base_val: Any = None,
    *,
    extras: bool = False,
    keep_pipeline: bool = False,
) -> dict:
    """Fit `scheme` on one training fold and predict the validation rows (in units of y).

    Returns pred, t_pred, t_std (GP only), kept/dropped columns, monotone columns active or
    dropped in this fold, the number of GP convergence warnings and, with `extras`, train_pred,
    train_mae and used_columns (tree models); with `keep_pipeline`, the fitted pipeline.
    `base_*` may be None only for direct mode and the Mean control.
    """
    _require_base(scheme, base_train, base_val)
    model, mode = scheme["model"], scheme["mode"]
    y_train = _array(y_train, "y_train")
    if not np.isfinite(y_train).all():
        raise ValueError("y_train must be finite")
    out = {"t_std": None, "n_warnings": 0, "used_columns": None}
    if model == "Base":
        pred = _array(base_val, "base_val").copy()
        pipeline, info = None, build_pipeline(scheme, X_train, groups_train)[1]
        out.update(pred=pred, t_pred=pred.copy(), **info)
        if extras:
            train_pred = _array(base_train, "base_train").copy()
            out.update(train_pred=train_pred, train_mae=float(np.mean(np.abs(y_train - train_pred))))
    else:
        t_train = to_target(y_train, base_train, mode)
        pipeline, info = build_pipeline(scheme, X_train, groups_train)
        counter = count_warnings(ConvergenceWarning) if model == "GP" else nullcontext({"n": 0})
        with counter as counted:
            pipeline.fit(X_train[list(scheme["columns"])], t_train)
        t_pred, t_std = _predict_t(pipeline, scheme, X_val, return_std=model == "GP")
        out.update(
            pred=from_target(t_pred, base_val, mode), t_pred=np.asarray(t_pred, dtype=float),
            t_std=None if t_std is None else np.asarray(t_std, dtype=float), n_warnings=int(counted["n"]), **info,
        )
        if extras:
            t_fit, _ = _predict_t(pipeline, scheme, X_train)
            train_pred = from_target(t_fit, base_train, mode)
            out.update(train_pred=train_pred, train_mae=float(np.mean(np.abs(y_train - train_pred))))
            if model in TREE_MODELS:
                out["used_columns"] = used_input_columns(pipeline, scheme)
    if keep_pipeline:
        out["pipeline"] = pipeline
    return out


def oof_predict(
    scheme: Mapping,
    X: pd.DataFrame,
    y: Any,
    base: Any,
    groups: Any,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    extras: bool = False,
    keep_pipelines: bool = False,
) -> dict:
    """Out-of-fold predictions of `scheme` over `folds` (positions into X; the validation parts
    must partition the rows). Returns oof (units of y), t_oof / t_std_oof (GP), per-fold
    fold_mae / fold_rmse / fold_r2 (None if undefined) / fold_n, fold_info and, with
    `keep_pipelines`, the fitted pipeline of every fold."""
    y = _array(y, "y")
    groups = np.asarray(groups)
    base = None if base is None else _array(base, "base")
    n = len(y)
    if len(X) != n or len(groups) != n or (base is not None and len(base) != n):
        raise ValueError("X, y, base and groups differ in length")
    seen = np.zeros(n, dtype=np.int64)
    for _, val in folds:
        seen[val] += 1
    if not (seen == 1).all():
        raise ValueError("validation folds must cover every row exactly once")
    oof = np.full(n, np.nan)
    t_oof = np.full(n, np.nan)
    t_std = np.full(n, np.nan) if scheme["model"] == "GP" else None
    out = {"fold_mae": [], "fold_rmse": [], "fold_r2": [], "fold_n": [], "fold_info": [], "pipelines": [] if keep_pipelines else None}
    for train, val in folds:
        res = fit_predict(
            scheme, X.iloc[train], y[train], None if base is None else base[train], groups[train],
            X.iloc[val], None if base is None else base[val], extras=extras, keep_pipeline=keep_pipelines,
        )
        oof[val] = res["pred"]
        t_oof[val] = res["t_pred"]
        if t_std is not None:
            t_std[val] = res["t_std"]
        metrics = regression_metrics(y[val], res["pred"])
        out["fold_mae"].append(metrics["mae"])
        out["fold_rmse"].append(metrics["rmse"])
        out["fold_r2"].append(metrics["r2"])
        out["fold_n"].append(metrics["n"])
        out["fold_info"].append({
            "kept_columns": res["kept_columns"], "dropped_columns": res["dropped_columns"],
            "monotone_active": res["monotone_active"], "monotone_inactive": res["monotone_inactive"],
            "n_warnings": res["n_warnings"], "train_mae": res.get("train_mae"), "used_columns": res["used_columns"],
        })
        if keep_pipelines:
            out["pipelines"].append(res["pipeline"])
    out.update(oof=oof, t_oof=t_oof, t_std_oof=t_std)
    return out


def predict_saved(scheme: Mapping, pipeline: Pipeline | None, X: pd.DataFrame, base: Any = None) -> np.ndarray:
    """Prediction of a saved scheme in units of y: Base control -> base_y; otherwise the
    pipeline's output inverted by scheme["mode"]."""
    _require_base(scheme, base)
    if scheme["model"] == "Base":
        return _array(base, "base").copy()
    t, _ = _predict_t(pipeline, scheme, X)
    return from_target(t, base, scheme["mode"])


def predict_saved_std(scheme: Mapping, pipeline: Pipeline | None, X: pd.DataFrame,
                      base: Any = None) -> tuple[np.ndarray, np.ndarray | None]:
    """predict_saved and, for GP, the predictive SD in units of y (direct / delta: sigma_t;
    ratio: sigma_y ~ y_hat * sigma_t). The SD is None for other models."""
    pred = predict_saved(scheme, pipeline, X, base)
    if scheme["model"] != "GP":
        return pred, None
    _, t_std = _predict_t(pipeline, scheme, X, return_std=True)
    t_std = np.asarray(t_std, dtype=float)
    return pred, t_std if scheme["mode"] in ("direct", "delta") else pred * t_std


# ----------------------------------------------------- standard classes


def _is_standard(obj: Any) -> bool:
    module = type(obj).__module__
    return any(module == m or module.startswith(f"{m}.") for m in STANDARD_MODULES)


def nonstandard_components(obj: Any, path: str = "pipeline") -> list[str]:
    """Parts of a model that are not standard scikit-learn / LightGBM objects:
    classes from other modules, functions or lambdas, FunctionTransformer with a function, or
    ColumnTransformer column lists that are not plain strings. Empty when the model is clean."""
    problems: list[str] = []
    _visit(obj, path, problems)
    return problems


def _visit(obj: Any, path: str, problems: list[str]) -> None:
    if obj is None or isinstance(obj, (str, bool, int, float, np.number)):
        return
    if isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _visit(item, f"{path}[{i}]", problems)
        return
    if isinstance(obj, Mapping):
        for key, item in obj.items():
            _visit(item, f"{path}.{key}", problems)
        return
    if isinstance(obj, np.ndarray):
        if obj.dtype == object:
            for i, item in enumerate(obj.ravel().tolist()):
                _visit(item, f"{path}[{i}]", problems)
        return
    if isinstance(obj, type):
        if not issubclass(obj, (np.generic, bool, int, float, str)):   # e.g. OneHotEncoder(dtype=np.float64)
            problems.append(f"{path}: class {obj.__module__}.{obj.__qualname__} inside the model")
        return
    if callable(obj) and not hasattr(obj, "get_params"):
        problems.append(f"{path}: callable {getattr(obj, '__qualname__', repr(obj))} inside the model")
        return
    if not _is_standard(obj):
        problems.append(f"{path}: {type(obj).__module__}.{type(obj).__qualname__} is not a scikit-learn or LightGBM class")
        return
    if isinstance(obj, Pipeline):
        for name, step in obj.steps:
            if isinstance(step, str):
                if step != "passthrough":
                    problems.append(f"{path}.{name}: unexpected step {step!r}")
            else:
                _visit(step, f"{path}.{name}", problems)
    elif isinstance(obj, ColumnTransformer):
        for name, transformer, columns in getattr(obj, "transformers_", obj.transformers):
            if isinstance(transformer, str):
                if transformer not in TRANSFORMER_STRINGS:
                    problems.append(f"{path}.{name}: unexpected transformer {transformer!r}")
            else:
                _visit(transformer, f"{path}.{name}", problems)
            if not (isinstance(columns, list) and all(type(c) is str for c in columns)):
                problems.append(f"{path}.{name}: column list must be plain strings, got {columns!r}")
    elif isinstance(obj, FunctionTransformer):
        if obj.func is not None or obj.inverse_func is not None:
            problems.append(f"{path}: FunctionTransformer with a function")
    if hasattr(obj, "get_params"):
        for key, value in obj.get_params(deep=False).items():
            if key in ("steps", "transformers"):
                continue
            _visit(value, f"{path}.{key}", problems)
    fitted_kernel = getattr(obj, "kernel_", None)
    if fitted_kernel is not None:
        _visit(fitted_kernel, f"{path}.kernel_", problems)
