"""Out-of-fold SHAP of the locked scheme and the tree comparison schemes.

Each main fold's model (trained on that fold's training groups only, saved by `train`)
explains the validation records of the same fold, so every development record gets SHAP
values from a model that never saw its group. Test records are never touched and nothing is
refitted. SHAP is computed on the preprocessed columns and summed back to the input columns:
one-hot columns are added up, and a column dropped in a fold (rare-column rule) is 0 there.

SHAP describes associations in the model's predictions, not independent causal effects;
see LIMITATIONS for the notes that go with every table and report.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager

import numpy as np
import pandas as pd

from .features import BASE_COLUMN, CATEGORY_PREFIX, ELEMENT_PREFIX, is_composition_column
from .models import CONTROL_MODELS, output_sources

log = logging.getLogger("mpeaml.interpret")

EXPLAINERS = {
    "RF": "TreeExplainer", "ExtraTrees": "TreeExplainer", "LightGBM": "TreeExplainer",
    "LinearRegression": "LinearExplainer", "Ridge": "LinearExplainer", "GP": "KernelExplainer",
}
TREE_COMPARISON = ("RF", "ExtraTrees", "LightGBM")
TOP_GLOBAL, TOP_AGREEMENT = 10, 5
ADDITIVITY_RTOL = 1e-6

# Notes on reading SHAP, recorded with the results.
LIMITATIONS = (
    ("not_causal", "SHAP describes associations in the model's predictions, not independent causal effects."),
    ("closed_composition", "Composition is closed data (element fractions sum to 1): raising one fraction always "
                           "lowers others, so the SHAP of one element is not the effect of adding that element alone."),
    ("base_y_level", "The SHAP of base_y is usually large. It reflects the level of the room-temperature strength or "
                     "the rule of mixtures, not an extra effect of composition or temperature."),
    ("untested_elements", "SHAP of untestable or unlearned elements is unreliable or 0 and is flagged in the "
                          "caution column of the tables."),
    ("pooled_systems", "All alloy systems are modeled together, so the SHAP of an element found in one family only "
                       "may partly reflect the difference between families; the SHAP of test_type may too."),
    ("learned_quantity", "SHAP explains the quantity t the model learns: the property's unit for direct, the "
                         "difference from the reference value (same unit) for delta, and the log ratio for ratio, "
                         "where exp(φ) − 1 is roughly the relative change."),
)

GLOBAL_COLUMNS = (
    "scheme_id", "roles", "model", "mode", "feature_version", "shap_unit", "feature", "rank", "top10",
    "mean_abs_shap", "mean_shap", "fold_mean_abs_sd", "fold_mean_abs_min", "fold_mean_abs_max", "n_folds",
    "n_folds_dropped", "direction", "value_shap_corr", "n_dev_groups_using", "element_class", "n_tree_top5",
    "tree_direction_agree", "caution",
)
VALUE_COLUMNS = ("scheme_id", "record_id", "group_id", "cv_fold", "feature", "feature_value", "feature_category", "shap_value")
AGREEMENT_COLUMNS = (
    "pair", "model_a", "model_b", "scheme_a", "scheme_b", "n_common_features", "top5_overlap",
    "spearman_rank_corr", "top5_a", "top5_b",
)


def shap_unit(mode: str, unit: str) -> str:
    """Unit of the explained quantity t."""
    if mode == "ratio":
        return "log ratio (exp(phi) - 1 ~ relative change)"
    if mode == "delta":
        return f"{unit} (difference from base_y)"
    return unit


@contextmanager
def numpy_seed(seed: int) -> Iterator[None]:
    """Seed numpy's global generator for KernelExplainer's sampling, then restore its state."""
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


def to_inputs(values: np.ndarray, sources: Sequence[tuple[str, str, bool]], columns: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    """SHAP of preprocessed columns summed to the input columns (one-hot columns added up).
    Input columns without an output column in this fold get 0; they are returned as dropped."""
    index = {c: j for j, c in enumerate(columns)}
    out = np.zeros((values.shape[0], len(columns)), dtype=float)
    present = set()
    for i, (_, source, _) in enumerate(sources):
        out[:, index[source]] += values[:, i]
        present.add(source)
    return out, [c for c in columns if c not in present]


def explain_fold(pipeline, scheme: Mapping, X_train: pd.DataFrame, X_val: pd.DataFrame, n_background: int,
                 seed: int) -> dict:
    """SHAP of one fold model on its validation rows, on the preprocessed columns.

    Trees: TreeExplainer (tree_path_dependent); Linear / Ridge: LinearExplainer with the fold's
    training rows as background; GP: KernelExplainer with the training rows compressed by
    shap.kmeans to at most n_background points. Background and explained rows both go through
    the fold's own preprocessing.
    """
    import shap

    columns = list(scheme["columns"])
    prep, model = pipeline.named_steps["prep"], pipeline.named_steps["model"]
    xt_val = np.asarray(prep.transform(X_val[columns]), dtype=float)
    t = np.asarray(model.predict(xt_val), dtype=float)
    kind = EXPLAINERS[scheme["model"]]
    background = None
    if kind == "TreeExplainer":
        explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
        values = explainer.shap_values(xt_val, check_additivity=False)
    else:
        xt_train = np.asarray(prep.transform(X_train[columns]), dtype=float)
        if kind == "LinearExplainer":
            background = len(xt_train)
            explainer = shap.LinearExplainer(model, shap.maskers.Independent(xt_train, max_samples=len(xt_train)))
            values = explainer.shap_values(xt_val)
        else:
            background = min(int(n_background), len(xt_train))
            with numpy_seed(seed):
                explainer = shap.KernelExplainer(model.predict, shap.kmeans(xt_train, background))
                values = explainer.shap_values(xt_val, silent=True)
    values = np.asarray(values, dtype=float).reshape(len(xt_val), -1)
    expected = float(np.ravel(explainer.expected_value)[0])
    gap = values.sum(axis=1) + expected - t
    scale = max(1.0, float(np.max(np.abs(t)))) if len(t) else 1.0
    return {
        "values": values, "expected_value": expected, "t": t, "explainer": kind, "n_background": background,
        "sources": output_sources(prep, scheme["categorical"]),
        "additivity_max_abs_diff": float(np.max(np.abs(gap))) if len(gap) else 0.0,
        "additivity_ok": bool(np.all(np.abs(gap) <= ADDITIVITY_RTOL * scale)),
    }


def oof_shap(entry: Mapping, dev: pd.DataFrame, n_background: int, seed: int, label: str = "") -> dict:
    """Out-of-fold SHAP of one scheme over the main folds (fold k model explains the records
    with cv_fold == k). `dev` holds the development records only, with cv_fold."""
    scheme = entry["scheme"]
    if scheme["model"] in CONTROL_MODELS:
        raise ValueError("controls have no model to explain")
    columns = list(scheme["columns"])
    folds = dev["cv_fold"].to_numpy(dtype=np.int64)
    n_folds = len(entry["fold_pipelines"])
    values = np.full((len(dev), len(columns)), np.nan)
    fold_mean_abs = np.full((n_folds, len(columns)), np.nan)
    dropped = {c: 0 for c in columns}
    expected = np.full(len(dev), np.nan)
    additivity, gaps, explainer, background = [], [], None, []
    start = time.perf_counter()
    for k, pipeline in enumerate(entry["fold_pipelines"]):
        val, train = np.flatnonzero(folds == k), np.flatnonzero(folds != k)
        res = explain_fold(pipeline, scheme, dev.iloc[train], dev.iloc[val], n_background, seed + k)
        fold_values, missing = to_inputs(res["values"], res["sources"], columns)
        values[val] = fold_values
        fold_mean_abs[k] = np.abs(fold_values).mean(axis=0)
        expected[val] = res["expected_value"]
        for c in missing:
            dropped[c] += 1
        explainer = res["explainer"]
        background.append(res["n_background"])
        if explainer == "TreeExplainer":
            additivity.append(res["additivity_ok"])
            gaps.append(res["additivity_max_abs_diff"])
    if np.isnan(values).any():
        raise AssertionError(f"{label}: some development records got no out-of-fold SHAP values")
    log.info("SHAP %s: %s on %d records in %d folds (%.1f s)", label, explainer, len(dev), n_folds,
             time.perf_counter() - start)
    return {
        "scheme_id": entry["scheme_id"], "roles": list(entry["roles"]), "scheme": scheme, "columns": columns,
        "explainer": explainer, "n_background": background, "values": values, "expected_value": expected,
        "fold_mean_abs": fold_mean_abs, "dropped_folds": dropped, "n_folds": n_folds,
        "record_id": dev["record_id"].tolist(), "group_id": dev["group_id"].to_numpy(dtype=np.int64),
        "cv_fold": folds,
        "additivity": None if not additivity else {
            "checked": "tree models: sum(SHAP) + expected value = model output t, per record",
            "passed": bool(all(additivity)), "max_abs_diff": float(max(gaps)), "rtol": ADDITIVITY_RTOL,
        },
    }


def _direction(x: pd.Series, phi: np.ndarray) -> tuple[str | None, float | None]:
    """Sign of the correlation between a numeric input and its SHAP values."""
    values = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
    ok = ~np.isnan(values)
    if ok.sum() < 3 or np.std(values[ok]) == 0 or np.std(phi[ok]) == 0:
        return None, None
    corr = float(np.corrcoef(values[ok], phi[ok])[0, 1])
    return ("+" if corr > 0 else "-" if corr < 0 else "0"), corr


def _element_info(column: str, element_classes: Mapping | None) -> tuple[int | None, str | None]:
    """Development groups using a composition column and its class (testable / untestable / unlearned)."""
    if not element_classes or not is_composition_column(column):
        return None, None
    if column.startswith(ELEMENT_PREFIX):
        name, table = column.removeprefix(ELEMENT_PREFIX), element_classes
    else:
        name, table = column.removeprefix(CATEGORY_PREFIX), element_classes["categories"]
    for cls in ("testable", "untestable", "unlearned"):
        if name in table[cls]:
            return int(table["group_counts"].get(name, 0)), cls
    return int(table["group_counts"].get(name, 0)), None


def _caution(column: str, element_class: str | None, dropped: int) -> str | None:
    marks = []
    if element_class == "untestable":
        marks.append("untestable_element")
    elif element_class == "unlearned":
        marks.append("unlearned_element")
    if is_composition_column(column):
        marks.append("closed_composition")
    if column == BASE_COLUMN:
        marks.append("base_y_level")
    if column == "test_type":
        marks.append("may_reflect_alloy_system")
    if dropped:
        marks.append("dropped_in_some_folds")
    return ";".join(marks) or None


def global_table(result: Mapping, dev: pd.DataFrame, unit: str, element_classes: Mapping | None) -> pd.DataFrame:
    """Global importance of one scheme: mean |SHAP|, the spread of the per-fold mean |SHAP|,
    direction, element class and caution marks."""
    scheme, values, columns = result["scheme"], result["values"], result["columns"]
    mean_abs = np.abs(values).mean(axis=0)
    order = sorted(range(len(columns)), key=lambda j: (-mean_abs[j], j))
    rank = {j: r for r, j in enumerate(order, 1)}
    rows = []
    for j, column in enumerate(columns):
        per_fold = result["fold_mean_abs"][:, j]
        categorical = column in scheme["categorical"]
        direction, corr = (None, None) if categorical else _direction(dev[column], values[:, j])
        n_using, cls = _element_info(column, element_classes)
        rows.append({
            "scheme_id": result["scheme_id"], "roles": ";".join(result["roles"]), "model": scheme["model"],
            "mode": scheme["mode"], "feature_version": scheme["feature_version"],
            "shap_unit": shap_unit(scheme["mode"], unit), "feature": column, "rank": rank[j], "top10": rank[j] <= TOP_GLOBAL,
            "mean_abs_shap": float(mean_abs[j]), "mean_shap": float(values[:, j].mean()),
            "fold_mean_abs_sd": float(np.std(per_fold, ddof=1)) if len(per_fold) >= 2 else None,
            "fold_mean_abs_min": float(per_fold.min()), "fold_mean_abs_max": float(per_fold.max()),
            "n_folds": result["n_folds"], "n_folds_dropped": int(result["dropped_folds"][column]),
            "direction": direction, "value_shap_corr": corr, "n_dev_groups_using": n_using, "element_class": cls,
            "n_tree_top5": None, "tree_direction_agree": None,
            "caution": _caution(column, cls, result["dropped_folds"][column]),
        })
    return pd.DataFrame(rows, columns=list(GLOBAL_COLUMNS)).sort_values("rank", kind="mergesort").reset_index(drop=True)


def values_table(result: Mapping, dev: pd.DataFrame) -> pd.DataFrame:
    """Long table of one scheme's out-of-fold SHAP values (for beeswarm and dependence plots)."""
    scheme, columns, values = result["scheme"], result["columns"], result["values"]
    n = len(dev)
    parts = []
    for j, column in enumerate(columns):
        categorical = column in scheme["categorical"]
        parts.append(pd.DataFrame({
            "scheme_id": result["scheme_id"], "record_id": result["record_id"], "group_id": result["group_id"],
            "cv_fold": result["cv_fold"], "feature": column,
            "feature_value": np.full(n, np.nan) if categorical else pd.to_numeric(dev[column], errors="coerce").to_numpy(dtype=float),
            "feature_category": dev[column].astype(object).where(dev[column].notna(), None).to_numpy() if categorical else None,
            "shap_value": values[:, j],
        }))
    if not parts:
        return pd.DataFrame(columns=list(VALUE_COLUMNS))
    return pd.concat(parts, ignore_index=True)[list(VALUE_COLUMNS)]


def _ranks(values: Sequence[float]) -> np.ndarray:
    """Average ranks (1 = largest), as used by Spearman's correlation."""
    return pd.Series(values, dtype=float).rank(ascending=False, method="average").to_numpy()


def tree_shap_agreement(tables: Mapping[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict]:
    """Agreement of the tree comparison schemes (RF, ExtraTrees, LightGBM): top-5 overlap and
    the Spearman correlation of the mean |SHAP| ranks over their common input columns, per
    pair and for all three. Also, per feature, in how many top 5 it is and whether the
    directions agree."""
    names = [n for n in TREE_COMPARISON if n in tables]
    top = {n: tables[n].sort_values("rank").head(TOP_AGREEMENT)["feature"].tolist() for n in names}
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ta, tb = tables[a].set_index("feature"), tables[b].set_index("feature")
            common = [f for f in ta.index if f in tb.index]
            corr = None
            if len(common) >= 2:
                ra, rb = _ranks(ta.loc[common, "mean_abs_shap"]), _ranks(tb.loc[common, "mean_abs_shap"])
                if np.std(ra) > 0 and np.std(rb) > 0:
                    corr = float(np.corrcoef(ra, rb)[0, 1])
            rows.append({
                "pair": f"{a}~{b}", "model_a": a, "model_b": b, "scheme_a": tables[a]["scheme_id"].iloc[0],
                "scheme_b": tables[b]["scheme_id"].iloc[0], "n_common_features": len(common),
                "top5_overlap": len(set(top[a]) & set(top[b])), "spearman_rank_corr": corr,
                "top5_a": ";".join(top[a]), "top5_b": ";".join(top[b]),
            })
    shared = set.intersection(*(set(t) for t in top.values())) if top else set()
    if len(names) == len(TREE_COMPARISON):
        rows.append({"pair": "all", "model_a": None, "model_b": None, "scheme_a": None, "scheme_b": None,
                     "n_common_features": None, "top5_overlap": len(shared), "spearman_rank_corr": None,
                     "top5_a": ";".join(sorted(shared)), "top5_b": None})
    per_feature = {}
    features = sorted({f for t in tables.values() for f in t["feature"]})
    for feature in features:
        directions = [tables[n].set_index("feature").loc[feature, "direction"] for n in names
                      if feature in set(tables[n]["feature"])]
        signs = {d for d in directions if isinstance(d, str) and d in ("+", "-")}
        per_feature[feature] = {
            "n_tree_top5": sum(feature in top[n] for n in names),
            "tree_direction_agree": None if len([d for d in directions if isinstance(d, str)]) < 2 else len(signs) == 1,
        }
    return pd.DataFrame(rows, columns=list(AGREEMENT_COLUMNS)), per_feature


def task_shap(fold_models: Mapping, selection: Mapping, dev: pd.DataFrame, unit: str, element_classes: Mapping | None,
              cfg: Mapping) -> dict:
    """Out-of-fold SHAP of the locked scheme (skipped when it is a control) and of the RF,
    ExtraTrees and LightGBM comparison schemes, with the tree agreement."""
    n_background = int(cfg["evaluation"]["shap_kernel_background"])
    seed = int(selection["scheme"]["random_state"])
    locked_id = selection["scheme_id"]
    wanted = {} if selection["scheme"]["model"] in CONTROL_MODELS else {locked_id: "locked"}
    for name, comp in selection["comparison_schemes"].items():
        wanted.setdefault(comp["scheme_id"], name)
    results = {sid: oof_shap(fold_models[sid], dev, n_background, seed, f"{selection['task_id']} {sid}")
               for sid in wanted}
    globals_ = {sid: global_table(res, dev, unit, element_classes) for sid, res in results.items()}
    comparison = {name: globals_[comp["scheme_id"]] for name, comp in selection["comparison_schemes"].items()}
    agreement, per_feature = tree_shap_agreement(comparison)
    for sid, table in globals_.items():
        table["n_tree_top5"] = [per_feature.get(f, {}).get("n_tree_top5") for f in table["feature"]]
        table["tree_direction_agree"] = [per_feature.get(f, {}).get("tree_direction_agree") for f in table["feature"]]
    locked = results.get(locked_id) if locked_id in wanted else None
    status = "done" if locked is not None else "locked_is_control"
    return {
        "status": status,
        "note": None if locked is not None else
        "the locked scheme is a control: no SHAP for it; only the tree comparison schemes are explained",
        "locked_scheme_id": locked_id,
        "results": results,
        "global": pd.concat(list(globals_.values()), ignore_index=True) if globals_ else pd.DataFrame(columns=list(GLOBAL_COLUMNS)),
        "values": values_table(locked, dev) if locked is not None else pd.DataFrame(columns=list(VALUE_COLUMNS)),
        "agreement": agreement,
        "comparison_ids": {name: comp["scheme_id"] for name, comp in selection["comparison_schemes"].items()},
        "limitations": [{"key": k, "text": t} for k, t in LIMITATIONS],
        "explained_records": "development records only (out-of-fold on the main folds); test records are not used",
    }
