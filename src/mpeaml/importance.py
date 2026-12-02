"""Permutation importance and feature effects of the locked scheme. Descriptive only.

Permutation importance: each main-fold model saved by `train` (trained on that fold's training
groups only) predicts the validation records of the same fold; one input column, or one family
of columns shuffled together, is permuted among those records `n_repeats` times and the increase
of the MAE (in units of y) is the importance in that fold. The fold values are summarized as
mean ± SD over the folds. Columns that are correlated share their importance, so the family
importance is the primary reading and the single-column importance supports it.

Feature effects: for the top single columns, the locked final model (trained on the development
records) is probed on the development records: accumulated local effects (ALE) for numeric
columns and the partial dependence per level for categorical columns. Only the direction is
used (increasing / decreasing / non-monotonic).

Test records are never read, nothing is fitted, and nothing here feeds back into the selection,
the usability rule or any other decision. For delta / ratio modes the permuted column changes the
model input only; the inversion to units of y uses each record's own base value.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from .features import BASE_COLUMN, CATEGORY_PREFIX, ELEMENT_PREFIX, HOMOLOGOUS
from .models import CONTROL_MODELS, predict_saved

log = logging.getLogger("mpeaml.importance")

# Families of input columns shuffled together. Order = display order.
FAMILIES = ("x", "xcat", "d", "processing", "test_conditions", "base_y")
FAMILY_LABELS = {
    "x": "element fractions (x_*)", "xcat": "category fractions (xcat_*)", "d": "descriptors (d_*)",
    "processing": "processing", "test_conditions": "test conditions", "base_y": "base_y (reference value)",
}
TEST_CONDITION_COLUMNS = ("test_type", "test_temperature", HOMOLOGOUS)
MONOTONE_SHARE = 0.8          # |net change| >= this share of the total variation -> monotonic
# Element sets whose records are summarized together in the base-value gap (systems containing
# every element of the set), for the e_exp check.
ELEMENT_SETS = {"Hf-Nb-Ta-Ti-Zr": ("Hf", "Nb", "Ta", "Ti", "Zr")}

IMPORTANCE_COLUMNS = (
    "scheme_id", "kind", "name", "family", "rank", "mean", "sd", "min", "max", "mean_minus_sd", "positive",
    "n_folds", "n_columns", "unit", "direction",
)
FOLD_COLUMNS = ("scheme_id", "kind", "name", "fold", "n_val_records", "base_mae", "importance")
EFFECT_COLUMNS = ("scheme_id", "feature", "method", "x", "level", "effect", "n_records", "direction")
BASE_GAP_COLUMNS = ("system_key", "n_records", "n_groups", "mean_diff", "mean_ratio", "share_below_base")

# Notes that go with every table and report section. Results recorded before these
# notes were English hold Japanese texts; reports look the text up by key (LIMITATION_TEXT).
LIMITATIONS = (
    ("not_causal", "Permutation importance and effect directions are associations in the model's predictions, not "
                   "causal effects."),
    ("shared_importance", "Correlated columns (x_Al, xcat_sp_metal, d_vec, d_delta and others) share importance. A "
                          "low-ranked single column may still matter, so families are read first and single columns "
                          "support them."),
    ("closed_composition", "When ALE moves one composition column, the other composition columns are not "
                           "renormalized and the descriptors (d_*) are not recomputed. Composition is closed data "
                           "(fractions sum to 1), so this is not the effect of adding that element alone."),
    ("development_only", "Computed on development records only, without touching the test set; never used for "
                         "selection or the check."),
)
LIMITATION_TEXT = dict(LIMITATIONS)


def family_of(column: str) -> str | None:
    """Family of an input column (None for a column outside every family)."""
    if column == BASE_COLUMN:
        return "base_y"
    if column in TEST_CONDITION_COLUMNS:
        return "test_conditions"
    if column == "processing":
        return "processing"
    if column.startswith(CATEGORY_PREFIX):
        return "xcat"
    if column.startswith(ELEMENT_PREFIX):
        return "x"
    if column.startswith("d_"):
        return "d"
    return None


def families(columns: Sequence[str]) -> dict[str, list[str]]:
    """{family: columns} for the families present among `columns`, in FAMILIES order."""
    out: dict[str, list[str]] = {f: [] for f in FAMILIES}
    for column in columns:
        family = family_of(column)
        if family is not None:
            out[family].append(column)
    return {f: cols for f, cols in out.items() if cols}


def _mae(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y - pred)))


def _predict(scheme: Mapping, pipeline, frame: pd.DataFrame, base: np.ndarray | None) -> np.ndarray:
    return np.asarray(predict_saved(scheme, pipeline, frame, base), dtype=float)


def fold_permutation(scheme: Mapping, pipeline, X_val: pd.DataFrame, y_val: np.ndarray, base_val: np.ndarray | None,
                     units: Mapping[str, Sequence[str]], n_repeats: int, seed: Sequence[int]) -> tuple[float, dict]:
    """MAE increase of one fold model when each unit (a list of columns permuted with the same row
    order) is shuffled among the validation records, averaged over `n_repeats` permutations.
    `seed` is the fold's seed; unit j uses the generator seeded with [*seed, j]."""
    n = len(X_val)
    base_mae = _mae(y_val, _predict(scheme, pipeline, X_val, base_val))
    tiled = pd.concat([X_val] * n_repeats, ignore_index=True)
    y_tiled = np.tile(y_val, n_repeats)
    base_tiled = None if base_val is None else np.tile(base_val, n_repeats)
    out = {}
    for j, (name, columns) in enumerate(units.items()):
        rng = np.random.default_rng([*seed, j])
        order = np.concatenate([rng.permutation(n) + r * n for r in range(n_repeats)])
        frame = tiled.copy()
        for column in columns:
            frame[column] = tiled[column].to_numpy()[order]
        pred = _predict(scheme, pipeline, frame, base_tiled)
        errors = np.abs(y_tiled - pred).reshape(n_repeats, n).mean(axis=1)
        out[name] = float(errors.mean() - base_mae)
    return base_mae, out


def _summary(kind: str, values: Mapping[str, list[float]], scheme_id: str, unit: str,
             members: Mapping[str, Sequence[str]]) -> pd.DataFrame:
    rows = []
    for name, folds in values.items():
        v = np.asarray(folds, dtype=float)
        sd = float(np.std(v, ddof=1)) if len(v) >= 2 else float("nan")
        mean = float(v.mean())
        rows.append({
            "scheme_id": scheme_id, "kind": kind, "name": name,
            "family": name if kind == "family" else family_of(name), "mean": mean, "sd": sd,
            "min": float(v.min()), "max": float(v.max()), "mean_minus_sd": mean - sd if np.isfinite(sd) else float("nan"),
            "positive": bool(np.isfinite(sd) and mean - sd > 0), "n_folds": int(len(v)),
            "n_columns": len(members.get(name, [name])), "unit": unit, "direction": None,
        })
    frame = pd.DataFrame(rows, columns=[c for c in IMPORTANCE_COLUMNS if c != "rank"])
    frame = frame.sort_values(["mean", "name"], ascending=[False, True], kind="mergesort").reset_index(drop=True)
    frame.insert(4, "rank", np.arange(1, len(frame) + 1))
    return frame[list(IMPORTANCE_COLUMNS)]


def permutation_importance(entry: Mapping, dev: pd.DataFrame, has_base: bool, unit: str, n_repeats: int,
                           seed: int, label: str = "") -> dict:
    """Permutation importance of one scheme over the main folds (fold k model on the records with
    cv_fold == k), single columns and families. `dev` holds the development records only."""
    scheme = entry["scheme"]
    columns = list(scheme["columns"])
    groups = families(columns)
    folds = dev["cv_fold"].to_numpy(dtype=np.int64)
    y = dev["y"].to_numpy(dtype=float)
    base = dev[BASE_COLUMN].to_numpy(dtype=float) if has_base else None
    singles: dict[str, list[float]] = {c: [] for c in columns}
    grouped: dict[str, list[float]] = {f: [] for f in groups}
    fold_rows = []
    start = time.perf_counter()
    for k, pipeline in enumerate(entry["fold_pipelines"]):
        val = np.flatnonzero(folds == k)
        X_val = dev.iloc[val].reset_index(drop=True)
        base_val = None if base is None else base[val]
        units = {**{c: [c] for c in columns}, **{f"family:{f}": cols for f, cols in groups.items()}}
        base_mae, result = fold_permutation(scheme, pipeline, X_val, y[val], base_val, units, n_repeats, [seed, k])
        for name, value in result.items():
            kind, key = ("family", name.removeprefix("family:")) if name.startswith("family:") else ("feature", name)
            (grouped if kind == "family" else singles)[key].append(value)
            fold_rows.append({"scheme_id": entry["scheme_id"], "kind": kind, "name": key, "fold": k,
                              "n_val_records": int(len(val)), "base_mae": base_mae, "importance": value})
    log.info("permutation importance %s: %d columns, %d families, %d folds x %d repeats (%.1f s)", label,
             len(columns), len(groups), len(entry["fold_pipelines"]), n_repeats, time.perf_counter() - start)
    return {
        "features": _summary("feature", singles, entry["scheme_id"], unit, {}),
        "families": _summary("family", grouped, entry["scheme_id"], unit, groups),
        "folds": pd.DataFrame(fold_rows, columns=list(FOLD_COLUMNS)),
        "groups": groups,
    }


# ----------------------------------------------------------- feature effects


def direction_of(values: Sequence[float], share: float = MONOTONE_SHARE) -> str:
    """'increasing' / 'decreasing' when the net change is at least `share` of the total
    variation of the curve, 'flat' when the curve does not move, else 'non-monotonic'."""
    v = np.asarray(values, dtype=float)
    steps = np.diff(v)
    total = float(np.abs(steps).sum())
    if len(v) < 2 or total <= 1e-12 * max(1.0, float(np.abs(v).max())):
        return "flat"
    net = float(v[-1] - v[0])
    if abs(net) >= share * total:
        return "increasing" if net > 0 else "decreasing"
    return "non-monotonic"


def ale_curve(scheme: Mapping, pipeline, dev: pd.DataFrame, base: np.ndarray | None, column: str,
              max_bins: int) -> pd.DataFrame:
    """First-order ALE of one numeric column on the development records: quantile bins (ties
    merged), the mean prediction difference between each record's bin edges, accumulated and
    centred so that the record-weighted mean effect is 0. Returns the edges and the effects."""
    x = pd.to_numeric(dev[column], errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(x)                      # records without a value do not take part
    dev, x = dev.loc[finite].reset_index(drop=True), x[finite]
    base = None if base is None else base[finite]
    if not len(x):
        return pd.DataFrame({"x": [], "effect": [], "n_records": []})
    edges = np.unique(np.quantile(x, np.linspace(0.0, 1.0, max_bins + 1)))
    if len(edges) < 2:
        return pd.DataFrame({"x": edges, "effect": np.zeros(len(edges)), "n_records": [len(x)] * len(edges)})
    bins = np.clip(np.searchsorted(edges, x, side="left"), 1, len(edges) - 1)
    low, high = dev.copy(), dev.copy()
    low[column] = edges[bins - 1]
    high[column] = edges[bins]
    diff = _predict(scheme, pipeline, high, base) - _predict(scheme, pipeline, low, base)
    counts = np.bincount(bins, minlength=len(edges))[1:]
    mean_diff = np.bincount(bins, weights=diff, minlength=len(edges))[1:] / np.maximum(counts, 1)
    accumulated = np.concatenate([[0.0], np.cumsum(mean_diff)])
    centre = float(np.sum(counts * (accumulated[:-1] + accumulated[1:]) / 2.0) / counts.sum())
    return pd.DataFrame({"x": edges, "effect": accumulated - centre, "n_records": np.concatenate([[0], counts])})


def level_effects(scheme: Mapping, pipeline, dev: pd.DataFrame, base: np.ndarray | None, column: str) -> pd.DataFrame:
    """Partial dependence per level of a categorical column on the development records (every
    record set to the level), centred on the record-weighted mean over the observed levels."""
    counts = dev[column].astype(object).where(dev[column].notna(), None).value_counts(dropna=True)
    rows = []
    for level, n in counts.items():
        frame = dev.copy()
        frame[column] = level
        rows.append({"level": str(level), "pd": float(_predict(scheme, pipeline, frame, base).mean()), "n_records": int(n)})
    table = pd.DataFrame(rows, columns=["level", "pd", "n_records"])
    if table.empty:
        return table.assign(effect=[])
    centre = float(np.average(table["pd"], weights=table["n_records"]))
    return table.assign(effect=table["pd"] - centre).sort_values("effect", ascending=False, kind="mergesort")


def feature_effects(scheme: Mapping, scheme_id: str, pipeline, dev: pd.DataFrame, has_base: bool,
                    columns: Sequence[str], max_bins: int) -> pd.DataFrame:
    """Effects of the given columns: ALE for numeric columns, level partial dependence for
    categorical ones (direction 'categorical')."""
    base = dev[BASE_COLUMN].to_numpy(dtype=float) if has_base else None
    parts = []
    for column in columns:
        if column in scheme["categorical"]:
            table = level_effects(scheme, pipeline, dev, base, column)
            parts.append(pd.DataFrame({
                "scheme_id": scheme_id, "feature": column, "method": "level_pd", "x": np.nan, "level": table["level"],
                "effect": table["effect"], "n_records": table["n_records"], "direction": "categorical",
            }))
        else:
            curve = ale_curve(scheme, pipeline, dev, base, column, max_bins)
            parts.append(pd.DataFrame({
                "scheme_id": scheme_id, "feature": column, "method": "ale", "x": curve["x"], "level": None,
                "effect": curve["effect"], "n_records": curve["n_records"], "direction": direction_of(curve["effect"]),
            }))
    if not parts:
        return pd.DataFrame(columns=list(EFFECT_COLUMNS))
    return pd.concat(parts, ignore_index=True)[list(EFFECT_COLUMNS)]


def base_gap(dev: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Measured value against the base value on the development records (tasks with a base):
    overall and per alloy system, the mean of y - base_y, the mean of y / base_y and the share of
    records below their base. Descriptive; it is what delta / ratio modes model."""
    y, b = dev["y"].to_numpy(dtype=float), dev[BASE_COLUMN].to_numpy(dtype=float)
    frame = pd.DataFrame({"system_key": dev["system_key"].astype(str), "group_id": dev["group_id"],
                          "diff": y - b, "ratio": np.where(b > 0, y / np.where(b > 0, b, 1.0), np.nan), "below": y < b})
    table = frame.groupby("system_key", sort=False).agg(
        n_records=("diff", "size"), n_groups=("group_id", "nunique"), mean_diff=("diff", "mean"),
        mean_ratio=("ratio", "mean"), share_below_base=("below", "mean")).reset_index()
    table = table.sort_values(["n_records", "system_key"], ascending=[False, True], kind="mergesort").reset_index(drop=True)
    overall = {"n_records": int(len(frame)), "mean_diff": float(frame["diff"].mean()),
               "median_diff": float(frame["diff"].median()), "mean_ratio": float(np.nanmean(frame["ratio"])),
               "share_below_base": float(frame["below"].mean()), "element_sets": {}}
    for name, elements in ELEMENT_SETS.items():
        inside = frame["system_key"].map(lambda s: set(elements) <= set(s.split("-")))
        part = frame.loc[inside]
        if len(part):
            overall["element_sets"][name] = {
                "system_key": name, "n_records": int(len(part)), "n_groups": int(part["group_id"].nunique()),
                "mean_diff": float(part["diff"].mean()), "share_below_base": float(part["below"].mean())}
    return table[list(BASE_GAP_COLUMNS)], overall


# ------------------------------------------------------------------- task


def _records(frame: pd.DataFrame, columns: Sequence[str]) -> list[dict]:
    out = []
    for row in frame[list(columns)].to_dict("records"):
        out.append({k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in row.items()})
    return out


def empty_result(status: str, scheme_id: str | None, note: str) -> dict:
    return {
        "status": status, "note": note, "scheme_id": scheme_id,
        "table": pd.DataFrame(columns=list(IMPORTANCE_COLUMNS)), "folds": pd.DataFrame(columns=list(FOLD_COLUMNS)),
        "effects": pd.DataFrame(columns=list(EFFECT_COLUMNS)), "base_gap": pd.DataFrame(columns=list(BASE_GAP_COLUMNS)),
        "summary": {"status": status, "note": note, "scheme_id": scheme_id,
                    "limitations": [{"key": k, "text": t} for k, t in LIMITATIONS]},
    }


def task_importance(task, settings: Mapping) -> dict:
    """Permutation importance (single columns and families), effects of the top columns and the
    base-value gap of one task's locked scheme. `task` is the EvalTask of evaluate;
    `settings` is cfg["evaluation"]["importance"]. Development records only."""
    selection = task.selection
    scheme, scheme_id = selection["scheme"], selection["scheme_id"]
    if scheme["model"] in CONTROL_MODELS:
        return empty_result("locked_is_control", scheme_id,
                            "the locked scheme is a control: there is no model whose inputs could be permuted")
    n_repeats, top_n, max_bins = int(settings["n_repeats"]), int(settings["top_n"]), int(settings["ale_bins"])
    seed = int(scheme["random_state"])
    dev = task.dev.reset_index(drop=True)
    perm = permutation_importance(task.fold_models[scheme_id], dev, task.has_base, task.info["unit"], n_repeats, seed,
                                  f"{task.task_id} {scheme_id}")
    features = perm["features"]
    top = features["name"].head(top_n).tolist()
    effects = feature_effects(scheme, scheme_id, task.final_model["pipeline"], dev, task.has_base, top, max_bins)
    directions = effects.drop_duplicates("feature").set_index("feature")["direction"].to_dict()
    features["direction"] = [directions.get(name) for name in features["name"]]
    table = pd.concat([perm["families"], features], ignore_index=True)[list(IMPORTANCE_COLUMNS)]
    gap_table, gap = (base_gap(dev) if task.has_base else (pd.DataFrame(columns=list(BASE_GAP_COLUMNS)), None))
    summary_columns = ("name", "rank", "mean", "sd", "mean_minus_sd", "positive", "direction")
    summary = {
        "status": "done", "note": None, "scheme_id": scheme_id, "metric": "MAE", "unit": task.info["unit"],
        "n_repeats": n_repeats, "n_folds": len(task.fold_models[scheme_id]["fold_pipelines"]), "top_n": top_n,
        "ale_bins": max_bins, "monotone_share": MONOTONE_SHARE, "seed": seed,
        "records": "development records only; fold k model on the validation records of main fold k; "
                   "effects: final model on all development records; test records are not used",
        "family_columns": perm["groups"],
        "families": _records(perm["families"], summary_columns),
        "top_features": _records(features.head(top_n), summary_columns),
        "base_gap": gap,
        "limitations": [{"key": k, "text": t} for k, t in LIMITATIONS],
    }
    return {"status": "done", "note": None, "scheme_id": scheme_id, "table": table, "folds": perm["folds"],
            "effects": effects, "base_gap": gap_table, "summary": summary}
