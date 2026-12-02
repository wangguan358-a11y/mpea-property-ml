"""Features, feature versions, element classes and input coverage.

`prepare` and `predict` use the same functions. Features depend only on composition, the
element dictionary, processing and test conditions; targets are never used.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from .descriptors import compute_descriptors, homologous_temperature
from .tasks import condition_inputs

ELEMENT_PREFIX = "x_"
CATEGORY_PREFIX = "xcat_"
HOMOLOGOUS = "d_homologous_t"
BASE_COLUMN = "base_y"
PHYSICS_BASE_DESCRIPTOR = "d_e_rom"
CATEGORICAL_INPUTS = ("processing", "test_type")
FEATURE_VERSIONS = ("original", "grouped", "engineered")  # in order of complexity
ELEMENT_CLASSES = ("testable", "untestable", "unlearned")
COVERAGE_FLAGS = ("unseen_element", "untested_element", "unseen_condition", "fraction_out_of_range")
COVERAGE_STATES = ("In-domain", "Partial extrapolation", "Strong extrapolation")
FRACTION_TOL = 1e-9  # same compositions written differently give fractions equal to ~1 ulp


def is_composition_column(name: str) -> bool:
    """Columns where 0 means 'not used': x_<El> and xcat_<category> (descriptors are not)."""
    return name.startswith(ELEMENT_PREFIX) or name.startswith(CATEGORY_PREFIX)


# ------------------------------------------------------------ features


def feature_inputs(task: Mapping, cfg: Mapping, element_dict: pd.DataFrame) -> dict:
    """What build_features computes for a task (stored in feature_spec, reused by predict)."""
    descriptors = list(cfg["descriptors"])
    if task["base"] == "physics_rom_e":
        descriptors = [d for d in descriptors if d != PHYSICS_BASE_DESCRIPTOR]  # it is base_y
    return {
        "elements": sorted(element_dict["element"]),
        "categories": list(cfg["elements"]["categories"]),
        "descriptors": descriptors,
        "condition_inputs": condition_inputs(task),
        "base": task["base"],
    }


def fraction_matrix(record_elements: pd.DataFrame, record_ids: Sequence[str], elements: Sequence[str]) -> pd.DataFrame:
    """Atomic fractions, one row per record_id and one column per element (0 when absent)."""
    rows = record_elements.loc[record_elements["record_id"].isin(set(record_ids))]
    if rows.empty:
        return pd.DataFrame(0.0, index=list(record_ids), columns=list(elements))
    wide = rows.pivot(index="record_id", columns="element", values="fraction")
    return wide.reindex(index=list(record_ids), columns=list(elements)).fillna(0.0).astype("float64")


def _category_matrix(record_elements, record_ids, element_dict, categories) -> pd.DataFrame:
    category = element_dict.set_index("element")["category"]
    rows = record_elements.loc[record_elements["record_id"].isin(set(record_ids))]
    rows = rows.assign(category=rows["element"].map(category))
    if rows["category"].isna().any():
        absent = sorted(rows.loc[rows["category"].isna(), "element"].unique())
        raise ValueError(f"element(s) missing from the element dictionary: {', '.join(absent)}")
    if rows.empty:
        return pd.DataFrame(0.0, index=list(record_ids), columns=list(categories))
    sums = rows.pivot_table(index="record_id", columns="category", values="fraction", aggfunc="sum")
    return sums.reindex(index=list(record_ids), columns=list(categories)).fillna(0.0).astype("float64")


def build_features(
    frame: pd.DataFrame, record_elements: pd.DataFrame, element_dict: pd.DataFrame, inputs: Mapping
) -> pd.DataFrame:
    """All candidate feature columns, one row per row of `frame` (same order).

    `frame`: record_id, processing, the condition inputs and, for reference_rt, base_y.
    `inputs`: feature_inputs(...) or a saved feature_spec. Columns, in this order:
    x_<El> for inputs["elements"]; xcat_<category> over all elements of the record;
    descriptors; d_homologous_t (temperature input only); processing; condition inputs; base_y.
    """
    ids = frame["record_id"].tolist()
    if len(set(ids)) != len(ids):
        raise ValueError("record_id must be unique")
    conditions = list(inputs["condition_inputs"])
    homologous = "test_temperature" in conditions
    physics = inputs["base"] == "physics_rom_e"
    names = list(inputs["descriptors"])
    needed = list(dict.fromkeys([*names, *(["d_tm"] if homologous else []),
                                 *([PHYSICS_BASE_DESCRIPTOR] if physics else [])]))

    rows = record_elements.loc[record_elements["record_id"].isin(set(ids))]
    without = sorted(set(ids) - set(rows["record_id"]))
    if without:
        raise ValueError(f"records without composition: {without[:5]}")
    fractions = fraction_matrix(rows, ids, inputs["elements"])
    categories = _category_matrix(rows, ids, element_dict, inputs["categories"])
    if ids:
        descriptors = compute_descriptors(rows, element_dict, needed).set_index("record_id").reindex(ids)
    else:
        descriptors = pd.DataFrame(columns=needed, index=pd.Index([], name="record_id"), dtype="float64")

    out = {"record_id": frame["record_id"].to_numpy()}
    out |= {f"{ELEMENT_PREFIX}{el}": fractions[el].to_numpy() for el in fractions.columns}
    out |= {f"{CATEGORY_PREFIX}{c}": categories[c].to_numpy() for c in categories.columns}
    out |= {name: descriptors[name].to_numpy(dtype="float64") for name in names}
    if homologous:
        out[HOMOLOGOUS] = homologous_temperature(frame["test_temperature"], descriptors["d_tm"]).to_numpy()
    out["processing"] = frame["processing"].to_numpy()
    for column in conditions:
        out[column] = frame[column].to_numpy()
    if physics:
        out[BASE_COLUMN] = descriptors[PHYSICS_BASE_DESCRIPTOR].to_numpy(dtype="float64")
    elif inputs["base"] == "reference_rt":
        out[BASE_COLUMN] = frame[BASE_COLUMN].to_numpy(dtype="float64")
    features = pd.DataFrame(out, index=frame.index)
    for column in ("processing", "test_type"):
        if column in features:
            features[column] = features[column].astype(object).where(features[column].notna(), None)
    return features


def select_feature_columns(features: pd.DataFrame, reference: pd.Series, inputs: Mapping) -> dict:
    """feature_spec: the columns that vary on the reference rows (the development side).

    Columns that are constant or all missing there are dropped.
    """
    rows = features.loc[reference.to_numpy(dtype=bool)]
    constant, all_missing, kept = [], [], []
    for column in features.columns.drop("record_id"):
        values = rows[column]
        if values.isna().all():
            all_missing.append(column)
        elif values.nunique(dropna=True) <= 1:
            constant.append(column)
        else:
            kept.append(column)
    return {
        **{k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in inputs.items()},
        "element_columns": [c for c in kept if c.startswith(ELEMENT_PREFIX)],
        "category_columns": [c for c in kept if c.startswith(CATEGORY_PREFIX)],
        "descriptor_columns": [c for c in kept if c.startswith("d_")],
        "categorical_columns": [c for c in kept if c in CATEGORICAL_INPUTS],
        "numeric_condition_columns": [c for c in kept if c == "test_temperature"],
        "base_column": BASE_COLUMN if BASE_COLUMN in kept else None,
        "dropped_constant": constant,
        "dropped_all_missing": all_missing,
    }


def input_columns(feature_spec: Mapping) -> list[str]:
    """Every kept input column, in build_features order (the union of all versions)."""
    return [
        *feature_spec["element_columns"], *feature_spec["category_columns"], *feature_spec["descriptor_columns"],
        *_condition_tail(feature_spec),
    ]


def _condition_tail(feature_spec: Mapping) -> list[str]:
    conditions = [*feature_spec["categorical_columns"], *feature_spec["numeric_condition_columns"]]
    ordered = [c for c in ("processing", "test_type", "test_temperature") if c in conditions]
    return ordered + ([feature_spec["base_column"]] if feature_spec["base_column"] else [])


def feature_groups(feature_spec: Mapping) -> dict[str, list[str]]:
    """Input columns of each available feature version.

    original: x_* + conditions (+ base_y), always; grouped: xcat_* + d_* + conditions (+ base_y),
    always; engineered: original + xcat_* + d_*, only when a descriptor varies on the dev side.
    """
    tail = _condition_tail(feature_spec)
    elements, categories = feature_spec["element_columns"], feature_spec["category_columns"]
    descriptors = feature_spec["descriptor_columns"]
    groups = {
        "original": [*elements, *tail],
        "grouped": [*categories, *descriptors, *tail],
    }
    if descriptors:
        groups["engineered"] = [*elements, *categories, *descriptors, *tail]
    return {v: groups[v] for v in FEATURE_VERSIONS if v in groups}


# ------------------------------------------------------ rare elements


def composition_group_counts(X: pd.DataFrame, groups: Sequence[int] | pd.Series) -> pd.Series:
    """Per composition column of X: number of distinct groups with a non-zero value."""
    columns = [c for c in X.columns if is_composition_column(c)]
    used = X[columns].to_numpy(dtype=float) != 0
    group_ids = np.asarray(groups)
    counts = {c: len(np.unique(group_ids[used[:, i]])) for i, c in enumerate(columns)}
    return pd.Series(counts, dtype="int64")


def frequent_composition_columns(X: pd.DataFrame, groups: Sequence[int] | pd.Series, min_groups: int) -> list[str]:
    """Composition columns used by at least `min_groups` distinct groups of the given rows.

    Pass only the training fold (X_train, groups_train): validation rows and targets are not seen.
    """
    counts = composition_group_counts(X, groups)
    return [c for c in counts.index if counts[c] >= min_groups]


def _classify(counts: pd.Series, min_groups: int) -> dict:
    present = counts[counts > 0]
    return {
        "group_counts": {k: int(v) for k, v in present.items()},
        "testable": sorted(k for k, v in present.items() if v >= min_groups + 1),
        "untestable": sorted(k for k, v in present.items() if v == min_groups),
        "unlearned": sorted(k for k, v in present.items() if v < min_groups),
    }


def element_classes(composition: pd.DataFrame, groups: Sequence[int] | pd.Series, min_groups: int) -> dict:
    """Testable / untestable / unlearned elements and categories of the development side.

    `composition` holds the full x_<El> and xcat_<category> columns of the development records
    (before dropping constant columns). With m groups using an element: m >= min_groups + 1
    testable, m == min_groups untestable (kept but never validated), m < min_groups unlearned.
    Elements absent from the development side are left to the unseen_element coverage flag.
    """
    counts = composition_group_counts(composition, groups)
    elements = counts[[c for c in counts.index if c.startswith(ELEMENT_PREFIX)]]
    categories = counts[[c for c in counts.index if c.startswith(CATEGORY_PREFIX)]]
    elements.index = [c.removeprefix(ELEMENT_PREFIX) for c in elements.index]
    categories.index = [c.removeprefix(CATEGORY_PREFIX) for c in categories.index]
    return {"min_element_groups": int(min_groups), **_classify(elements, min_groups),
            "categories": _classify(categories, min_groups)}


# ------------------------------------------------------------ coverage


def make_coverage_reference(
    dev: pd.DataFrame, record_elements: pd.DataFrame, classes: Mapping, conditions: Sequence[str]
) -> dict:
    """Reference ranges from the development records, JSON-native.

    `dev` holds record_id, processing and the condition inputs of the development records.
    """
    rows = record_elements.loc[record_elements["record_id"].isin(set(dev["record_id"]))]
    ranges = rows.groupby("element")["fraction"].agg(["min", "max"]).sort_index()
    categorical = {"processing": sorted(dev["processing"].dropna().unique().tolist())}
    if "test_type" in conditions:
        categorical["test_type"] = sorted(dev["test_type"].dropna().unique().tolist())
    numeric = {}
    if "test_temperature" in conditions:
        temperature = dev["test_temperature"].dropna()
        numeric["test_temperature"] = [float(temperature.min()), float(temperature.max())] if len(temperature) else None
    return {
        "elements": ranges.index.tolist(),
        "fraction_range": {el: [float(lo), float(hi)] for el, lo, hi in ranges.itertuples()},
        "untested_elements": sorted({*classes["untestable"], *classes["unlearned"]}),
        "categorical": categorical,
        "numeric": numeric,
    }


def coverage_label(n_flags: int, strong_min_flags: int) -> str:
    """In-domain (0 flags), Strong extrapolation (>= strong_min_flags), else Partial."""
    if n_flags == 0:
        return COVERAGE_STATES[0]
    return COVERAGE_STATES[2] if n_flags >= strong_min_flags else COVERAGE_STATES[1]


def coverage_details(fractions: Mapping[str, float], row: Mapping, reference: Mapping) -> dict[str, list[str]]:
    """What raises each coverage flag for one record (an empty list: the flag is not raised).

    `fractions`: element -> atomic fraction; `row`: processing and the condition inputs.
    unseen_element / untested_element list element symbols; unseen_condition and
    fraction_out_of_range list short English descriptions.
    """
    known = set(reference["elements"])
    untested = set(reference["untested_elements"])
    ranges = reference["fraction_range"]
    conditions = []
    for column, values in reference["categorical"].items():
        if row.get(column) not in values:
            conditions.append(f"{column} {row.get(column)!r} not on the development side ({', '.join(values)})")
    for column, bounds in reference["numeric"].items():
        value = row.get(column)
        if bounds is None:
            conditions.append(f"{column}: no development range")
        elif value is None or not np.isfinite(value):
            conditions.append(f"{column} missing")
        elif not bounds[0] <= value <= bounds[1]:
            conditions.append(f"{column} {value:g} outside the development range [{bounds[0]:g}, {bounds[1]:g}]")
    return {
        "unseen_element": sorted(set(fractions) - known),
        "untested_element": sorted(set(fractions) & untested),
        "unseen_condition": conditions,
        "fraction_out_of_range": [
            f"{el} {x:.4g} outside [{ranges[el][0]:.4g}, {ranges[el][1]:.4g}]"
            for el, x in sorted(fractions.items())
            if el in ranges and (x < ranges[el][0] - FRACTION_TOL or x > ranges[el][1] + FRACTION_TOL)
        ],
    }


def coverage_status(
    frame: pd.DataFrame,
    record_elements: pd.DataFrame,
    reference: Mapping,
    element_dict: pd.DataFrame,
    strong_min_flags: int,
    *,
    details: bool = False,
) -> pd.DataFrame:
    """unseen_elements, coverage_flags (';'-joined) and coverage_status per row of `frame`.

    A risk indicator, not a confidence level: element combinations and descriptor ranges are
    not checked. Every element must be in the element dictionary. With `details`, a
    `coverage_details` column holds the coverage_details(...) dict of each row.
    """
    dictionary = set(element_dict["element"])
    by_record = {r: g for r, g in record_elements.groupby("record_id", sort=False)}
    out = []
    for row in frame.to_dict("records"):
        composition = by_record.get(row["record_id"])
        if composition is None:
            raise ValueError(f"record {row['record_id']} has no composition")
        fractions = dict(zip(composition["element"], composition["fraction"], strict=True))
        absent = sorted(set(fractions) - dictionary)
        if absent:
            raise ValueError(f"{row['record_id']}: element(s) not in the element dictionary: {absent}")
        found = coverage_details(fractions, row, reference)
        raised = [f for f in COVERAGE_FLAGS if found[f]]
        out.append({
            "unseen_elements": ";".join(found["unseen_element"]) or None,
            "coverage_flags": ";".join(raised) or None,
            "coverage_status": coverage_label(len(raised), strong_min_flags),
            "coverage_details": found,
        })
    columns = ["unseen_elements", "coverage_flags", "coverage_status"] + (["coverage_details"] if details else [])
    return pd.DataFrame(out, index=frame.index, columns=columns)
