"""Task records: selection, duplicate merging, base values and eligibility.

Every task is built independently from the same normalized records, so a record excluded
from one task can still take part in another. Targets and compositions are never imputed.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Exclusion reasons in report order. Several can apply to one record.
EXCLUSION_REASONS = (
    "target_missing", "target_invalid", "condition_not_selected", "condition_missing",
    "processing_missing", "composition_invalid", "base_missing", "reference_missing", "reference_pending",
)
PRE_MERGE_REASONS = EXCLUSION_REASONS[:6]
BASE_REASONS = EXCLUSION_REASONS[6:]
# base_status values; the last three are exclusion reasons.
BASE_STATUSES = ("confirmed", "computed", "base_missing", "reference_missing", "reference_pending")
BASE_OK = ("confirmed", "computed")

CONDITION_ORDER = ("test_type", "test_temperature")
REFERENCE_COLUMNS = ("ref_within_key_sd", "same_input_multi")  # stored, never model inputs
BASE_COLUMNS = ("base_y", "base_status", "base_source", "reference_record_id", "n_reference_candidates")
CANDIDATE_COLUMNS = (
    "target_record_id", "reference_record_id", "doi", "comp_key", "processing", "test_type",
    "target_temperature", "reference_temperature", "target_y", "reference_y",
)
REFERENCE_PAIR_COLUMNS = ("task_id", *CANDIDATE_COLUMNS)
ELIGIBILITY_COLUMNS = ("record_id", "comp_key", "doi", "eligible", "exclusion_reasons", "merged_into")
NON_NEGATIVE_TARGETS = ("elongation",)  # 0 allowed, negative invalid


@dataclass(frozen=True)
class TaskRecords:
    """Records of one task after selection, cleaning and merging."""

    task_id: str
    task: dict
    eligibility: pd.DataFrame          # every record: eligible, exclusion_reasons, merged_into
    eligible: pd.DataFrame             # eligible records with y, base columns and REFERENCE_COLUMNS
    reference_pairs: pd.DataFrame | None
    base_info: dict | None
    summary: dict


# ------------------------------------------------------------- helpers


def record_number(record_ids: Sequence[str] | pd.Series) -> np.ndarray:
    """Numeric part of 'r00012' -> 12, for ordering independent of zero padding."""
    return np.array([int(str(r)[1:]) for r in record_ids], dtype=np.int64)


def sort_records(frame: pd.DataFrame) -> pd.DataFrame:
    """`frame` in record_id order (stable)."""
    order = np.argsort(record_number(frame["record_id"]), kind="stable")
    return frame.iloc[order]


def condition_inputs(task: Mapping) -> list[str]:
    """The task's condition inputs in canonical order (test_type, test_temperature)."""
    return [c for c in CONDITION_ORDER if c in task["condition_inputs"]]


def task_input_key(task: Mapping) -> list[str]:
    """Task input key: comp_key + processing + condition inputs."""
    return ["comp_key", "processing", *condition_inputs(task)]


def room_temperature(values: pd.Series, cfg: Mapping) -> pd.Series:
    """True inside the closed interval data.rt_range; missing is False."""
    low, high = cfg["data"]["rt_range"]
    return values.ge(low) & values.le(high)


def numeric_flagged(records: pd.DataFrame, column: str) -> pd.Series:
    """True where the raw value of `column` was not a finite number (records.numeric_invalid)."""
    flags = records["numeric_invalid"]
    return flags.map(lambda v: isinstance(v, str) and column in v.split(";")).astype(bool)


def valid_target(values: pd.Series, target: str, cfg: Mapping) -> pd.Series:
    """Finite, > 0 for positive_targets, >= 0 for elongation."""
    ok = pd.Series(np.isfinite(values.to_numpy(dtype=float)), index=values.index)
    if target in cfg["positive_targets"]:
        ok &= values.gt(0)
    elif target in NON_NEGATIVE_TARGETS:
        ok &= values.ge(0)
    return ok


def _first_record(frame: pd.DataFrame, keys: list[str]) -> pd.Series:
    """For each row, the record_id with the smallest number among rows sharing `keys`."""
    number = pd.Series(record_number(frame["record_id"]), index=frame.index)
    first = number.groupby([frame[k] for k in keys], sort=False).transform("min")
    return first.map(dict(zip(number, frame["record_id"], strict=True)))


# ---------------------------------------------------------- select


def select_task_records(
    records: pd.DataFrame, task: Mapping, cfg: Mapping, missing_as_rt: bool = False
) -> pd.DataFrame:
    """Per record: y, `selected` and the pre-merge exclusion flags.

    `select` keeps test_type == value, or rt / non_rt by data.rt_range. A missing select or
    condition-input value is `condition_missing`. With `missing_as_rt` a missing temperature
    counts as room temperature for `select` only; a temperature input still has to be present.
    """
    target = task["target"]
    select = task["select"]
    index = records.index
    selected = pd.Series(True, index=index)
    not_selected = pd.Series(False, index=index)
    missing = pd.Series(False, index=index)

    if "test_type" in select:
        test_type = records["test_type"]
        missing |= test_type.isna()
        selected &= test_type.eq(select["test_type"])
        not_selected |= test_type.notna() & test_type.ne(select["test_type"])
    if "test_temperature" in select:
        temperature = records["test_temperature"]
        absent = temperature.isna()
        room = room_temperature(temperature, cfg) | (absent & missing_as_rt)
        known = ~absent | missing_as_rt
        match = room if select["test_temperature"] == "rt" else ~room
        missing |= ~known
        selected &= known & match
        not_selected |= known & ~match
    for column in condition_inputs(task):
        missing |= records[column].isna()

    y = records[target].astype("float64")
    invalid = numeric_flagged(records, target) | (y.notna() & ~valid_target(y, target, cfg))
    return pd.DataFrame({
        "record_id": records["record_id"],
        "y": y,
        "selected": selected,
        "composition_invalid": ~records["composition_valid"].astype(bool),
        "processing_missing": records["processing"].isna(),
        "condition_not_selected": not_selected,
        "condition_missing": missing,
        "target_missing": y.isna() & ~invalid,
        "target_invalid": invalid,
    }, index=index)


def merge_duplicates(candidates: pd.DataFrame, task: Mapping) -> tuple[pd.DataFrame, pd.Series]:
    """Collapse rows with the same merge key = doi + task input key + y.

    Such rows repeat one measurement for the sake of other properties; the row with the
    smallest record_id is kept. Returns (kept rows, merged_into: merged record_id -> kept record_id).
    """
    keys = ["doi", *task_input_key(task), "y"]
    absent = [k for k in keys if candidates[k].isna().any()]
    if absent:
        raise ValueError(f"merge keys must be complete for candidate records; missing values in {absent}")
    first = _first_record(candidates, keys)
    is_kept = first.eq(candidates["record_id"])
    merged_into = pd.Series(
        first[~is_kept].to_numpy(), index=pd.Index(candidates.loc[~is_kept, "record_id"], name="record_id"),
        name="merged_into",
    )
    return candidates.loc[is_kept], merged_into


def within_key_stats(kept: pd.DataFrame, task: Mapping) -> pd.DataFrame:
    """same_input_multi (2+ records share the task input key, across references) and
    ref_within_key_sd (sample SD of y for such keys, else missing). Not model inputs."""
    keys = [kept[k] for k in task_input_key(task)]
    grouped = kept["y"].groupby(keys, sort=False)
    count = grouped.transform("size")
    sd = grouped.transform(lambda s: s.std(ddof=1) if len(s) >= 2 else np.nan)
    return pd.DataFrame({
        "ref_within_key_sd": sd.astype("float64"),
        "same_input_multi": count.ge(2).astype(bool),
    }, index=kept.index)


# ------------------------------------------------------------ base


def reference_candidates(records: pd.DataFrame, cfg: Mapping) -> pd.DataFrame:
    """All (target, reference) pairs (1)-(3), task independent.

    Target: valid composition and ys, known temperature outside rt_range. Reference: valid
    composition and ys, temperature in rt_range. All reference.keys equal (a missing key never
    matches), reference != target. Same rows as the view mpea.v_reference_candidates.
    """
    keys = list(cfg["reference"]["keys"])
    valid = records["composition_valid"].astype(bool) & valid_target(records["ys"], "ys", cfg)
    temperature = records["test_temperature"]
    room = room_temperature(temperature, cfg)
    info = ["record_id", "doi", "comp_key", "processing", "test_type", "test_temperature", "ys"]
    targets = records.loc[valid & temperature.notna() & ~room, info].dropna(subset=keys)
    refs = records.loc[valid & room, list(dict.fromkeys(["record_id", *keys, "test_temperature", "ys"]))]
    refs = refs.dropna(subset=keys).rename(columns=lambda c: f"c_{c}")
    pairs = targets.merge(refs, left_on=keys, right_on=[f"c_{k}" for k in keys], how="inner", sort=False)
    pairs = pairs.loc[pairs["record_id"] != pairs["c_record_id"]]
    out = pd.DataFrame({
        "target_record_id": pairs["record_id"],
        "reference_record_id": pairs["c_record_id"],
        "doi": pairs["doi"],
        "comp_key": pairs["comp_key"],
        "processing": pairs["processing"],
        "test_type": pairs["test_type"],
        "target_temperature": pairs["test_temperature"].astype("float64"),
        "reference_temperature": pairs["c_test_temperature"].astype("float64"),
        "target_y": pairs["ys"].astype("float64"),
        "reference_y": pairs["c_ys"].astype("float64"),
    })
    order = np.lexsort((record_number(out["reference_record_id"]), record_number(out["target_record_id"])))
    return out.iloc[order].reset_index(drop=True)


def reference_pairs(candidates: pd.DataFrame, task_id: str, target_ids: Sequence[str]) -> pd.DataFrame:
    """The candidate table of one reference_rt task: pairs whose target the task selects."""
    rows = candidates.loc[candidates["target_record_id"].isin(set(target_ids))]
    return rows.assign(task_id=task_id)[list(REFERENCE_PAIR_COLUMNS)].reset_index(drop=True)


def _empty_base(index: pd.Index) -> pd.DataFrame:
    return pd.DataFrame({
        "base_y": pd.Series(np.nan, index=index, dtype="float64"),
        "base_status": pd.Series(None, index=index, dtype=object),
        "base_source": pd.Series(None, index=index, dtype=object),
        "reference_record_id": pd.Series(None, index=index, dtype=object),
        "n_reference_candidates": pd.Series(pd.NA, index=index, dtype="Int64"),
    })


def _status_counts(status: pd.Series) -> dict[str, int]:
    return {s: int(status.eq(s).sum()) for s in BASE_STATUSES}


def assign_base(
    kept: pd.DataFrame, task: Mapping, cfg: Mapping, pairs: pd.DataFrame | None = None
) -> tuple[pd.DataFrame | None, dict | None]:
    """Base value per kept record; (None, None) for `base: null`.

    reference_rt: one distinct candidate ys -> confirmed (that value); several -> reference_pending
    (never the first or the mean); none -> reference_missing. reference.by_record may pick one
    candidate of the target's own table; any other choice is reported and ignored.
    physics_rom_e: base_y = d_e_rom; missing -> base_missing.
    """
    rule = task["base"]
    if rule is None:
        return None, None
    base = _empty_base(kept.index)
    if rule == "physics_rom_e":
        value = kept["d_e_rom"].astype("float64")
        ok = value.notna()
        base["base_y"] = value
        base["base_status"] = np.where(ok, "computed", "base_missing")
        base["base_source"] = "physics_rom_e"
        return base, {"rule": rule, "column": "d_e_rom", "status_counts": _status_counts(base["base_status"])}
    if rule != "reference_rt":
        raise ValueError(f"unknown base rule {rule!r}")
    if pairs is None:
        raise ValueError("reference_rt needs the candidate table")

    by_target = {t: g for t, g in pairs.groupby("target_record_id", sort=False)}
    position = pd.Series(kept.index, index=kept["record_id"])
    for record_id, at in position.items():
        group = by_target.get(record_id)
        if group is None:
            base.at[at, "base_status"] = "reference_missing"
            base.at[at, "n_reference_candidates"] = 0
            continue
        base.at[at, "n_reference_candidates"] = len(group)
        values = group["reference_y"].unique()
        if len(values) == 1:
            base.at[at, "base_status"] = "confirmed"
            base.at[at, "base_y"] = float(values[0])
            base.at[at, "base_source"] = "reference_rt"
            base.at[at, "reference_record_id"] = group["reference_record_id"].iloc[0]  # smallest id
        else:
            base.at[at, "base_status"] = "reference_pending"

    applied, ignored = [], []
    for target_id, reference_id in cfg["reference"]["by_record"].items():
        entry = {"target_record_id": target_id, "reference_record_id": reference_id}
        group = by_target.get(target_id)
        if target_id not in position.index:
            ignored.append({**entry, "reason": "target is not a merged candidate record of this task"})
        elif group is None or reference_id not in set(group["reference_record_id"]):
            ignored.append({**entry, "reason": "reference is not in the target's candidate table"})
        else:
            at = position[target_id]
            value = group.loc[group["reference_record_id"] == reference_id, "reference_y"].iloc[0]
            base.loc[at, ["base_status", "base_source", "reference_record_id"]] = ["confirmed", "by_record", reference_id]
            base.at[at, "base_y"] = float(value)
            applied.append(entry)
    for entry in ignored:
        log.warning("reference.by_record %s -> %s ignored: %s",
                    entry["target_record_id"], entry["reference_record_id"], entry["reason"])
    info = {
        "rule": rule,
        "keys": list(cfg["reference"]["keys"]),
        "by_record": {"applied": applied, "ignored": ignored},
        "status_counts": _status_counts(base["base_status"]),
    }
    return base, info


# ----------------------------------------------------- eligibility


def eligibility(records: pd.DataFrame, flags: pd.DataFrame, merged_into: pd.Series) -> pd.DataFrame:
    """Eligibility table of every record: ';'-joined exclusion reasons in a fixed order.

    `flags` has one bool column per EXCLUSION_REASONS, aligned with `records`. Merged duplicates
    are not eligible and carry the kept record_id in merged_into instead of a reason.
    """
    reasons = [
        ";".join(r for r in EXCLUSION_REASONS if row[r]) or None
        for row in flags[list(EXCLUSION_REASONS)].to_dict("records")
    ]
    merged = records["record_id"].map(merged_into)
    return pd.DataFrame({
        "record_id": records["record_id"].to_numpy(),
        "comp_key": records["comp_key"].to_numpy(),
        "doi": records["doi"].to_numpy(),
        "eligible": (pd.Series(reasons).isna().to_numpy() & merged.isna().to_numpy()),
        "exclusion_reasons": pd.Series(reasons, dtype=object).to_numpy(),
        "merged_into": merged.astype(object).where(merged.notna(), None).to_numpy(),
    })


def build_task_records(records: pd.DataFrame, task_id: str, cfg: Mapping) -> TaskRecords:
    """One task: select, drop invalid targets, merge duplicates, flag
    same-input records, assign the base value and decide eligibility.

    `records` is the normalized records table; physics_rom_e also needs its d_e_rom column.
    """
    task = cfg["tasks"][task_id]
    records = sort_records(records).reset_index(drop=True)
    as_rt = bool(cfg["missing_temperature_as_rt"].get(task_id, False))
    selection = select_task_records(records, task, cfg, missing_as_rt=as_rt)
    flags = selection[list(PRE_MERGE_REASONS)].copy()
    for reason in BASE_REASONS:
        flags[reason] = False

    candidate = ~flags.any(axis=1)
    frame = records.loc[candidate].assign(y=selection.loc[candidate, "y"])
    kept, merged_into = merge_duplicates(frame, task)
    kept = pd.concat([kept, within_key_stats(kept, task)], axis=1)

    pairs = None
    if task["base"] == "reference_rt":
        targets = records.loc[selection["selected"], "record_id"]
        pairs = reference_pairs(reference_candidates(records, cfg), task_id, targets)
    base, base_info = assign_base(kept, task, cfg, pairs)
    if base is not None:
        kept = pd.concat([kept, base], axis=1)
        for reason in BASE_REASONS:
            flags.loc[kept.index, reason] = kept["base_status"].eq(reason).to_numpy()

    table = eligibility(records, flags, merged_into)
    if base is not None:
        table["base_status"] = records["record_id"].map(kept.set_index("record_id")["base_status"]).to_numpy()
    ok = kept["base_status"].isin(BASE_OK) if base is not None else pd.Series(True, index=kept.index)
    eligible = kept.loc[ok].reset_index(drop=True)

    multi = kept.loc[kept["same_input_multi"]]
    key_sd = multi.groupby(task_input_key(task), sort=False)["ref_within_key_sd"].first()
    summary = {
        "n_records": int(len(records)),
        "n_selected": int(selection["selected"].sum()),
        "n_candidates": int(candidate.sum()),
        "n_merged": int(len(merged_into)),
        "n_kept": int(len(kept)),
        "n_eligible": int(len(eligible)),
        "same_input_multi_records": int(kept["same_input_multi"].sum()),
        "same_input_multi_keys": int(len(key_sd)),
        "within_key_sd_median": float(key_sd.median()) if len(key_sd) else None,
        "reasons": {r: int(flags[r].sum()) for r in EXCLUSION_REASONS},
        "base_status": None if base_info is None else base_info["status_counts"],
    }
    log.info(
        "task %s: %d selected, %d merged, %d eligible (same_input_multi %d records)",
        task_id, summary["n_selected"], summary["n_merged"], summary["n_eligible"],
        summary["same_input_multi_records"],
    )
    return TaskRecords(
        task_id=task_id, task=dict(task), eligibility=table, eligible=eligible,
        reference_pairs=pairs, base_info=base_info, summary=summary,
    )
