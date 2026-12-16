"""Prediction of new alloys with the exported, usable models.

    python -m mpeaml.predict --input CSV [--output CSV] [--no-log] [--config FILE] [--tasks TASK ...]

Only models marked usable in runs/deliverables.json are loaded, and each bundle is checked
(spec_version, run_id, data_commit, scikit-learn / lightgbm major.minor). Features and input
coverage come from the same build_features / coverage_status as `prepare`. Nothing is fitted,
tuned or evaluated, and the exported models are not changed. A task whose inputs are missing
for an alloy gets an empty prediction with a reason; the other tasks go on. Base values are
never replaced by model predictions.
"""

from __future__ import annotations

import io
import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import SPEC_VERSION, paths
from .cli import base_parser, close_logging, setup_logging, timed
from .config import ConfigError, resolve_config, select_tasks
from .evaluation import check_software
from .export import BUNDLE_FILE, DELIVERABLES_FILE
from .features import (
    BASE_COLUMN,
    CATEGORY_PREFIX,
    COVERAGE_FLAGS,
    ELEMENT_PREFIX,
    build_features,
    coverage_status,
)
from .fileio import append_csv, now_iso, read_csv, read_joblib, read_json, sha256_file, software_versions, write_csv
from .models import predict_saved_std
from .normalize import FormulaError, canonical_table, parse_composition
from .tasks import condition_inputs, select_task_records

log = logging.getLogger("mpeaml.predict")  # not __name__: it is "__main__" under `python -m`

INPUT_COLUMNS = ("alloy_id", "formula", "processing", "test_type", "test_temperature", "rt_ys")
OUTPUT_COLUMNS = (
    "prediction_id", "created_at", "alloy_id", "formula", "task_id", "target", "unit",
    "processing", "test_type", "test_temperature", "rt_ys", "status", "base_y", "base_source",
    "predicted", "predicted_std", "coverage_status", "coverage_flags", "unseen_elements", "warnings", "reason",
    "scheme_id", "model", "mode", "feature_version", "run_id", "spec_version", "data_commit",
)
LOG_COLUMNS = (   # append only
    "prediction_id", "created_at", "alloy_id", "formula", "task_id", "run_id", "spec_version", "data_commit",
    "base_y", "predicted", "predicted_std", "unit", "coverage_status", "warnings",
    "actual", "actual_date", "abs_error",
)
LOG_FILE = "prediction_log.csv"
STATUS_PREDICTED = "predicted"
STATUS_NOT_PREDICTED = "not_predicted"
BASE_SOURCES = {"reference_rt": "rt_ys (input)", "physics_rom_e": "d_e_rom (rule of mixtures)"}
COMMENT = "#"


class PredictInputError(ValueError):
    """Structural problems of the input CSV; `problems` lists every one found."""

    def __init__(self, problems: Iterable[str]):
        self.problems = list(problems)
        lines = "\n".join(f"  - {p}" for p in self.problems)
        super().__init__(f"prediction input cannot be used ({len(self.problems)} problem(s)):\n{lines}")


class DeliverablesMissingError(FileNotFoundError):
    """runs/deliverables.json is missing: evaluate has not run."""


# ------------------------------------------------------------------ input


def _number(text) -> tuple[float | None, str | None]:
    """(value, problem): empty -> (None, None); text that is not a finite number -> a problem."""
    if text is None or (isinstance(text, float) and math.isnan(text)) or str(text).strip() == "":
        return None, None
    try:
        value = float(str(text).strip())
    except ValueError:
        return None, f"{text!r} is not a number"
    if not math.isfinite(value):
        return None, f"{text!r} is not a finite number"
    return value, None


def read_input(path: str | Path) -> pd.DataFrame:
    """The input CSV as text columns. Lines starting with '#' (comments) and blank lines are
    skipped. Missing columns, empty or repeated alloy_id and an empty table stop the run."""
    text = Path(path).read_text(encoding="utf-8-sig")
    lines = [line for line in text.splitlines() if line.strip() and not line.lstrip().startswith(COMMENT)]
    if not lines:
        raise PredictInputError([f"{Path(path).name}: no header and no rows"])
    frame = pd.read_csv(io.StringIO("\n".join(lines)), dtype=str, keep_default_na=False, na_values=[""])
    frame.columns = [str(c).strip() for c in frame.columns]
    problems = [f"column {c!r} is missing" for c in INPUT_COLUMNS if c not in frame.columns]
    if problems:
        raise PredictInputError(problems)
    frame = frame[list(INPUT_COLUMNS)].apply(lambda col: col.str.strip())
    frame = frame.where(frame.notna() & frame.ne(""), None)
    if frame.empty:
        problems.append("no alloy rows")
    if frame["alloy_id"].isna().any():
        problems.append(f"empty alloy_id on row(s) {[int(i) + 1 for i in np.flatnonzero(frame['alloy_id'].isna())]}")
    repeated = sorted(frame["alloy_id"].dropna()[frame["alloy_id"].dropna().duplicated()].unique())
    if repeated:
        problems.append(f"repeated alloy_id: {repeated}")
    if problems:
        raise PredictInputError(problems)
    return frame.reset_index(drop=True)


def parse_inputs(frame: pd.DataFrame, cfg: Mapping) -> pd.DataFrame:
    """One row per alloy: parsed values, the composition and per-field problems.
    Problems are kept per field so that only the tasks needing a field stop."""
    vocab = {"processing": cfg["data"]["processing_vocab"], "test_type": cfg["data"]["test_type_vocab"]}
    rows = []
    for i, row in enumerate(frame.to_dict("records")):
        problems: dict[str, str] = {}
        composition = None
        try:
            composition = parse_composition(row["formula"])
        except FormulaError as exc:
            problems["formula"] = "; ".join(exc.problems)
        for column, values in vocab.items():
            if row[column] is not None and row[column] not in values:
                problems[column] = f"{row[column]!r} is not in the vocabulary {values}"
        numbers = {}
        for column in ("test_temperature", "rt_ys"):
            numbers[column], problem = _number(row[column])
            if problem:
                problems[column] = problem
        rows.append({
            "record_id": f"a{i + 1:05d}", "alloy_id": row["alloy_id"], "formula": row["formula"],
            "processing": row["processing"], "test_type": row["test_type"],
            "test_temperature": np.nan if numbers["test_temperature"] is None else numbers["test_temperature"],
            "rt_ys": np.nan if numbers["rt_ys"] is None else numbers["rt_ys"],
            "composition": composition, "problems": problems,
        })
    return pd.DataFrame(rows)


def record_elements_of(alloys: pd.DataFrame) -> pd.DataFrame:
    """record_elements rows (record_id, element, amount_raw, fraction) of the parsed alloys."""
    rows = [
        {"record_id": rid, "element": el, "amount_raw": comp.amounts[el], "fraction": comp.fractions[el]}
        for rid, comp in zip(alloys["record_id"], alloys["composition"], strict=True) if comp is not None
        for el in comp.fractions
    ]
    return pd.DataFrame(rows, columns=["record_id", "element", "amount_raw", "fraction"])


# ----------------------------------------------------------------- bundles


def read_deliverables() -> dict:
    path = paths.run_dir() / DELIVERABLES_FILE
    if not path.is_file():
        raise DeliverablesMissingError(f"{paths.rel_to_root(path)} is missing; run python -m mpeaml.evaluate first")
    return read_json(path)


def bundle_problems(bundle: Mapping, task_id: str, deliverables: Mapping, cfg: Mapping, software: Mapping) -> list[str]:
    """spec_version, run_id, data_commit and scikit-learn / lightgbm major.minor."""
    problems = []
    if bundle.get("task_id") != task_id:
        problems.append(f"bundle task_id {bundle.get('task_id')!r} is not {task_id!r}")
    if bundle.get("spec_version") != SPEC_VERSION:
        problems.append(f"bundle spec_version {bundle.get('spec_version')!r} is not {SPEC_VERSION!r}")
    if bundle.get("run_id") != deliverables["run_id"]:
        problems.append(f"bundle run_id {bundle.get('run_id')} differs from deliverables.json {deliverables['run_id']}")
    if bundle.get("data_commit") != cfg["data"]["commit"]:
        problems.append("bundle data_commit differs from the config")
    problems += check_software({"software": bundle.get("software", {}).get("train", {})}, software)
    return problems


def load_bundle(task_id: str, deliverables: Mapping, cfg: Mapping, software: Mapping) -> tuple[dict | None, str | None]:
    """The bundle of a usable task after the checks, or None and the reason it is not used."""
    entry = deliverables["tasks"].get(task_id)
    if entry is None:
        return None, f"not evaluated in run {deliverables['run_id']} (run evaluate for this task)"
    if not entry["usable"]:
        return None, "model not usable: " + "; ".join(entry["not_usable_reasons"] or [entry["status"]])
    path = paths.model_dir(task_id) / BUNDLE_FILE
    if not path.is_file():
        return None, f"{paths.rel_to_root(path)} is missing (re-run evaluate)"
    expected = entry["files"]["bundle"]["sha256"]
    if sha256_file(path) != expected:
        return None, f"{paths.rel_to_root(path)} differs from the file recorded in deliverables.json (re-run evaluate)"
    bundle = read_joblib(path)
    problems = bundle_problems(bundle, task_id, deliverables, cfg, software)
    if problems:
        return None, "bundle check failed: " + "; ".join(problems)
    return bundle, None


def element_frame(bundle: Mapping) -> pd.DataFrame:
    """The element dictionary copied into the bundle (pymatgen is never called here)."""
    return canonical_table("elements", pd.DataFrame(bundle["element_dict"]))


# ------------------------------------------------------------ one task


def required_fields(task: Mapping, missing_as_rt: bool = False) -> list[str]:
    """Input fields a task needs: processing, its select and condition columns, rt_ys for
    reference_rt. With missing_temperature_as_rt, select alone does not need a temperature."""
    selected = [c for c in task["select"] if not (c == "test_temperature" and missing_as_rt)]
    fields = ["processing", *selected, *condition_inputs(task)]
    if task["base"] == "reference_rt":
        fields.append("rt_ys")
    return list(dict.fromkeys(fields))


def _describe_select(task: Mapping, cfg: Mapping) -> str:
    parts = []
    for column, value in task["select"].items():
        if column == "test_temperature":
            low, high = cfg["data"]["rt_range"]
            parts.append(f"room temperature ({low:g}-{high:g} °C)" if value == "rt" else
                         f"non-room temperature (outside {low:g}-{high:g} °C)")
        else:
            parts.append(f"{column} = {value}")
    return " and ".join(parts)


def input_reasons(task_id: str, task: Mapping, alloys: pd.DataFrame, element_dict: pd.DataFrame,
                  cfg: Mapping) -> list[str | None]:
    """Per alloy, why the task cannot be predicted (None when it can)."""
    known = set(element_dict["element"])
    missing_as_rt = bool(cfg["missing_temperature_as_rt"].get(task_id, False))
    fields = required_fields(task, missing_as_rt)
    frame = pd.DataFrame({
        "record_id": alloys["record_id"], "processing": alloys["processing"], "test_type": alloys["test_type"],
        "test_temperature": alloys["test_temperature"].astype(float), task["target"]: np.nan,
        "numeric_invalid": None, "composition_valid": alloys["composition"].notna(),
    })
    flags = select_task_records(frame, task, cfg, missing_as_rt)   # the same selection rule as prepare
    out = []
    for i, row in enumerate(alloys.to_dict("records")):
        reasons = []
        comp = row["composition"]
        if comp is None:
            reasons.append(f"composition_invalid: {row['problems']['formula']}")
        elif set(comp.fractions) - known:
            absent = sorted(set(comp.fractions) - known)
            reasons.append(f"element_not_in_dictionary: {', '.join(absent)} (descriptors cannot be computed; "
                           "add them to elements.extra and re-run from prepare)")
        absent = set()
        for field in fields:
            if field in row["problems"]:
                reasons.append(f"{field}_invalid: {row['problems'][field]}")
                absent.add(field)
            elif row[field] is None or (isinstance(row[field], float) and math.isnan(row[field])):
                reasons.append(f"{field}_missing: required by {task_id}")
                absent.add(field)
        if not absent & set(task["select"]) and flags["condition_not_selected"].iloc[i]:
            reasons.append(f"condition_not_selected: {task_id} covers {_describe_select(task, cfg)} only")
        if task["base"] == "reference_rt" and "rt_ys" not in absent and not row["rt_ys"] > 0:
            reasons.append(f"rt_ys_invalid: rt_ys must be > 0 for {task_id} (got {row['rt_ys']:g})")
        out.append("; ".join(reasons) or None)
    return out


def row_warnings(details: Mapping, fractions: Mapping[str, float], features: pd.Series, bundle: Mapping) -> list[str]:
    """Concrete warnings of one prediction: the raised coverage flags, elements the
    model did not learn (dropped by the rare-element rule), missing descriptors (imputed with
    the training median) and unseen elements seen only through the grouped version."""
    scheme = bundle["scheme"]
    columns, kept = list(scheme["columns"]), set(bundle["kept_columns"])
    out = [f"{flag}: {', '.join(details[flag])}" for flag in COVERAGE_FLAGS if details[flag]]
    not_learned = [el for el in sorted(fractions) if f"{ELEMENT_PREFIX}{el}" in columns
                   and f"{ELEMENT_PREFIX}{el}" not in kept]
    if not_learned:
        out.append(f"not_learned: {', '.join(not_learned)} (column dropped by the rare-element rule; "
                   "this element is not learned by the model)")
    categories = [c.removeprefix(CATEGORY_PREFIX) for c in columns if c.startswith(CATEGORY_PREFIX)
                  and c not in kept and features[c] != 0]
    if categories:
        out.append(f"not_learned_category: {', '.join(categories)} (category fraction column dropped)")
    missing = [c for c in columns if c.startswith("d_") and not np.isfinite(features[c])]
    if missing:
        out.append(f"missing_descriptor: {', '.join(missing)} (an element lacks the attribute; "
                   "imputed with the training median)")
    if scheme["feature_version"] == "grouped" and details["unseen_element"]:
        out.append(f"grouped_extrapolation: {', '.join(details['unseen_element'])} enter only through category "
                   "fractions and descriptors")
    return out


TARGET_NAMES = {"ys": "yield strength", "uts": "tensile strength", "elongation": "elongation", "hv": "hardness",
                "e_exp": "Young's modulus"}


def contradiction_text(name_a: str, value_a: float, name_b: str, value_b: float, unit: str) -> str:
    return (f"contradiction: predicted {name_a} {value_a:.0f} {unit} is above predicted {name_b} {value_b:.0f} {unit}; "
            "do not use the two together")


def add_contradictions(table: pd.DataFrame, cfg: Mapping) -> int:
    """Warn on both rows when an alloy's prediction of the first task of an ordered joint pair (joint.pairs with
    ordered: true, e.g. ys and uts_t) is above that of the second, which is physically impossible. Only alloys
    predicted in both tasks are compared (uts_t predicts tensile tests only, so compression rows never are).
    Changes `table` in place; returns the number of alloys warned about."""
    flagged = set()
    table["warnings"] = table["warnings"].astype(object)
    done = table["status"].eq(STATUS_PREDICTED)
    for pair in cfg["joint"]["pairs"].values():
        if not pair["ordered"]:
            continue
        task_a, task_b = pair["tasks"]
        a = table.loc[done & table["task_id"].eq(task_a)].set_index("record_id")
        b = table.loc[done & table["task_id"].eq(task_b)].set_index("record_id")
        for record_id in a.index.intersection(b.index):
            value_a, value_b = float(a.at[record_id, "predicted"]), float(b.at[record_id, "predicted"])
            if value_a <= value_b:
                continue
            text = contradiction_text(TARGET_NAMES.get(cfg["tasks"][task_a]["target"], task_a), value_a,
                                      TARGET_NAMES.get(cfg["tasks"][task_b]["target"], task_b), value_b,
                                      cfg["tasks"][task_a]["unit"])
            rows = table.index[table["record_id"].eq(record_id) & table["task_id"].isin((task_a, task_b))]
            for i in rows:
                old = table.at[i, "warnings"]
                table.at[i, "warnings"] = text if old is None or pd.isna(old) or old == "" else f"{old}; {text}"
            flagged.add(record_id)
    return len(flagged)


def predict_task(task_id: str, bundle: Mapping, alloys: pd.DataFrame, cfg: Mapping) -> pd.DataFrame:
    """Predictions of one task for every alloy (empty prediction and a reason where not possible).

    Columns: record_id, status, base_y, predicted, predicted_std, coverage_status,
    coverage_flags, unseen_elements, warnings, reason.
    """
    task = cfg["tasks"][task_id]
    scheme, spec = bundle["scheme"], bundle["feature_spec"]
    element_dict = element_frame(bundle)
    reasons = input_reasons(task_id, task, alloys, element_dict, cfg)
    out = pd.DataFrame({
        "record_id": alloys["record_id"], "status": STATUS_NOT_PREDICTED, "base_y": np.nan, "predicted": np.nan,
        "predicted_std": np.nan, "coverage_status": None, "coverage_flags": None, "unseen_elements": None,
        "warnings": None, "reason": reasons,
    })
    ok = out["reason"].isna().to_numpy()
    if not ok.any():
        return out
    rows = alloys.loc[ok, ["record_id", "processing", "test_type", "test_temperature"]].copy()
    rows["test_temperature"] = rows["test_temperature"].astype(float)
    if task["base"] == "reference_rt":
        rows[BASE_COLUMN] = alloys.loc[ok, "rt_ys"].astype(float)
    elements = record_elements_of(alloys.loc[ok])
    features = build_features(rows, elements, element_dict, spec)
    coverage = coverage_status(rows, elements, bundle["coverage_reference"], element_dict,
                               int(bundle["strong_min_flags"]), details=True)
    base = features[BASE_COLUMN].to_numpy(dtype=float) if bundle["base_rule"] is not None else None
    usable = np.ones(len(rows), dtype=bool) if base is None else np.isfinite(base)
    index = rows.index
    if base is not None:
        out.loc[index, "base_y"] = base
        lacking = [el for el in element_dict.loc[element_dict["youngs_modulus"].isna(), "element"]]
        for i in index[~usable]:
            absent = sorted(set(alloys.loc[i, "composition"].fractions) & set(lacking))
            out.loc[i, "reason"] = ("base_missing: the rule-of-mixtures Young's modulus cannot be computed "
                                    f"(no youngs_modulus for {', '.join(absent) or 'an element'})")
    if usable.any():
        pred, std = predict_saved_std(scheme, bundle["pipeline"], features.loc[usable], None if base is None else base[usable])
        target = index[usable]
        out.loc[target, "predicted"] = pred
        if std is not None:
            out.loc[target, "predicted_std"] = std
        out.loc[target, "status"] = STATUS_PREDICTED
        for column in ("coverage_status", "coverage_flags", "unseen_elements"):
            out.loc[target, column] = coverage.loc[target, column].to_numpy()
        for i in target:
            fractions = alloys.loc[i, "composition"].fractions
            warnings = row_warnings(coverage.loc[i, "coverage_details"], fractions, features.loc[i], bundle)
            out.loc[i, "warnings"] = "; ".join(warnings) or None
    return out


# ------------------------------------------------------------------- run


def prediction_stamp(existing: Iterable[str] = ()) -> str:
    """UTC time stamp used for prediction ids and file names; unique against `existing` ids."""
    taken = {str(i).rsplit("-", 1)[0] for i in existing}
    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    if f"p{stamp}" in taken:
        stamp = now.strftime("%Y%m%dT%H%M%S%fZ")
    if f"p{stamp}" in taken:
        raise RuntimeError("prediction ids would repeat ids already in the prediction log")
    return stamp


def _not_predicted(alloys: pd.DataFrame, reason: str) -> pd.DataFrame:
    return pd.DataFrame({"record_id": alloys["record_id"], "status": STATUS_NOT_PREDICTED, "base_y": np.nan,
                         "predicted": np.nan, "predicted_std": np.nan, "coverage_status": None, "coverage_flags": None,
                         "unseen_elements": None, "warnings": None, "reason": reason})


def run(cfg: Mapping, input_path: str | Path, task_ids: Iterable[str] | None = None, *,
        output: str | Path | None = None, write_log: bool = True) -> dict:
    """Predict every alloy of `input_path` for the selected tasks; write the prediction file and
    (unless write_log is False) append the predicted rows to predictions/prediction_log.csv."""
    task_ids = select_tasks(cfg, task_ids)
    deliverables = read_deliverables()
    software = software_versions()
    alloys = parse_inputs(read_input(input_path), cfg)
    log.info("%d alloy(s) from %s; models of evaluate run %s", len(alloys), Path(input_path).name, deliverables["run_id"])

    log_path = paths.predictions_dir() / LOG_FILE
    existing = read_csv(log_path, usecols=["prediction_id"])["prediction_id"] if log_path.is_file() else []
    stamp = prediction_stamp(existing)
    created = now_iso()
    parts = []
    for task_id in task_ids:
        task = cfg["tasks"][task_id]
        bundle, why = load_bundle(task_id, deliverables, cfg, software)
        if bundle is None:
            log.info("[%s] not predicted: %s", task_id, why)
            result, model = _not_predicted(alloys, why), {}
        else:
            with timed(log, f"[{task_id}] predict"):
                result = predict_task(task_id, bundle, alloys, cfg)
            model = {"scheme_id": bundle["scheme_id"], **{k: bundle["scheme"][k] for k in ("model", "mode", "feature_version")}}
        merged = alloys.drop(columns=["composition", "problems"]).merge(result, on="record_id", validate="one_to_one")
        merged = merged.assign(
            task_id=task_id, target=task["target"], unit=task["unit"],
            base_source=BASE_SOURCES.get(task["base"]) if task["base"] else None, scheme_id=model.get("scheme_id"),
            model=model.get("model"), mode=model.get("mode"), feature_version=model.get("feature_version"),
            run_id=deliverables["run_id"], spec_version=SPEC_VERSION, data_commit=cfg["data"]["commit"],
            created_at=created,
        )
        merged.loc[merged["base_y"].isna(), "base_source"] = None
        parts.append(merged)
        done = merged["status"].eq(STATUS_PREDICTED)
        log.info("[%s] predicted %d / %d alloy(s); coverage %s", task_id, int(done.sum()), len(merged),
                 merged.loc[done, "coverage_status"].value_counts().to_dict())

    table = pd.concat(parts, ignore_index=True)
    flagged = add_contradictions(table, cfg)
    if flagged:
        log.warning("%d alloy(s) with contradictory predictions (see the warnings column)", flagged)
    order = {rid: i for i, rid in enumerate(alloys["record_id"])}
    table = table.sort_values(by="record_id", key=lambda s: s.map(order), kind="mergesort").reset_index(drop=True)
    table["prediction_id"] = [f"p{stamp}-{i + 1:04d}" for i in range(len(table))]
    table = table[list(OUTPUT_COLUMNS)]

    default = paths.predictions_dir() / f"predictions_{deliverables['run_id']}_{stamp}.csv"
    out_path = Path(output) if output is not None else default
    write_csv(table, out_path)
    log.info("wrote %d row(s) to %s", len(table), out_path)
    logged = table.loc[table["status"].eq(STATUS_PREDICTED)].assign(actual=None, actual_date=None, abs_error=None)
    if write_log and len(logged):
        append_csv(logged, log_path, LOG_COLUMNS)
        log.info("appended %d prediction(s) to %s", len(logged), paths.rel_to_root(log_path))
    elif not write_log:
        log.info("--no-log: the prediction log is not updated")
    return {"table": table, "output": out_path, "logged": int(len(logged)) if write_log else 0,
            "run_id": deliverables["run_id"], "stamp": stamp}


# ------------------------------------------------------------------- CLI


def resolve_input(path: str) -> Path:
    """An input path as given (absolute or relative to the working directory), else relative to ROOT."""
    given = Path(path)
    for candidate in ([given] if given.is_absolute() else [Path.cwd() / given, paths.ROOT / given]):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"input file not found: {path}")


def main(argv: list[str] | None = None) -> int:
    parser = base_parser("predict", "Predict new alloys with the usable exported models.")
    parser.add_argument("--input", required=True, help="CSV with alloy_id, formula, processing, test_type, "
                        "test_temperature, rt_ys ('#' lines are comments)")
    parser.add_argument("--output", default=None,
                        help="output CSV (default: predictions/predictions_<run_id>_<time>.csv)")
    parser.add_argument("--no-log", action="store_true", help="do not append to predictions/prediction_log.csv")
    args = parser.parse_args(argv)
    setup_logging("predict", args.log_level)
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
        source = resolve_input(args.input)
        with timed(log, "predict"):
            run(cfg, source, task_ids, output=args.output, write_log=not args.no_log)
    except (FileNotFoundError, PredictInputError) as exc:
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
