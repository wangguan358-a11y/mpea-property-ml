"""Task data: normalized tables, groups, base values, splits, features, coverage
and leakage checks for every task.

    python -m mpeaml.prepare [--source {csv,postgres}] [--config FILE] [--tasks TASK ...] [--log-level LEVEL]

Both sources give the same files: csv normalizes the fetched CSV, postgres reads the four
tables loaded by `load_db` through db/queries/ and also writes sql_checks.json.
data/processed/ always covers every configured task; runs/<task_id>/ only the selected ones.
With split.holdout "shared" (protocol 2.3) the test groups come from one list drawn once from the
record counts of every configured task (data/processed/holdout.csv), whatever --tasks selects.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import SPEC_VERSION, paths
from .cli import base_parser, close_logging, setup_logging, timed
from .config import DESCRIPTORS, ConfigError, resolve_config, select_tasks, task_config
from .descriptors import compute_descriptors, e_rom_check
from .extras import MissingDependencyError, missing_db_dependencies, require_db
from .elements import missing_attributes
from .features import (
    BASE_COLUMN,
    build_features,
    coverage_status,
    element_classes,
    feature_groups,
    feature_inputs,
    input_columns,
    is_composition_column,
    make_coverage_reference,
    select_feature_columns,
)
from .fetch import DataVersionError, raw_path, verify_raw
from .fileio import code_commit, now_iso, sha256_file, task_fingerprint, write_csv, write_json, write_manifest
from .normalize import TABLE_FILES, NormalizeError, normalize_raw, parse_composition, read_raw
from .splits import (
    READY_SCOPES,
    STRICT_GROUP_KEYS,
    RepeatedFolds,
    SharedHoldout,
    assign_roles,
    folds_table,
    group_summary,
    holdout_split,
    leakage_checks,
    make_groups,
    n_folds_for,
    repeated_group_folds,
    shared_holdout,
)
from .tasks import (
    BASE_COLUMNS,
    REFERENCE_COLUMNS,
    REFERENCE_PAIR_COLUMNS,
    TaskRecords,
    build_task_records,
    condition_inputs,
    reference_candidates,
)

log = logging.getLogger("mpeaml.prepare")  # not __name__: it is "__main__" under `python -m`

SOURCES = ("csv", "postgres")
MANIFEST_FILE = "data_manifest.json"
REFERENCE_PAIRS_FILE = "reference_pairs.csv"
GROUPS_FILE = "groups.csv"
HOLDOUT_FILE = "holdout.csv"
QUALITY_FILE = "quality_report.json"
SQL_CHECKS_FILE = "sql_checks.json"
GROUPS_COLUMNS = ("record_id", "comp_key", "doi", "group_id", "group_id_strict")
IDENTIFIER_COLUMNS = ("record_id", "raw_row", "formula", "comp_key", "system_key", "doi")


class SqlCheckError(RuntimeError):
    """A quality-check view differs from its pandas counterpart."""


@dataclass(frozen=True)
class SourceData:
    tables: dict[str, pd.DataFrame]
    raw_sha256: str
    raw_rows: int
    raw_columns: int
    unmapped_columns: list[str]


# ------------------------------------------------------------- tables


def enrich_records(tables: Mapping[str, pd.DataFrame], cfg: Mapping) -> tuple[pd.DataFrame, pd.DataFrame]:
    """records + descriptors + group_id, and groups.csv (default and strict group of every
    record with a valid composition)."""
    records = tables["records"]
    names = [d for d in DESCRIPTORS if d in cfg["descriptors"] or d == "d_e_rom"]  # d_e_rom: base and check
    descriptors = compute_descriptors(tables["record_elements"], tables["elements"], names)
    out = records.merge(descriptors, on="record_id", how="left", validate="one_to_one")
    valid = out.loc[out["composition_valid"]]
    groups = pd.DataFrame({
        "record_id": valid["record_id"].to_numpy(),
        "comp_key": valid["comp_key"].to_numpy(),
        "doi": valid["doi"].to_numpy(),
        "group_id": make_groups(valid, cfg["split"]["group_keys"]).to_numpy(),
        "group_id_strict": make_groups(valid, STRICT_GROUP_KEYS).to_numpy(),
    })
    out["group_id"] = out["record_id"].map(groups.set_index("record_id")["group_id"]).astype("Int64")
    return out, groups


def element_dict_source(elements: pd.DataFrame) -> dict:
    """Provenance of the element dictionary, from its `source` column ('pymatgen <version>')."""
    sources = sorted(elements["source"].dropna().unique())
    versions = sorted({s.removeprefix("pymatgen ").strip() for s in sources if s.startswith("pymatgen ")})
    return {"source": sources[0] if len(sources) == 1 else sources,
            "pymatgen_version": versions[0] if len(versions) == 1 else (versions or None)}


def quality_report(
    source: SourceData, records: pd.DataFrame, groups: pd.DataFrame, task_records: Mapping[str, TaskRecords],
    cfg: Mapping,
) -> dict:
    """quality_report.json, computed from the tables only so both sources give the same file."""
    tables = source.tables
    invalid = records.loc[~records["composition_valid"]]
    repeated = []
    for record_id, formula in records.loc[records["composition_valid"], ["record_id", "formula"]].itertuples(index=False):
        elements = parse_composition(formula).repeated_elements
        if elements:
            repeated.append({"record_id": record_id, "formula": formula, "elements": list(elements)})
    numeric = records.loc[records["numeric_invalid"].notna(), ["record_id", "numeric_invalid"]]
    used = sorted(tables["record_elements"]["element"].unique())
    tasks = {}
    group_of = groups.set_index("record_id")["group_id"]
    for task_id, tr in task_records.items():
        tasks[task_id] = {
            **tr.summary,
            "n_eligible_groups": int(tr.eligible["record_id"].map(group_of).nunique()),
        }
    return {
        "raw_rows": source.raw_rows,
        "raw_columns": source.raw_columns,
        "unmapped_columns": source.unmapped_columns,
        "duplicate_rows_removed": source.raw_rows - int(len(records)),
        "records": int(len(records)),
        "sources": int(len(tables["source_references"])),
        "composition_invalid": {
            "n": int(len(invalid)),
            "records": [
                {"record_id": r, "raw_row": int(row), "formula": f, "reason": e}
                for r, row, f, e in invalid[["record_id", "raw_row", "formula", "composition_error"]].itertuples(index=False)
            ],
        },
        "formulas_with_repeated_elements": repeated,
        "numeric_invalid": {
            "n": int(len(numeric)),
            "records": [{"record_id": r, "columns": c.split(";")} for r, c in numeric.itertuples(index=False)],
        },
        "elements": used,
        "extra_elements": sorted(set(tables["elements"]["element"]) - set(used)),
        "element_dict_source": element_dict_source(tables["elements"]),
        "element_dict_missing": missing_attributes(tables["elements"]),
        "e_rom_check": {
            **e_rom_check(records["d_e_rom"], records["e_calc_src"]),
            "note": "e_calc_src is only compared; d_e_rom is never replaced by it",
        },
        "groups": {
            "group_keys": list(cfg["split"]["group_keys"]),
            **group_summary(groups["group_id"]),
            "strict": {"group_keys": list(STRICT_GROUP_KEYS), **group_summary(groups["group_id_strict"])},
        },
        "tasks": tasks,
    }


def group_counts(task_records: Mapping[str, TaskRecords], group_of: pd.Series) -> pd.DataFrame:
    """Eligible records per group (rows: every group with an eligible record in some task, ascending)
    and task (columns, in the order of `task_records`, i.e. config order). Counts only, no property value."""
    columns = {task_id: tr.eligible["record_id"].map(group_of).astype("int64").value_counts()
               for task_id, tr in task_records.items()}
    counts = pd.DataFrame(columns).fillna(0).astype("int64").sort_index()
    counts.index = counts.index.rename("group_id")
    return counts


def holdout_table(shared: SharedHoldout, groups: pd.DataFrame) -> pd.DataFrame:
    """holdout.csv: the table of shared_holdout with the comp_key of each group (several joined by '; ')."""
    keys = groups.groupby("group_id")["comp_key"].agg(lambda s: "; ".join(sorted(set(s))))
    table = shared.table.copy()
    table["comp_key"] = table["group_id"].map(keys)
    return table


def read_source(cfg: Mapping, source: str, engine=None) -> SourceData:
    """Verify the raw file and read the four tables from the CSV (normalized here) or PostgreSQL."""
    path = raw_path(cfg)
    digest = verify_raw(cfg, path)
    raw = read_raw(path)
    if source == "csv":
        with timed(log, "normalize raw data"):
            tables = normalize_raw(raw, cfg).tables()
    else:
        from .db import read_tables  # optional db extra: imported in PostgreSQL mode only

        with timed(log, "read the four tables from PostgreSQL"):
            tables = read_tables(engine)
    column_map = cfg["data"]["column_map"]
    return SourceData(
        tables=dict(tables), raw_sha256=digest, raw_rows=int(len(raw)), raw_columns=int(raw.shape[1]),
        unmapped_columns=[str(c) for c in raw.columns if c not in column_map],
    )


# --------------------------------------------------------------- tasks


@dataclass(frozen=True)
class TaskOutput:
    dataset: pd.DataFrame
    folds: pd.DataFrame
    eligibility: pd.DataFrame
    info: dict   # task.json parts that do not depend on the written files


def build_task(
    tr: TaskRecords, records: pd.DataFrame, tables: Mapping[str, pd.DataFrame], cfg: Mapping,
    shared: SharedHoldout | None = None,
) -> TaskOutput:
    """Groups, hold-out, folds, features, element classes, coverage and leakage checks of one task.
    `shared`: the shared hold-out of every configured task (needed when split.holdout is "shared")."""
    task, split = tr.task, cfg["split"]
    record_elements, element_dict = tables["record_elements"], tables["elements"]
    group_of = records.set_index("record_id")["group_id"]
    eligible = tr.eligible.copy()
    eligible["group_id"] = eligible["record_id"].map(group_of).astype("int64")
    if split["date_col"]:
        year = tables["source_references"].set_index("doi")["year"]
        eligible[split["date_col"]] = eligible["doi"].map(year)

    holdout = holdout_split(eligible, split, shared)
    previous = None
    if split["holdout"] == "shared" and holdout.test_groups:
        # How many of the task's test groups the one-draw-per-task rule of protocol 2.2 would have kept in
        # development (README limitation: the new test set is not new data). Counts only; nothing else uses it.
        per_task = holdout_split(eligible, {**split, "holdout": "per_task"})
        previous = {"n_test_groups": len(holdout.test_groups),
                    "n_dev_under_per_task": len(set(holdout.test_groups) - set(per_task.test_groups))}
    eligible["role"] = assign_roles(eligible["group_id"], holdout)
    ready = holdout.scope in READY_SCOPES
    is_dev = eligible["role"].eq("dev")
    dev = eligible.loc[is_dev]
    test = eligible.loc[eligible["role"].eq("test")]

    n_folds = folds = None
    eligible["cv_fold"] = pd.array([pd.NA] * len(eligible), dtype="Int64")
    if ready:
        n_folds = n_folds_for(dev["group_id"].nunique(), split["max_folds"])
        folds = repeated_group_folds(dev["group_id"].to_numpy(), n_folds, split["cv_repeats"], split["random_state"])
        eligible.loc[is_dev, "cv_fold"] = folds.assignments[0]
        fold_frame = folds_table(dev["record_id"], folds)
    else:
        fold_frame = folds_table([], RepeatedFolds((), (), 0))  # header only: no development records

    inputs = feature_inputs(task, cfg, element_dict)
    features = build_features(eligible, record_elements, element_dict, inputs)
    if task["base"] is not None and not np.array_equal(
        features[BASE_COLUMN].to_numpy(dtype=float), eligible["base_y"].to_numpy(dtype=float), equal_nan=True
    ):
        raise RuntimeError(f"{tr.task_id}: base_y of the features differs from the assigned base value")
    spec = select_feature_columns(features, is_dev if ready else pd.Series(True, index=eligible.index), inputs)
    spec["reference_rows"] = "dev" if ready else "eligible"
    versions = feature_groups(spec)

    classes = coverage_ref = None
    coverage = pd.DataFrame(None, index=eligible.index, columns=["unseen_elements", "coverage_flags", "coverage_status"])
    if ready:
        composition = features.loc[is_dev, [c for c in features.columns if is_composition_column(c)]]
        classes = element_classes(composition, dev["group_id"], split["min_element_groups"])
        conditions = condition_inputs(task)
        coverage_ref = make_coverage_reference(dev, record_elements, classes, conditions)
        coverage = coverage_status(
            eligible, record_elements, coverage_ref, element_dict, cfg["evaluation"]["strong_min_flags"]
        )

    base_columns = list(BASE_COLUMNS) if task["base"] is not None else []
    inputs_only = [c for c in input_columns(spec) if c != BASE_COLUMN]
    dataset = pd.concat([
        eligible[[*IDENTIFIER_COLUMNS, "group_id", "role", "cv_fold", "y", *base_columns]],
        features[inputs_only],
        eligible[list(REFERENCE_COLUMNS)],
        coverage.astype(object),
    ], axis=1).reset_index(drop=True)

    shared_roles = None if shared is None else shared.table.set_index("group_id")["role"]
    checks = leakage_checks(
        dataset, fold_frame, split["group_keys"],
        reference_pairs=tr.reference_pairs, record_groups=group_of, shared_roles=shared_roles,
    )
    strict = make_groups(eligible, STRICT_GROUP_KEYS) if len(eligible) else pd.Series(dtype="int64")
    groups_info = {
        "group_keys": list(split["group_keys"]),
        **group_summary(eligible["group_id"]),
        "strict": {"group_keys": list(STRICT_GROUP_KEYS), "scope": "task records", **group_summary(strict)},
    }
    rep0 = folds.assignments[0] if ready else np.array([], dtype=int)
    split_info = {
        "evaluation_scope": holdout.scope,
        "method": holdout.method,
        "reason": holdout.reason,
        "holdout": split["holdout"],
        "max_test_group_share": split["max_test_group_share"],
        "test_groups_vs_per_task": previous,
        "group_keys": list(split["group_keys"]),
        "test_size": split["test_size"],
        "random_state": split["random_state"],
        "date_col": split["date_col"],
        "test_group_ids": list(split["test_group_ids"]),
        "n_eligible_groups": int(eligible["group_id"].nunique()),
        "dev_groups": sorted(int(g) for g in dev["group_id"].unique()),
        "test_groups": sorted(int(g) for g in test["group_id"].unique()),
        "n_dev_records": int(len(dev)),
        "n_test_records": int(len(test)),
        "n_dev_groups": int(dev["group_id"].nunique()),
        "n_test_groups": int(test["group_id"].nunique()),
        "max_folds": split["max_folds"],
        "n_folds": n_folds,
        "cv_repeats": split["cv_repeats"],
        "n_unique_partitions": folds.n_unique_partitions if ready else 0,
        "partition_seeds": [split["random_state"] + r for r in folds.source_reps] if ready else [],
        "fold_records": [int((rep0 == k).sum()) for k in range(n_folds)] if ready else [],
        "fold_groups": [int(dev.loc[rep0 == k, "group_id"].nunique()) for k in range(n_folds)] if ready else [],
    }
    summary = {**tr.summary, "n_eligible_groups": groups_info["n_groups"]}
    info = {
        "input_columns": versions["original"],
        "categorical_inputs": list(spec["categorical_columns"]),
        "feature_groups": versions,
        "feature_spec": spec,
        "element_classes": classes,
        "reference_columns": list(REFERENCE_COLUMNS),
        "base_rule": tr.base_info,
        "groups": groups_info,
        "split": split_info,
        "leakage_checks": checks,
        "coverage_reference": coverage_ref,
        "modeling_ready": ready,
        "evaluation_scope": holdout.scope,
        "readiness_reason": holdout.reason,
        "eligibility_summary": summary,
    }
    return TaskOutput(dataset=dataset, folds=fold_frame, eligibility=tr.eligibility, info=info)


def _log_task(task_id: str, info: dict) -> None:
    split = info["split"]
    log.info(
        "task %s: %s (%s); %d eligible records in %d groups; dev %d / test %d groups; K=%s, %s distinct partition(s)",
        task_id, info["evaluation_scope"], info["readiness_reason"], info["eligibility_summary"]["n_eligible"],
        split["n_eligible_groups"], split["n_dev_groups"], split["n_test_groups"], split["n_folds"],
        split["n_unique_partitions"],
    )
    for row in info["leakage_checks"]:
        log.info("  leakage check %-26s %-8s %-15s %s", row["check"], row["method"][:8], row["status"],
                 "" if row["detail"] is None else row["detail"])


# ----------------------------------------------------------------- run


def run(cfg: Mapping, source: str = "csv", task_ids: Iterable[str] | None = None) -> dict[str, dict]:
    """Write data/processed/ and runs/<task_id>/ for the selected tasks; returns task.json per task."""
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}; expected one of {SOURCES}")
    task_ids = select_tasks(cfg, task_ids)
    engine = None
    if source == "postgres":
        require_db()
        from .db import get_engine, sql_checks  # optional db extra: imported in PostgreSQL mode only

        engine = get_engine()
    try:
        data = read_source(cfg, source, engine)
        records, groups = enrich_records(data.tables, cfg)
        with timed(log, "task records (selection, merging, base values)"):
            task_records = {t: build_task_records(records, t, cfg) for t in cfg["tasks"]}
        checks = None
        if engine is not None:
            with timed(log, "quality-check SQL against pandas"):
                checks = sql_checks(engine, data.tables, cfg, reference_pairs=reference_candidates(records, cfg))
    finally:
        if engine is not None:
            engine.dispose()

    processed = paths.processed_dir()
    if checks is not None:
        write_json(checks, processed / SQL_CHECKS_FILE)
        failed = {k: v["detail"] for k, v in checks.items() if not v["match"]}
        if failed:
            raise SqlCheckError(f"quality-check SQL differs from pandas: {failed}")
        log.info("quality-check SQL matches pandas: %s", ", ".join(checks))
    elif (processed / SQL_CHECKS_FILE).exists():
        log.warning("%s is from an earlier PostgreSQL run and is not part of this preparation", SQL_CHECKS_FILE)

    pairs = [tr.reference_pairs for tr in task_records.values() if tr.reference_pairs is not None]
    reference_table = (
        pd.concat(pairs, ignore_index=True) if pairs
        else pd.DataFrame({c: pd.Series(dtype=object) for c in REFERENCE_PAIR_COLUMNS})
    )
    tables_out = {**data.tables, "records": records}
    written = [write_csv(tables_out[name], processed / TABLE_FILES[name]) for name in TABLE_FILES]
    written.append(write_csv(reference_table, processed / REFERENCE_PAIRS_FILE))
    written.append(write_csv(groups[list(GROUPS_COLUMNS)], processed / GROUPS_FILE))
    shared = None
    if cfg["split"]["holdout"] == "shared":
        shared = shared_holdout(group_counts(task_records, records.set_index("record_id")["group_id"]), cfg["split"])
        written.append(write_csv(holdout_table(shared, groups), processed / HOLDOUT_FILE))
        log.info("shared test list over %d task(s): %d of %d groups in the test list, %d kept in development "
                 "(more than %.0f%% of a task's records)", len(task_records), len(shared.test_groups),
                 len(shared.table), len(shared.dev_only),
                 100 * cfg["split"]["max_test_group_share"] * cfg["split"]["test_size"])
    elif (processed / HOLDOUT_FILE).exists():
        (processed / HOLDOUT_FILE).unlink()
        log.info("removed %s of an earlier shared hold-out (split.holdout is per_task)", HOLDOUT_FILE)
    written.append(write_json(quality_report(data, records, groups, task_records, cfg), processed / QUALITY_FILE))
    if checks is not None:
        written.append(processed / SQL_CHECKS_FILE)
    manifest_path = processed / MANIFEST_FILE
    write_manifest(
        manifest_path, written, spec_version=SPEC_VERSION, data_commit=cfg["data"]["commit"],
        raw_sha256=data.raw_sha256,
    )
    log.info("wrote %d files and %s to %s", len(written), MANIFEST_FILE, paths.rel_to_root(processed))

    provenance = {
        "spec_version": SPEC_VERSION,
        "created_at": now_iso(),
        "data_commit": cfg["data"]["commit"],
        "raw_sha256": data.raw_sha256,
        "code_commit": code_commit(paths.ROOT),
        "source": source,
    }
    manifest = {"file": paths.rel_to_root(manifest_path), "sha256": sha256_file(manifest_path)}
    results = {}
    for task_id in task_ids:
        with timed(log, f"task {task_id}"):
            out = build_task(task_records[task_id], records, data.tables, cfg, shared)
            results[task_id] = write_task(task_id, out, cfg, task_ids, provenance, manifest, data.tables["elements"])
            _log_task(task_id, results[task_id])
    ready = [t for t, r in results.items() if r["modeling_ready"]]
    log.info("ready for modeling: %s", ", ".join(ready) if ready else "none")
    return results


def write_task(
    task_id: str, out: TaskOutput, cfg: Mapping, task_ids: list[str], provenance: dict, manifest: dict,
    elements: pd.DataFrame,
) -> dict:
    """runs/<task_id>/: dataset.csv, folds.csv, eligibility.csv, then task.json with the fingerprint."""
    folder = paths.run_dir(task_id)
    dataset_path = write_csv(out.dataset, folder / "dataset.csv")
    folds_path = write_csv(out.folds, folder / "folds.csv")
    write_csv(out.eligibility, folder / "eligibility.csv")
    dataset_sha, folds_sha = sha256_file(dataset_path), sha256_file(folds_path)
    task = cfg["tasks"][task_id]
    record = {
        **{k: provenance[k] for k in ("spec_version", "created_at", "data_commit", "raw_sha256", "code_commit")},
        "source": provenance["source"],
        "task_id": task_id,
        "target": task["target"],
        "unit": task["unit"],
        "requested_tasks": list(task_ids),
        "config": task_config(cfg, task_id),
        "element_dict_source": element_dict_source(elements),
        **out.info,
        "dataset_file": paths.rel_to_root(dataset_path),
        "folds_file": paths.rel_to_root(folds_path),
        "eligibility_file": paths.rel_to_root(folder / "eligibility.csv"),
        "dataset_sha256": dataset_sha,
        "folds_sha256": folds_sha,
        "data_manifest": manifest,
        "task_fingerprint": task_fingerprint(dataset_sha, folds_sha, out.info["feature_groups"], out.info["split"]),
    }
    write_json(record, folder / "task.json")
    return record


# ----------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    parser = base_parser("prepare", "Build the task data (groups, splits, features, coverage).")
    parser.add_argument("--source", choices=SOURCES, default="csv",
                        help="csv: normalize the fetched CSV (default); postgres: read the tables loaded by load_db")
    args = parser.parse_args(argv)
    setup_logging("prepare", args.log_level)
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
        with timed(log, f"prepare ({args.source})"):
            run(cfg, args.source, task_ids)
    except (DataVersionError, MissingDependencyError, NormalizeError, SqlCheckError) as exc:
        log.error("%s", exc)
        return 1
    except Exception as exc:
        if args.source != "postgres" or missing_db_dependencies():
            raise
        from .db import describe_error

        message = describe_error(exc)
        if message is None:
            raise
        log.error("%s", message)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
