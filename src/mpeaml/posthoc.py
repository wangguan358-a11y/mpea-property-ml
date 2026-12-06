"""Post-hoc analyses added after the first results (2026-12-05), kept apart from the fixed protocol.

    python -m mpeaml.posthoc [--config FILE] [--tasks TASK ...] [--log-level LEVEL]

Reads the recorded results of prepare, train and evaluate and writes runs/posthoc/posthoc.json
and its tables. The rules are in docs/design_decisions.md (Post-hoc additions); none of them
selects, tunes or changes a result of train, evaluate or bo, and nothing here is used by them.

- Scaled reference (tasks whose base rule is reference_rt, i.e. ys_ht): prediction = the
  room-temperature value x the mean ratio y / base_y of the development records. In CV the ratio
  comes from the training folds only (the saved folds and repeats of selection); for the test set
  it comes from all development records.
- hv records excluded only because their test temperature is blank: listed for checking against
  the sources, then added as room temperature (after removing those whose composition is in an hv
  test group) to score the locked hv scheme by composition-grouped CV. The test records are never
  used, and missing_temperature_as_rt is not changed.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

from . import SPEC_VERSION, paths
from .cli import base_parser, close_logging, setup_logging, timed
from .config import ConfigError, resolve_config, select_tasks
from .evaluation import make_run_id
from .features import build_features, feature_inputs
from .fileio import code_commit, now_iso, read_csv, read_json, sha256_file, to_native, write_csv, write_json
from .models import oof_predict
from .prepare import enrich_records, read_source
from .selection import sample_sd
from .splits import fold_indices, n_folds_for, repeated_group_folds
from .tasks import build_task_records

log = logging.getLogger("mpeaml.posthoc")  # not __name__: it is "__main__" under `python -m`

RESULT_FILE = "posthoc.json"                                            # runs/posthoc/
BLANK_TEMPERATURE_FILE = "hv_blank_temperature_records.csv"
BLANK_TEMPERATURE_TASK = "hv"
BLANK_TEMPERATURE_REASON = "condition_missing"   # hv selects on the temperature only, so this is a blank temperature
BLANK_TEMPERATURE_COLUMNS = ("record_id", "doi", "formula", "comp_key", "processing", "y")
SCALED_REFERENCE_RULE = "reference_rt"


def folder():
    return paths.run_dir() / "posthoc"


def _task_files(task_id: str) -> tuple[dict, pd.DataFrame, dict | None]:
    """task.json, dataset.csv and selection.json (None before train) of one task."""
    run = paths.run_dir(task_id)
    info = read_json(run / "task.json")
    dataset = read_csv(paths.from_root(info["dataset_file"]))
    selection = read_json(run / "selection.json") if (run / "selection.json").is_file() else None
    return info, dataset, selection


def scaled_reference(dataset: pd.DataFrame, folds: pd.DataFrame, n_reps: int) -> dict:
    """CV and test MAE of base_y x mean(y / base_y): the ratio from the training folds of each saved
    partition in CV, from all development records for the test set."""
    dev = dataset.loc[dataset["role"].eq("dev")].reset_index(drop=True)
    test = dataset.loc[dataset["role"].eq("test")]
    y, base = dev["y"].to_numpy(dtype=float), dev["base_y"].to_numpy(dtype=float)
    fold_mae = []
    for rep in range(n_reps):
        for train, val in fold_indices(dev["record_id"], folds, rep):
            ratio = float(np.mean(y[train] / base[train]))
            fold_mae.append(float(np.mean(np.abs(y[val] - ratio * base[val]))))
    ratio = float(np.mean(y / base))
    out = {"ratio_dev": ratio, "cv_mae_mean": float(np.mean(fold_mae)), "cv_mae_std": sample_sd(fold_mae),
           "n_folds": len(fold_mae), "n_reps": n_reps, "test_mae": None, "n_test_records": int(len(test))}
    if len(test):
        pred = ratio * test["base_y"].to_numpy(dtype=float)
        out["test_mae"] = float(np.mean(np.abs(test["y"].to_numpy(dtype=float) - pred)))
    return out


def blank_temperature_sensitivity(cfg: Mapping, info: Mapping, dataset: pd.DataFrame,
                                  selection: Mapping) -> tuple[dict, pd.DataFrame]:
    """The hv records excluded only for a blank test temperature, and the CV of the locked scheme
    with them counted as room temperature (compositions of the test groups removed first)."""
    task_id = info["task_id"]
    data = read_source(cfg, "csv")
    records, _ = enrich_records(data.tables, cfg)
    main = build_task_records(records, task_id, cfg)
    if set(main.eligible["record_id"]) != set(dataset["record_id"]):
        raise AssertionError(f"{task_id}: rebuilt eligible records differ from dataset.csv (re-run prepare)")
    as_rt = copy.deepcopy(dict(cfg))
    as_rt["missing_temperature_as_rt"] = {task_id: True}
    sens = build_task_records(records, task_id, as_rt)

    excluded_ids = main.eligibility.loc[main.eligibility["exclusion_reasons"].eq(BLANK_TEMPERATURE_REASON), "record_id"]
    excluded = records.loc[records["record_id"].isin(set(excluded_ids))]
    if excluded["test_temperature"].notna().any():
        raise AssertionError(f"{task_id}: a record excluded as {BLANK_TEMPERATURE_REASON} has a test temperature")
    listed = excluded.assign(y=excluded[cfg["tasks"][task_id]["target"]])[list(BLANK_TEMPERATURE_COLUMNS)]

    test_keys = set(dataset.loc[dataset["role"].eq("test"), "comp_key"])
    eligible = sens.eligible
    dev = eligible.loc[~eligible["comp_key"].isin(test_keys)].reset_index(drop=True)
    dev["group_id"] = dev["record_id"].map(records.set_index("record_id")["group_id"]).astype("int64")
    added = dev.loc[~dev["record_id"].isin(set(dataset["record_id"]))]

    scheme = selection["scheme"]
    features = build_features(dev, data.tables["record_elements"], data.tables["elements"],
                              feature_inputs(cfg["tasks"][task_id], cfg, data.tables["elements"]))
    X, y, groups = features[scheme["columns"]], dev["y"].to_numpy(dtype=float), dev["group_id"].to_numpy()
    split = cfg["split"]
    n_folds = n_folds_for(len(np.unique(groups)), split["max_folds"])
    partitions = repeated_group_folds(groups, n_folds, split["cv_repeats"], split["random_state"])
    n_reps = min(int(cfg["modeling"]["repeats"]), partitions.n_unique_partitions)
    fold_mae = []
    for assignment in partitions.assignments[:n_reps]:
        folds = [(np.flatnonzero(assignment != k), np.flatnonzero(assignment == k)) for k in range(n_folds)]
        fold_mae += oof_predict(scheme, X, y, None, groups, folds)["fold_mae"]
    main_dev = dataset.loc[dataset["role"].eq("dev")]
    lost = sens.eligibility.loc[sens.eligibility["record_id"].isin(set(main_dev["record_id"]) - set(dev["record_id"]))]
    out = {
        "scheme_id": selection["scheme_id"],
        "excluded": {"n_records": int(len(listed)), "n_dois": int(listed["doi"].nunique()),
                     "n_in_test_compositions": int(listed["comp_key"].isin(test_keys).sum())},
        "main": {"n_records": int(len(main_dev)), "n_groups": int(main_dev["group_id"].nunique()),
                 "cv_mae_mean": selection["cv_metrics"]["mae_mean"], "cv_mae_std": selection["cv_metrics"]["mae_std"]},
        "sensitivity": {"n_records": int(len(dev)), "n_groups": int(len(np.unique(groups))),
                        "n_added": int(len(added)), "n_new_groups": int(added["group_id"].nunique()),
                        "n_main_dev_missing": int(len(lost)),
                        "n_main_dev_merged_into_added": int(lost["merged_into"].isin(set(added["record_id"])).sum()),
                        "n_folds": n_folds, "n_reps": n_reps, "cv_mae_mean": float(np.mean(fold_mae)),
                        "cv_mae_std": sample_sd(fold_mae), "n_cv_folds": len(fold_mae)},
    }
    return out, listed.reset_index(drop=True)


def run(cfg: Mapping, task_ids: Iterable[str] | None = None) -> dict:
    """Every post-hoc analysis whose task is selected and trained; returns posthoc.json."""
    task_ids = select_tasks(cfg, task_ids)
    out_dir = folder()
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "spec_version": SPEC_VERSION, "data_commit": cfg["data"]["commit"], "code_commit": code_commit(paths.ROOT),
        "config_name": cfg["config_name"], "created_at": now_iso(), "run_id": make_run_id(),
        "scaled_reference": {}, "blank_temperature": None, "files": {},
    }
    for task_id in task_ids:
        info, dataset, selection = _task_files(task_id)
        if (info.get("base_rule") or {}).get("rule") != SCALED_REFERENCE_RULE or selection is None:
            continue
        folds = read_csv(paths.from_root(info["folds_file"]))
        result = scaled_reference(dataset, folds, int(selection["n_reps"]))
        record["scaled_reference"][task_id] = {"task_fingerprint": info["task_fingerprint"], **result}
        log.info("posthoc: %s scaled reference (ratio %.4g): CV MAE %.4g ± %.3g, test MAE %s", task_id,
                 result["ratio_dev"], result["cv_mae_mean"], result["cv_mae_std"] or 0.0, result["test_mae"])
    if BLANK_TEMPERATURE_TASK in task_ids:
        info, dataset, selection = _task_files(BLANK_TEMPERATURE_TASK)
        if selection is not None:
            with timed(log, f"posthoc: {BLANK_TEMPERATURE_TASK} blank test temperature as room temperature"):
                result, listed = blank_temperature_sensitivity(cfg, info, dataset, selection)
            path = write_csv(listed, out_dir / BLANK_TEMPERATURE_FILE)
            record["files"][BLANK_TEMPERATURE_FILE] = {"rows": len(listed), "sha256": sha256_file(path)}
            record["blank_temperature"] = {"task_id": BLANK_TEMPERATURE_TASK, "task_fingerprint": info["task_fingerprint"],
                                           **result}
            s = result["sensitivity"]
            log.info("posthoc: %s %d record(s) excluded for a blank temperature (%d publication(s)); with them as room "
                     "temperature: CV MAE %.4g ± %.3g on %d records (main %.4g)", BLANK_TEMPERATURE_TASK,
                     result["excluded"]["n_records"], result["excluded"]["n_dois"], s["cv_mae_mean"],
                     s["cv_mae_std"] or 0.0, s["n_records"], result["main"]["cv_mae_mean"])
    write_json(to_native(record), out_dir / RESULT_FILE)
    log.info("posthoc: wrote %s", paths.rel_to_root(out_dir / RESULT_FILE))
    return record


def main(argv: list[str] | None = None) -> int:
    parser = base_parser("posthoc", "Post-hoc analyses added after the first results (not used for selection or the check).")
    args = parser.parse_args(argv)
    setup_logging("posthoc", args.log_level)
    try:
        try:
            cfg = resolve_config(args.config)
            task_ids = select_tasks(cfg, args.tasks)
        except ConfigError as exc:
            log.error("%s", exc)
            return 2
        with timed(log, "posthoc"):
            run(cfg, task_ids)
        return 0
    finally:
        close_logging()


if __name__ == "__main__":
    raise SystemExit(main())
