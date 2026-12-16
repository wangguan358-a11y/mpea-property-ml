"""Joint evaluation of two properties (descriptive only; spec_version 2.2).

    python -m mpeaml.joint [--config FILE] [--tasks TASK ...] [--log-level LEVEL]

Every property has its own model, so the predictions for one alloy are made separately. This step
measures what that misses when two properties are read together, for the pairs of the `joint` block
(yield strength with elongation, and yield strength with tensile strength). It reads only
runs/deliverables.json (for evaluate_run_id) and runs/all_targets/predictions.csv, which must come from
one evaluate run of every task of the pairs (docs/development.md); it fits no model, re-runs no step and
feeds nothing back. The rules are in docs/design_decisions.md (Joint evaluation (descriptive)).

- Pairing: the same record_id predicted in both tasks with the same prediction_source (both development
  OOF, or both test). Records predicted on the development side of one task and the test side of the
  other are left out.
- Limits: the medians of the measured values of the paired development records; the test side uses the
  same limits.
- Probability that both properties reach their limits, per record, from the paired development
  residuals of the other compositions: `product` multiplies the two single-property shares (errors
  treated as independent), `paired` counts the residual pairs that reach both limits at once.
- Metrics per pair and side; intervals by resampling compositions (bootstrap percentile), a new
  numpy.random.default_rng(seed) for every pair and side. A side with fewer than `min_groups`
  compositions gets its counts only.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

from . import SPEC_VERSION, paths
from .cli import base_parser, close_logging, setup_logging, timed
from .config import ConfigError, resolve_config, select_tasks
from .evaluation import make_run_id, SOURCE_DEV_OOF, SOURCE_TEST
from .export import ALL_TARGETS_DIR, DELIVERABLES_FILE
from .fileio import (
    code_commit, now_iso, read_csv, read_json, sha256_file, software_versions, to_native, write_csv, write_json,
)

log = logging.getLogger("mpeaml.joint")  # not __name__: it is "__main__" under `python -m`

RESULT_FILE = "joint.json"                                              # runs/joint/
PAIRS_FILE = "joint_pairs.csv"
PREDICTIONS_FILE = "predictions.csv"                                    # runs/all_targets/
SIDES = {"development": SOURCE_DEV_OOF, "test": SOURCE_TEST}             # side -> prediction_source
PAIR_COLUMNS = ("pair", "side", "record_id", "group_id", "actual_a", "actual_b", "predicted_a", "predicted_b",
                "residual_a", "residual_b", "p_product", "p_paired", "both_observed")
MIN_RANK = 3                                                            # fewer rows: Spearman rho undefined


def folder():
    return paths.joint_dir()


def predictions_path():
    return paths.run_dir() / ALL_TARGETS_DIR / PREDICTIONS_FILE


def block_sha256(joint: Mapping) -> str:
    """sha256 of the resolved joint block (json.dumps with sort_keys, ensure_ascii=False), as bo.json
    records the bo block; change_log included."""
    text = json.dumps(to_native(dict(joint)), sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ pairing


def pair_records(predictions: pd.DataFrame, task_a: str, task_b: str) -> pd.DataFrame:
    """One row per record predicted in both tasks with the same prediction_source: record_id, group_id,
    prediction_source, actual_a/b, predicted_a/b, residual_a/b (actual - predicted)."""
    cols = ["record_id", "group_id", "prediction_source", "actual", "predicted"]
    a = predictions.loc[predictions["task_id"].eq(task_a), cols]
    b = predictions.loc[predictions["task_id"].eq(task_b), cols]
    out = a.merge(b, on=["record_id", "prediction_source"], suffixes=("_a", "_b"), validate="one_to_one")
    if not out["group_id_a"].eq(out["group_id_b"]).all():
        raise AssertionError(f"{task_a}/{task_b}: a record has different group_id in the two tasks (re-run prepare)")
    out = out.drop(columns="group_id_b").rename(columns={"group_id_a": "group_id"})
    for s in ("a", "b"):
        out[f"residual_{s}"] = out[f"actual_{s}"].astype(float) - out[f"predicted_{s}"].astype(float)
    return out.sort_values("record_id", kind="mergesort").reset_index(drop=True)


def joint_probabilities(pairs: pd.DataFrame, pool: pd.DataFrame, limits) -> pd.DataFrame:
    """P(both properties reach their limits) per row of `pairs`, from the residual pairs of `pool`.

    product: the two single-property shares multiplied (errors treated as independent).
    paired:  the share of residual pairs that reach both limits at once.
    Residual pairs of the row's own composition are left out.
    """
    residuals, group = pool[["residual_a", "residual_b"]].to_numpy(float), pool["group_id"].to_numpy()
    out = []
    for g, a, b in pairs[["group_id", "predicted_a", "predicted_b"]].itertuples(index=False):
        e = residuals[group != g]
        hit_a, hit_b = a + e[:, 0] >= limits[0], b + e[:, 1] >= limits[1]
        out.append((hit_a.mean() * hit_b.mean(), (hit_a & hit_b).mean()))
    return pd.DataFrame(out, columns=["p_product", "p_paired"], index=pairs.index)


# ------------------------------------------------------------------ statistics


def spearman(a, b) -> float | None:
    """Spearman rho (pandas, average ranks); None below MIN_RANK rows or when undefined."""
    a, b = pd.Series(a, dtype=float).reset_index(drop=True), pd.Series(b, dtype=float).reset_index(drop=True)
    if len(a) < MIN_RANK:
        return None
    rho = a.corr(b, method="spearman")
    return None if pd.isna(rho) else float(rho)


def interval(values, level: float) -> list[float] | None:
    """Percentile interval [low, high] of a bootstrap distribution (undefined draws ignored)."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(values, [tail, 100 - tail])
    return [float(low), float(high)]


def side_metrics(rows: pd.DataFrame, ordered: bool, min_groups: int, bootstrap: Mapping) -> dict:
    """The metrics of one pair on one side (rows with p_product, p_paired and both_observed). Counts only
    when the side has fewer than min_groups compositions."""
    n_groups = int(rows["group_id"].nunique())
    out: dict = {"n_records": int(len(rows)), "n_groups": n_groups}
    if n_groups < min_groups:
        out["counts_only"] = True
        out["reason"] = f"{n_groups} composition(s), fewer than joint.min_groups ({min_groups})"
        return out
    observed = rows["both_observed"].astype(float).to_numpy()
    p_product, p_paired = rows["p_product"].to_numpy(float), rows["p_paired"].to_numpy(float)
    share_observed = float(observed.mean())
    out.update({
        "counts_only": False,
        "rho_actual": spearman(rows["actual_a"], rows["actual_b"]),
        "rho_predicted": spearman(rows["predicted_a"], rows["predicted_b"]),
        "rho_residual": spearman(rows["residual_a"], rows["residual_b"]),
        "share_observed": share_observed,
        "share_product": float(p_product.mean()),
        "share_paired": float(p_paired.mean()),
        "diff_product": float(p_product.mean()) - share_observed,
        "diff_paired": float(p_paired.mean()) - share_observed,
        "brier_product": float(np.mean((p_product - observed) ** 2)),
        "brier_paired": float(np.mean((p_paired - observed) ** 2)),
        "rank_agreement": spearman(p_product, p_paired),
    })
    if ordered:
        out["n_order_violations"] = int((rows["predicted_a"] > rows["predicted_b"]).sum())
        out["n_order_violations_actual"] = int((rows["actual_a"] > rows["actual_b"]).sum())
    out.update(bootstrap_intervals(rows, bootstrap))
    return out


def bootstrap_intervals(rows: pd.DataFrame, bootstrap: Mapping) -> dict:
    """95% (bootstrap.level) intervals of rho_residual, diff_product and diff_paired: compositions drawn with
    replacement bootstrap.n times from a new default_rng(bootstrap.seed); the probabilities stay as computed."""
    rng = np.random.default_rng(int(bootstrap["seed"]))
    groups = rows["group_id"].to_numpy()
    labels = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in labels]
    ra, rb = rows["residual_a"].to_numpy(float), rows["residual_b"].to_numpy(float)
    observed = rows["both_observed"].astype(float).to_numpy()
    p_product, p_paired = rows["p_product"].to_numpy(float), rows["p_paired"].to_numpy(float)
    draws = np.full((int(bootstrap["n"]), 3), np.nan)
    for i in range(int(bootstrap["n"])):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(labels), size=len(labels))])
        rho = spearman(ra[idx], rb[idx])
        share = observed[idx].mean()
        draws[i] = (np.nan if rho is None else rho, p_product[idx].mean() - share, p_paired[idx].mean() - share)
    level = float(bootstrap["level"])
    return {"rho_residual_ci": interval(draws[:, 0], level), "diff_product_ci": interval(draws[:, 1], level),
            "diff_paired_ci": interval(draws[:, 2], level)}


# ------------------------------------------------------------------ one pair


def evaluate_pair(name: str, pair: Mapping, predictions: pd.DataFrame, cfg: Mapping) -> tuple[dict, pd.DataFrame]:
    """The record of one pair (limits, metrics per side) and its rows of joint_pairs.csv."""
    joint = cfg["joint"]
    task_a, task_b = pair["tasks"]
    paired = pair_records(predictions, task_a, task_b)
    paired = paired.loc[paired["prediction_source"].isin(SIDES.values())].reset_index(drop=True)
    dev = paired.loc[paired["prediction_source"].eq(SOURCE_DEV_OOF)]
    record = {"tasks": [task_a, task_b], "ordered": bool(pair["ordered"]),
              "units": [cfg["tasks"][task_a]["unit"], cfg["tasks"][task_b]["unit"]], "skipped": None}
    if dev.empty:
        record["skipped"] = "no record is predicted on the development side of both tasks"
        return record, pd.DataFrame(columns=list(PAIR_COLUMNS))
    limits = (float(np.median(dev["actual_a"].astype(float))), float(np.median(dev["actual_b"].astype(float))))
    record["limits"] = list(limits)
    probabilities = joint_probabilities(paired, dev, limits)
    paired = paired.join(probabilities)
    paired["both_observed"] = (paired["actual_a"] >= limits[0]) & (paired["actual_b"] >= limits[1])
    record["sides"] = {}
    for side, source in SIDES.items():
        rows = paired.loc[paired["prediction_source"].eq(source)]
        record["sides"][side] = side_metrics(rows, record["ordered"], int(joint["min_groups"]), joint["bootstrap"])
    side_of = {v: k for k, v in SIDES.items()}
    table = paired.assign(pair=name, side=paired["prediction_source"].map(side_of))[list(PAIR_COLUMNS)]
    return record, table


def skip_reason(pair: Mapping, task_ids: Iterable[str], deliverables: Mapping, predictions: pd.DataFrame) -> str | None:
    """Why a pair cannot be evaluated: a task not selected, not evaluated in the evaluate run of
    deliverables.json, or absent from predictions.csv. None when it can."""
    selected = set(task_ids)
    tasks = deliverables.get("tasks") or {}
    for task_id in pair["tasks"]:
        if task_id not in selected:
            return f"task {task_id} is not selected (--tasks)"
        if (tasks.get(task_id) or {}).get("status") != "evaluated":
            return (f"task {task_id} has no evaluation in evaluate run {deliverables.get('run_id')} "
                    "(runs/deliverables.json); joint reads one evaluate run of every task, it re-runs nothing")
        if not predictions["task_id"].eq(task_id).any():
            return f"task {task_id} has no row in runs/{ALL_TARGETS_DIR}/{PREDICTIONS_FILE}"
    return None


# ------------------------------------------------------------------ run


def run(cfg: Mapping, task_ids: Iterable[str] | None = None) -> dict:
    """Every configured pair whose tasks are selected and evaluated; writes runs/joint/ and returns joint.json."""
    task_ids = select_tasks(cfg, task_ids)
    deliverables_path, table_path = paths.run_dir() / DELIVERABLES_FILE, predictions_path()
    for path in (deliverables_path, table_path):
        if not path.is_file():
            raise FileNotFoundError(f"{paths.rel_to_root(path)} is missing: run `python -m mpeaml.evaluate` for every "
                                    "task first")
    deliverables = read_json(deliverables_path)
    predictions = read_csv(table_path)
    joint = cfg["joint"]
    evaluated = list(deliverables.get("requested_tasks") or [])
    left_out = [t for t in cfg["tasks"] if t not in evaluated]
    if left_out:
        log.warning("joint: evaluate run %s covered %s only (not %s): committed results need one evaluate run of "
                    "every task (docs/development.md)", deliverables.get("run_id"), ", ".join(evaluated) or "no task",
                    ", ".join(left_out))
    out_dir = folder()
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "spec_version": SPEC_VERSION, "run_id": make_run_id(), "created_at": now_iso(),
        "code_commit": code_commit(paths.ROOT), "config_name": cfg["config_name"],
        "config_sha256": block_sha256(joint), "data_commit": cfg["data"]["commit"],
        "evaluate_run_id": deliverables.get("run_id"), "evaluate_tasks": evaluated,
        "predictions_sha256": sha256_file(table_path),
        "settings": {"min_groups": int(joint["min_groups"]), "bootstrap": dict(joint["bootstrap"]),
                     "limit": "median of the paired development records", "pool": "paired development residuals, "
                     "own composition left out", "interval": "bootstrap percentile over compositions",
                     "rng": "numpy.random.default_rng(seed), new for every pair and side"},
        "pairs": {}, "change_log": to_native(joint["change_log"]), "software": software_versions(), "files": {},
    }
    tables = []
    for name, pair in joint["pairs"].items():
        why = skip_reason(pair, task_ids, deliverables, predictions)
        if why is not None:
            record["pairs"][name] = {"tasks": list(pair["tasks"]), "ordered": bool(pair["ordered"]), "skipped": why}
            log.info("joint: %s skipped: %s", name, why)
            continue
        with timed(log, f"joint: {name} ({' & '.join(pair['tasks'])})"):
            result, table = evaluate_pair(name, pair, predictions, cfg)
        record["pairs"][name] = result
        tables.append(table)
        if result["skipped"]:
            log.info("joint: %s skipped: %s", name, result["skipped"])
            continue
        for side, m in result["sides"].items():
            if m["counts_only"]:
                log.info("joint: %s %s: %d records, %d compositions (counts only)", name, side, m["n_records"],
                         m["n_groups"])
            else:
                log.info("joint: %s %s: %d records, %d compositions; rho residual %s; both observed %.3f, product "
                         "%.3f, paired %.3f; rank agreement %s", name, side, m["n_records"], m["n_groups"],
                         m["rho_residual"], m["share_observed"], m["share_product"], m["share_paired"],
                         m["rank_agreement"])
    pairs_table = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=list(PAIR_COLUMNS))
    path = write_csv(pairs_table, out_dir / PAIRS_FILE)
    record["files"][PAIRS_FILE] = {"rows": int(len(pairs_table)), "sha256": sha256_file(path)}
    write_json(to_native(record), out_dir / RESULT_FILE)
    log.info("joint: wrote %s", paths.rel_to_root(out_dir / RESULT_FILE))
    return record


def main(argv: list[str] | None = None) -> int:
    parser = base_parser("joint", "Joint evaluation of two properties (descriptive; reads saved predictions only).")
    args = parser.parse_args(argv)
    setup_logging("joint", args.log_level)
    try:
        try:
            cfg = resolve_config(args.config)
            task_ids = select_tasks(cfg, args.tasks)
        except ConfigError as exc:
            log.error("%s", exc)
            return 2
        try:
            with timed(log, "joint"):
                run(cfg, task_ids)
        except FileNotFoundError as exc:
            log.error("%s", exc)
            return 1
        return 0
    finally:
        close_logging()


if __name__ == "__main__":
    raise SystemExit(main())
