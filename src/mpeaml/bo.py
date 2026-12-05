"""Retrospective Bayesian-optimization simulation.

    python -m mpeaml.bo [--config FILE] [--tasks TASK ...] [--log-level LEVEL]

Reads runs/<bo.task>/task.json and dataset.csv (checked as in train), builds
the candidate pool of the bo block, runs the strategies and writes runs/bo/<task_id>/.
No model or result of train / evaluate is read, and nothing is fed back to them. When the task is not ready, only bo.json with the status is written (no pseudo
results). Needs the optional bo dependencies: pip install -r requirements-bo.txt.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from pathlib import Path

from . import SPEC_VERSION, paths
from .bo_sim import (
    BO_SOFTWARE,
    ET_STRATEGY,
    INSTALL_HINT,
    OUTPUT_FILES,
    RESULT_FILE,
    RULE_STRATEGIES,
    Oracle,
    build_bo_pool,
    config_sha256,
    lengthscale_summary,
    missing_bo_dependencies,
    planned_fits,
    pool_feature_columns,
    publication_counts,
    publication_summary,
    run_simulation,
    summarize_bo,
    trajectory_table,
)
from .cli import base_parser, close_logging, format_seconds, setup_logging, timed
from .config import ConfigError, resolve_config, select_tasks
from .evaluation import make_run_id
from .fileio import code_commit, now_iso, read_csv, read_json, sha256_file, software_versions, to_native, write_csv, write_json
from .models import full_params
from .train import check_task_inputs

log = logging.getLogger("mpeaml.bo")  # not __name__: it is "__main__" under `python -m`


def _base_record(cfg: Mapping, task_id: str) -> dict:
    bo = cfg["bo"]
    return {
        "spec_version": SPEC_VERSION, "data_commit": cfg["data"]["commit"], "code_commit": code_commit(paths.ROOT),
        "config_name": cfg["config_name"], "created_at": now_iso(), "run_id": make_run_id(), "task_id": task_id,
        "task_fingerprint": None, "status": None, "reason": None, "problems": [],
        "config": to_native(dict(bo)), "config_sha256": config_sha256(bo), "change_log": to_native(bo["change_log"]),
    }


def _clear_outputs(folder: Path) -> None:
    """Remove the CSVs of an earlier run, so a status-only bo.json never sits next to old results."""
    for name in OUTPUT_FILES.values():
        (folder / name).unlink(missing_ok=True)


def _status_only(folder: Path, record: dict, status: str, reason: str, problems: Iterable[str] = ()) -> dict:
    _clear_outputs(folder)
    record.update(status=status, reason=reason, problems=list(problems))
    write_json(record, folder / RESULT_FILE)
    log.warning("bo: %s - %s (only %s written)", status, reason, paths.rel_to_root(folder / RESULT_FILE))
    for problem in record["problems"]:
        log.warning("  - %s", problem)
    return record


def run(cfg: Mapping, task_ids: Iterable[str] | None = None) -> dict:
    """The simulation of the bo block; returns the bo.json record (status "skipped" without a file
    when bo.task is not among `task_ids`)."""
    bo = cfg["bo"]
    task_id = bo["task"]
    if task_id not in select_tasks(cfg, task_ids):
        log.info("bo: bo.task %s is not among the selected tasks; nothing to do", task_id)
        return {"status": "skipped", "task_id": task_id}
    folder = paths.bo_dir(task_id)
    folder.mkdir(parents=True, exist_ok=True)
    record = _base_record(cfg, task_id)

    info_path = paths.run_dir(task_id) / "task.json"
    if not info_path.is_file():
        return _status_only(folder, record, "not_ready", f"runs/{task_id}/task.json is missing (run prepare first)")
    info = read_json(info_path)
    record["task_fingerprint"] = info.get("task_fingerprint")
    if not info.get("modeling_ready"):
        return _status_only(folder, record, "not_ready", f"task {task_id} is not ready: {info.get('readiness_reason')}")
    problems = check_task_inputs(task_id, info, cfg)
    if problems:
        return _status_only(folder, record, "input_check_failed",
                            "input files do not match task.json or the config (re-run prepare with this config)",
                            problems)
    features = pool_feature_columns(info["feature_groups"], bo["feature_version"], bo["fixed"])
    if features is None:
        return _status_only(folder, record, "not_ready",
                            f"feature version {bo['feature_version']} is not available for task {task_id}")

    dataset = read_csv(paths.from_root(info["dataset_file"]))
    rules = {s: RULE_STRATEGIES[s] for s in bo["strategies"] if s in RULE_STRATEGIES}
    pool = build_bo_pool(dataset, features, bo["fixed"], bo["top_pct"], bo["aggregate"],
                         extra=[column for column, _ in rules.values()])
    rule_keys = {s: sign * pool.table[column].to_numpy(dtype=float) for s, (column, sign) in rules.items()}
    et_params = full_params("ExtraTrees", cfg["modeling"], bo["seed"]) if ET_STRATEGY in bo["strategies"] else None
    roles = pool.records_by_role
    log.info("bo: pool of %s under %s: %d record(s) (%s), %d composition(s), %d excluded, N = %d candidates, "
             "%d feature(s); targets: top %.1f%% -> K = %d (K_actual %d), threshold %.4g, max %.4g",
             task_id, bo["fixed"], pool.n_records, ", ".join(f"{k} {v}" for k, v in roles.items()),
             pool.n_compositions, len(pool.excluded), pool.n, len(pool.features), bo["top_pct"], pool.top["K"],
             pool.top["K_actual"], pool.top["threshold"], pool.top["y_max"])
    if pool.dropped_constant:
        log.info("bo: constant over the pool, dropped: %s", ", ".join(pool.dropped_constant))
    if pool.n < bo["budget"]:
        return _status_only(folder, record, "not_ready",
                            f"the pool has {pool.n} candidates, fewer than bo.budget ({bo['budget']})")

    fits = planned_fits(bo["strategies"], bo["n_seeds"], bo["n_init"], bo["budget"])
    log.info("bo: strategies %s, %d seed(s), n_init %d, budget %d: planned GP fits %d (each on at most %d points, "
             "%d dimension(s))", ", ".join(bo["strategies"]), bo["n_seeds"], bo["n_init"], bo["budget"], fits,
             bo["budget"] - 1, len(pool.features))
    sim = run_simulation(
        pool.X, Oracle(pool.table["y_oracle"].to_numpy(dtype=float)), strategies=bo["strategies"],
        n_init=bo["n_init"], budget=bo["budget"], n_seeds=bo["n_seeds"], seed=bo["seed"],
        acq_mc_samples=bo["acq_mc_samples"], features=pool.features, rule_keys=rule_keys, et_params=et_params,
        logger=log,
    )
    trajectories = trajectory_table(sim.raw, pool.table)
    results = summarize_bo(trajectories, n_candidates=pool.n, n_top=pool.top["K_actual"], budget=bo["budget"],
                           report_at=bo["report_at"], strategies=bo["strategies"])
    dropped = [r for r in bo["report_at"] if r > bo["budget"]]
    if dropped:
        log.info("bo: report_at values above the budget are not shown: %s", ", ".join(map(str, dropped)))

    tables = {
        "pool": pool.table, "excluded": pool.excluded, "trajectories": trajectories, "summary": results["summary"],
        "paired": results["paired"], "lengthscales": sim.hyperparameters,
    }
    files = {}
    for key, name in OUTPUT_FILES.items():
        path = write_csv(tables[key], folder / name)
        files[name] = {"rows": len(tables[key]), "sha256": sha256_file(path)}
    record.update({
        "status": "completed", "reason": None,
        "pool": pool.summary(),
        "features": pool.features, "scaling": pool.scaling, "dropped_constant": pool.dropped_constant,
        "report_points": results["points"], "strategy_summary": results["strategies"],
        "analytic_random": results["analytic"], "explore_vs_exploit": results["explore_vs_exploit"],
        "init_hit_seeds": results["init_hit_seeds"], "surrogate_comparison": results["surrogate_comparison"],
        "et_params": None if et_params is None else {**et_params, "random_state": "GP fit seed of each step"},
        "publications": publication_summary(publication_counts(trajectories, pool.table), pool.table,
                                            bo["strategies"]),
        "rules": {s: {"column": column, "order": "highest first" if sign > 0 else "lowest first"}
                  for s, (column, sign) in rules.items()},
        "lengthscale_median": lengthscale_summary(sim.hyperparameters),
        "software": software_versions(BO_SOFTWARE),
        "n_fits": sim.n_fits, "n_fit_warnings": sum(sim.fit_warnings.values()), "fit_warnings": sim.fit_warnings,
        "elapsed_s": round(sim.elapsed_s, 1), "files": files,
    })
    write_json(to_native(record), folder / RESULT_FILE)
    for s in results["strategies"]:
        log.info("bo: %-10s n_top_found@%d mean %.2f, found_any %.2f, n_to_match_random %s", s["strategy"],
                 bo["budget"], s["n_top_found_mean"], s["found_any_rate"], s["n_to_match_random"])
    log.info("bo: random selection, analytic expectation at %d: %.2f; %d GP fit(s), %d warning(s), %s; wrote %s",
             bo["budget"], results["analytic"]["target_n_top_found"], sim.n_fits, record["n_fit_warnings"],
             format_seconds(sim.elapsed_s), paths.rel_to_root(folder))
    return record


def main(argv: list[str] | None = None) -> int:
    parser = base_parser("bo", "Retrospective Bayesian-optimization simulation.")
    args = parser.parse_args(argv)
    setup_logging("bo", args.log_level)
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
    if cfg["bo"]["task"] in task_ids:
        missing = missing_bo_dependencies()
        if missing:
            log.error("bo needs the optional package(s) %s. Install them with:\n  %s", ", ".join(missing), INSTALL_HINT)
            return 1
    try:
        with timed(log, "bo"):
            record = run(cfg, task_ids)
    except Exception:
        log.exception("bo stopped by an error")
        raise
    return 1 if record["status"] == "input_check_failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
