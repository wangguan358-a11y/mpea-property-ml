"""Run the whole pipeline in the order.

    python -m mpeaml.run_all [--source {csv,postgres}] [--config FILE] [--tasks TASK ...] [--notebooks]

fetch -> (load_db, with --source postgres) -> prepare -> train -> evaluate -> predict (the
example input, --no-log) -> bo -> posthoc (analyses added after the first results; they read the results
and feed nothing back) -> joint (two properties read together from the saved predictions; descriptive)
-> external (the registered external validation of the locked model) -> report
-> notebooks (with --notebooks). The bo step
needs the optional bo dependencies; without them it is skipped with the install command, and
the results then lack BO, so they must not be committed. The external step runs only when
external.enabled is true, its task is selected and docs/external_registration.json exists; otherwise
it is skipped and the log says why (registering is a separate, committed step: docs/development.md). Each step runs as
`python -m mpeaml.<step>` in its own process from the repository root, so the steps pass
results through files only, exactly as when they are run by hand, and each keeps its own log
in runs/logs/. The elapsed time of every step is shown; when a step fails, run_all stops and
prints the commands to resume from that step.

The README results block is updated only with the production config (configs/default.yaml):
results of other configs are not committed. Outside a git checkout (the Docker image) the README
is not updated either, and the run still completes.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from . import paths
from .bo_sim import INSTALL_HINT, missing_bo_dependencies
from .cli import base_parser, close_logging, format_seconds, setup_logging
from .config import ConfigError, find_config, resolve_config, select_tasks
from .external import skip_reason as external_skip_reason
from .extras import DB_INSTALL_HINT, missing_db_dependencies
from .fileio import code_commit, git_code_commit
from .prepare import SOURCES
from .reporting import EXAMPLE_PREDICTIONS, PRODUCTION_CONFIG

log = logging.getLogger("mpeaml.run_all")  # not __name__: it is "__main__" under `python -m`

EXAMPLE_INPUT = "examples/new_alloys.csv"
NOTEBOOK_DIR = "notebooks"


@dataclass(frozen=True)
class Step:
    name: str
    args: tuple[str, ...]            # arguments after `python`

    def command(self) -> list[str]:
        return [sys.executable, *self.args]

    def display(self) -> str:
        return subprocess.list2cmdline(["python", *self.args])


def _module(step: str, *args: str) -> tuple[str, ...]:
    return ("-m", f"mpeaml.{step}", *args)


def notebooks(root: Path) -> list[Path]:
    """The display notebooks in run order (00_..., 01_..., ...)."""
    folder = root / NOTEBOOK_DIR
    return sorted(folder.glob("*.ipynb")) if folder.is_dir() else []


def plan(source: str, config: str | None, tasks: list[str] | None, log_level: str, *, update_readme: bool,
         run_notebooks: bool, root: Path, with_bo: bool = True, with_external: bool = True) -> list[Step]:
    """The steps with their arguments (paths relative to the repository root);
    `with_bo=False` leaves out the bo step (optional dependencies not installed), `with_external=False`
    the external step (disabled, its task not selected, or not registered)."""
    common: list[str] = []
    if config:
        common += ["--config", config]
    if tasks:
        common += ["--tasks", *tasks]
    common += ["--log-level", log_level]
    steps = [Step("fetch", _module("fetch", *common))]
    if source == "postgres":
        steps.append(Step("load_db", _module("load_db", *common)))
    steps += [
        Step("prepare", _module("prepare", "--source", source, *common)),
        Step("train", _module("train", *common)),
        Step("evaluate", _module("evaluate", *common)),
        Step("predict", _module("predict", "--input", EXAMPLE_INPUT, "--output",
                                f"predictions/{EXAMPLE_PREDICTIONS}", "--no-log", *common)),
        *([Step("bo", _module("bo", *common))] if with_bo else []),
        Step("posthoc", _module("posthoc", *common)),
        Step("joint", _module("joint", *common)),
        *([Step("external", _module("external", *common))] if with_external else []),
        Step("report", _module("report", *(["--update-readme"] if update_readme else []), *common)),
    ]
    if run_notebooks:
        files = [p.relative_to(root).as_posix() for p in notebooks(root)]
        if files:
            steps.append(Step("notebooks", ("-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                                            *files)))
    return steps


def run_steps(steps: list[Step], root: Path) -> int:
    """Run the steps in order from `root`; stop at the first failure. Returns its exit code."""
    env = {**os.environ, paths.ROOT_ENV: str(root)}      # children use the same ROOT
    durations = []
    total = time.perf_counter()
    for i, step in enumerate(steps):
        log.info("[%d/%d] %s: %s", i + 1, len(steps), step.name, step.display())
        start = time.perf_counter()
        code = subprocess.run(step.command(), cwd=root, env=env, check=False).returncode
        elapsed = time.perf_counter() - start
        durations.append((step.name, elapsed))
        if code != 0:
            log.error("[%d/%d] %s failed with exit code %d after %s", i + 1, len(steps), step.name, code,
                      format_seconds(elapsed))
            log.error("run_all stopped at '%s'. See runs/logs/%s_*.log, fix the cause, then resume from this step "
                      "(from the repository root):\n%s", step.name, step.name,
                      "\n".join(f"  {s.display()}" for s in steps[i:]))
            return code
        log.info("[%d/%d] %s done in %s", i + 1, len(steps), step.name, format_seconds(elapsed))
    log.info("run_all finished in %s (%s)", format_seconds(time.perf_counter() - total),
             ", ".join(f"{name} {format_seconds(s)}" for name, s in durations))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = base_parser("run_all", "Run every pipeline step in order.")
    parser.add_argument("--source", choices=SOURCES, default="csv", help="data source of prepare (default: csv)")
    parser.add_argument("--notebooks", action="store_true",
                        help="also execute the notebooks in place (jupyter nbconvert --execute --inplace)")
    args = parser.parse_args(argv)
    setup_logging("run_all", args.log_level)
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
    root = paths.ROOT
    production = cfg["config_name"] == PRODUCTION_CONFIG
    in_git = git_code_commit(root) is not None
    if not production:
        log.info("config '%s' is not the production config: the README results block is not updated, and the "
                 "reports and figures written now must not be committed", cfg["config_name"])
    elif not in_git:
        log.warning("the repository root is not a git checkout (Docker, for example): the README blocks are not "
                    "updated, and the reports and figures written now are for checking, not for committing "
                    "(committed results come from a git checkout; code_commit: %s)",
                    code_commit(root) or "unrecorded")
    if args.notebooks and not notebooks(root):
        log.warning("--notebooks: no notebook in %s/; the notebook step is skipped", NOTEBOOK_DIR)
    config = None
    if args.config:
        found = find_config(args.config)          # as the steps would find it (CWD, then ROOT)
        config = found.relative_to(root).as_posix() if found.is_relative_to(root) else str(found)
    if args.source == "postgres" and missing_db_dependencies():
        log.error("--source postgres needs the optional package(s) %s. Install them with\n  %s",
                  ", ".join(missing_db_dependencies()), DB_INSTALL_HINT)
        return 2
    missing = missing_bo_dependencies()
    if missing:
        log.warning("the optional bo dependencies are not installed (%s): the bo step (retrospective BO "
                    "simulation) is skipped. Install them with\n  %s\nthen run `python -m mpeaml.bo` "
                    "and `python -m mpeaml.report`. Committed results must include BO.",
                    ", ".join(missing), INSTALL_HINT)
    skip_external = external_skip_reason(cfg, task_ids)
    if skip_external:
        log.info("the external step (external validation EV1) is skipped: %s", skip_external)
    steps = plan(args.source, config, args.tasks, args.log_level, update_readme=production and in_git,
                 run_notebooks=args.notebooks, root=root, with_bo=not missing, with_external=skip_external is None)
    log.info("steps: %s", " -> ".join(s.name for s in steps))
    return run_steps(steps, root)


if __name__ == "__main__":
    raise SystemExit(main())
