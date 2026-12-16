"""Loading the saved step results (CSV and JSON only) into `Results` and `TaskResult`."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .. import SPEC_VERSION, paths
from ..bo_sim import OUTPUT_FILES as BO_FILES, RESULT_FILE as BO_RESULT_FILE, config_sha256
from ..export import DELIVERABLES_FILE
from ..external import (
    ALLOYS_FILE as EXTERNAL_ALLOYS_FILE, block_sha256, BOOTSTRAP_FILE as EXTERNAL_BOOTSTRAP_FILE,
    folder as external_folder, REGISTRATION_FILE, registration_path, RESULT_FILE as EXTERNAL_RESULT_FILE,
    ROWS_FILE as EXTERNAL_ROWS_FILE,
)
from ..joint import (
    block_sha256 as joint_block_sha256, folder as joint_folder, PAIRS_FILE as JOINT_PAIRS_FILE,
    predictions_path as joint_predictions_path, RESULT_FILE as JOINT_RESULT_FILE,
)
from ..posthoc import folder as posthoc_folder, RESULT_FILE as POSTHOC_FILE
from ..fileio import read_csv, read_json, sha256_file
from .text import EXAMPLE_PREDICTIONS


def _read_json(path: Path) -> dict | None:
    return read_json(path) if path.is_file() else None


def _read_table(path: Path) -> pd.DataFrame | None:
    return read_csv(path) if path.is_file() else None


@dataclass
class TaskResult:
    """task.json, selection.json, evaluation.json and the deliverables entry of one task.

    selection.json is kept only when its task_fingerprint matches task.json, and
    evaluation.json only when its run_id is the run in runs/deliverables.json (older files are
    listed in `stale`)."""

    task_id: str
    target: str
    unit: str
    info: dict | None = None
    selection: dict | None = None
    evaluation: dict | None = None
    deliverable: dict | None = None
    stale: list[str] = field(default_factory=list)
    _tables: dict = field(default_factory=dict, repr=False)

    @property
    def prepared(self) -> bool:
        return self.info is not None

    @property
    def ready(self) -> bool:
        return bool(self.info and self.info.get("modeling_ready"))

    @property
    def trained(self) -> bool:
        return self.selection is not None

    @property
    def evaluated(self) -> bool:
        return self.evaluation is not None and self.evaluation.get("status") == "evaluated"

    @property
    def scope(self) -> str | None:
        return None if self.info is None else self.info.get("evaluation_scope")

    @property
    def has_test(self) -> bool:
        return self.evaluated and self.evaluation.get("test") is not None

    @property
    def floor_control(self) -> str | None:
        return None if self.selection is None else self.selection["floor_control"]

    def table(self, name: str) -> pd.DataFrame | None:
        """runs/<task_id>/tables/<name>.csv (cached); None when absent."""
        if name not in self._tables:
            self._tables[name] = _read_table(paths.run_dir(self.task_id) / "tables" / f"{name}.csv")
        return self._tables[name]

    def dataset(self) -> pd.DataFrame | None:
        """Every eligible record of runs/<task_id>/dataset.csv (cached)."""
        if "__dataset" not in self._tables:
            path = paths.from_root(self.info["dataset_file"]) if self.info else None
            self._tables["__dataset"] = read_csv(path) if path is not None and path.is_file() else None
        return self._tables["__dataset"]

    def dev(self) -> pd.DataFrame | None:
        """Development records only (EDA part B)."""
        data = self.dataset()
        return None if data is None else data.loc[data["role"].eq("dev")].reset_index(drop=True)

    def pending_reason(self) -> str:
        """Why the task has no result at the next step (for report tables)."""
        if not self.prepared:
            return "no task.json (prepare has not run)"
        if not self.ready:
            reason = self.info.get("readiness_reason")
            return f"not modeled ({reason})"
        if not self.trained:
            return "no selection.json (train has not run)"
        if self.deliverable is not None and self.deliverable.get("status") != "evaluated":
            status, reason = self.deliverable.get("status"), self.deliverable.get("reason")
            return f"{status}: {reason}"
        return "evaluate has not run"


@dataclass
class BoResult:
    """runs/bo/<task_id>/bo.json and its tables. The record is shown only when it was
    made with the current bo config and task data; otherwise the reasons are in `stale`."""

    task_id: str
    record: dict | None = None
    stale: list[str] = field(default_factory=list)
    _tables: dict = field(default_factory=dict, repr=False)

    @property
    def folder(self) -> Path:
        return paths.bo_dir(self.task_id)

    @property
    def status(self) -> str | None:
        return None if self.record is None else self.record.get("status")

    @property
    def completed(self) -> bool:
        return self.status == "completed" and not self.stale

    def table(self, key: str) -> pd.DataFrame | None:
        """One of the CSVs by key (pool, excluded, trajectories, summary, paired,
        lengthscales); None when the run did not complete."""
        if not self.completed:
            return None
        if key not in self._tables:
            self._tables[key] = _read_table(self.folder / BO_FILES[key])
        return self._tables[key]

    def strategy(self, name: str) -> dict | None:
        return next((s for s in (self.record or {}).get("strategy_summary", []) if s["strategy"] == name), None)


def load_bo(cfg: Mapping) -> BoResult:
    """The BO record of the config's bo.task. Stale when it was made with another bo block,
    spec_version or task data, or when its tables changed after it was written."""
    task_id = cfg["bo"]["task"]
    result = BoResult(task_id)
    record = _read_json(result.folder / BO_RESULT_FILE)
    if record is None:
        return result
    result.record = record
    if record.get("spec_version") != SPEC_VERSION:
        result.stale.append(f"bo.json spec_version {record.get('spec_version')} is not {SPEC_VERSION}")
    if record.get("config_sha256") != config_sha256(cfg["bo"]):
        result.stale.append(f"bo.json was made with another bo config ({record.get('config_name')}); "
                            "re-run `python -m mpeaml.bo` with this config")
    info = _read_json(paths.run_dir(task_id) / "task.json")
    if record.get("task_fingerprint") != (info or {}).get("task_fingerprint"):
        result.stale.append(f"bo.json task_fingerprint differs from runs/{task_id}/task.json")
    for name, entry in (record.get("files") or {}).items():
        path = result.folder / name
        if not path.is_file() or sha256_file(path) != entry.get("sha256"):
            result.stale.append(f"{name} differs from the sha256 in bo.json")
    return result


EXTERNAL_TABLES = {"alloys": EXTERNAL_ALLOYS_FILE, "rows": EXTERNAL_ROWS_FILE, "bootstrap": EXTERNAL_BOOTSTRAP_FILE}


@dataclass
class ExternalResult:
    """docs/external_registration.json and runs/external/external.json (external validation EV1). The
    record is shown only when it was made under the current registration, external block (change_log
    included), task data and locked model, and its tables are unchanged; otherwise the reasons are in
    `stale`."""

    enabled: bool
    task_id: str
    registration: dict | None = None
    registration_sha256: str | None = None
    record: dict | None = None
    stale: list[str] = field(default_factory=list)
    _tables: dict = field(default_factory=dict, repr=False)

    @property
    def registered(self) -> bool:
        return self.registration is not None

    @property
    def current(self) -> bool:
        return self.enabled and self.registered and self.record is not None and not self.stale

    def table(self, key: str) -> pd.DataFrame | None:
        """external_alloys.csv ("alloys"), external_rows.csv ("rows") or bootstrap.csv ("bootstrap") of
        the current record; None otherwise."""
        if not self.current:
            return None
        if key not in self._tables:
            self._tables[key] = _read_table(external_folder() / EXTERNAL_TABLES[key])
        return self._tables[key]


def load_external(cfg: Mapping, deliverables: Mapping | None) -> ExternalResult:
    """The registration and the external result of the config's external block. The result is stale
    when it was made under another spec_version, protocol, registration or external block, from other
    task data or another locked model than deliverables.json names, or when its tables changed."""
    ext = cfg["external"]
    result = ExternalResult(enabled=bool(ext["enabled"]), task_id=ext["task"])
    path = registration_path()
    if path.is_file():
        result.registration = read_json(path)
        result.registration_sha256 = sha256_file(path)
    record = _read_json(external_folder() / EXTERNAL_RESULT_FILE)
    if record is None:
        return result
    result.record = record
    stale = result.stale
    if record.get("spec_version") != SPEC_VERSION:
        stale.append(f"external.json spec_version {record.get('spec_version')} is not {SPEC_VERSION}")
    if record.get("protocol") != ext["protocol"]:
        stale.append(f"external.json protocol {record.get('protocol')} is not {ext['protocol']}")
    if result.registration is None:
        stale.append(f"external.json exists but {REGISTRATION_FILE} is missing")
    elif record.get("registration_sha256") != result.registration_sha256:
        stale.append(f"external.json was made under another {REGISTRATION_FILE}")
    if record.get("config_sha256") != block_sha256(ext, with_change_log=True):
        stale.append("external.json was made with another external block (or change_log); re-run "
                     "`python -m mpeaml.external`")
    model = record.get("locked_model") or {}
    info = _read_json(paths.run_dir(result.task_id) / "task.json")
    if model.get("task_fingerprint") != (info or {}).get("task_fingerprint"):
        stale.append(f"external.json task_fingerprint differs from runs/{result.task_id}/task.json")
    entry = ((deliverables or {}).get("tasks") or {}).get(result.task_id) or {}
    if model.get("bundle_sha256") != ((entry.get("files") or {}).get("bundle") or {}).get("sha256"):
        stale.append(f"external.json was made with another {result.task_id} model than deliverables.json names")
    for name, item in (record.get("files") or {}).items():
        table = external_folder() / name
        if not table.is_file() or sha256_file(table) != item.get("sha256"):
            stale.append(f"{name} differs from the sha256 in external.json")
    return result


@dataclass
class JointResult:
    """runs/joint/joint.json and joint_pairs.csv (joint evaluation, descriptive). The record is shown only
    when it was made under the current spec_version and joint block (change_log included), from the current
    runs/all_targets/predictions.csv and evaluate run, and its table is unchanged; otherwise the reasons are
    in `stale`."""

    record: dict | None = None
    stale: list[str] = field(default_factory=list)
    _pairs: pd.DataFrame | None = field(default=None, repr=False)

    @property
    def current(self) -> bool:
        return self.record is not None and not self.stale

    def pairs(self) -> pd.DataFrame | None:
        """joint_pairs.csv of the current record; None otherwise."""
        if not self.current:
            return None
        if self._pairs is None:
            self._pairs = _read_table(joint_folder() / JOINT_PAIRS_FILE)
        return self._pairs

    def pair(self, name: str) -> dict | None:
        """The record of one evaluated (not skipped) pair of the current record; None otherwise."""
        if not self.current:
            return None
        entry = (self.record.get("pairs") or {}).get(name)
        return entry if entry and not entry.get("skipped") else None


def load_joint(cfg: Mapping, deliverables: Mapping | None) -> JointResult:
    """joint.json, stale when its spec_version, the sha256 of the joint block (as load_bo checks the bo
    block) or the sha256 of runs/all_targets/predictions.csv differ from the current ones, when it was made
    from another evaluate run than deliverables.json names, or when joint_pairs.csv changed."""
    result = JointResult()
    record = _read_json(joint_folder() / JOINT_RESULT_FILE)
    if record is None:
        return result
    result.record = record
    stale = result.stale
    if record.get("spec_version") != SPEC_VERSION:
        stale.append(f"joint.json spec_version {record.get('spec_version')} is not {SPEC_VERSION}")
    if record.get("config_sha256") != joint_block_sha256(cfg["joint"]):
        stale.append(f"joint.json was made with another joint block ({record.get('config_name')}); re-run "
                     "`python -m mpeaml.joint` with this config")
    table = joint_predictions_path()
    if not table.is_file() or record.get("predictions_sha256") != sha256_file(table):
        stale.append("joint.json was made from another runs/all_targets/predictions.csv; re-run `python -m mpeaml.joint`")
    if record.get("evaluate_run_id") != (deliverables or {}).get("run_id"):
        stale.append(f"joint.json was made from evaluate run {record.get('evaluate_run_id')}, not the run in "
                     "deliverables.json")
    for name, entry in (record.get("files") or {}).items():
        path = joint_folder() / name
        if not path.is_file() or sha256_file(path) != entry.get("sha256"):
            stale.append(f"{name} differs from the sha256 in joint.json")
    return result


@dataclass
class Results:
    """Everything the reports and notebooks read, for the selected tasks."""

    cfg: dict
    task_ids: list[str]
    tasks: dict[str, TaskResult]
    quality: dict | None
    manifest: dict | None
    sql_checks: dict | None
    deliverables: dict | None
    predictions: pd.DataFrame | None
    predictions_file: str | None
    bo: BoResult | None = None
    posthoc: dict | None = None                           # runs/posthoc/posthoc.json when it matches the tasks
    posthoc_stale: list[str] = field(default_factory=list)
    external: ExternalResult | None = None                # registration and runs/external/external.json
    joint: JointResult | None = None                      # runs/joint/joint.json
    _cache: dict = field(default_factory=dict, repr=False)

    def selected(self, predicate=None) -> list[TaskResult]:
        return [self.tasks[t] for t in self.task_ids if predicate is None or predicate(self.tasks[t])]

    @property
    def ready(self) -> list[TaskResult]:
        return self.selected(lambda t: t.ready)

    @property
    def trained(self) -> list[TaskResult]:
        return self.selected(lambda t: t.trained)

    @property
    def evaluated(self) -> list[TaskResult]:
        return self.selected(lambda t: t.evaluated)

    def _cached(self, key: str, path: Path) -> pd.DataFrame | None:
        if key not in self._cache:
            self._cache[key] = _read_table(path)
        return self._cache[key]

    def records(self) -> pd.DataFrame | None:
        return self._cached("records", paths.processed_dir() / "records.csv")

    def record_elements(self) -> pd.DataFrame | None:
        return self._cached("record_elements", paths.processed_dir() / "record_elements.csv")

    def all_predictions(self) -> pd.DataFrame | None:
        """runs/all_targets/predictions.csv: test and development OOF predictions of every task."""
        return self._cached("all_predictions", paths.run_dir() / "all_targets" / "predictions.csv")

    def units(self) -> dict[str, str]:
        return {t: self.tasks[t].unit for t in self.task_ids}

    def system_counts(self) -> pd.Series:
        """Records per alloy system (system_key) of the valid compositions."""
        records = self.records()
        if records is None:
            return pd.Series(dtype=int)
        valid = records.loc[records["composition_valid"].astype(str).eq("True")]
        return valid["system_key"].value_counts()

    def palette(self) -> dict[str, str]:
        from ..plots import system_palette

        return system_palette(self.system_counts(), int(self.cfg["report"]["highlight_systems"]))


def load_posthoc(tasks: Mapping[str, TaskResult]) -> tuple[dict | None, list[str]]:
    """posthoc.json, or None with the reasons when it was made under another spec_version or from
    task data that differ from the current task.json, or its tables changed after it was written."""
    record = _read_json(posthoc_folder() / POSTHOC_FILE)
    if record is None:
        return None, []
    stale = []
    if record.get("spec_version") != SPEC_VERSION:
        stale.append(f"posthoc.json spec_version {record.get('spec_version')} is not {SPEC_VERSION}")
    entries = [(k, v) for k, v in record.get("scaled_reference", {}).items()]
    if record.get("blank_temperature"):
        entries.append((record["blank_temperature"]["task_id"], record["blank_temperature"]))
    for task_id, entry in entries:
        info = tasks[task_id].info if task_id in tasks else None
        if info is not None and entry.get("task_fingerprint") != info.get("task_fingerprint"):
            stale.append(f"posthoc.json {task_id} task_fingerprint differs from runs/{task_id}/task.json")
    for name, entry in (record.get("files") or {}).items():
        path = posthoc_folder() / name
        if not path.is_file() or sha256_file(path) != entry.get("sha256"):
            stale.append(f"{name} differs from the sha256 in posthoc.json")
    return (None, stale) if stale else (record, [])


def load_results(cfg: Mapping, task_ids: Iterable[str] | None = None, predictions: str | Path | None = None) -> Results:
    """Read the recorded results of the selected tasks (all configured tasks by default).
    `predictions`: a predict output CSV (default predictions/example_predictions.csv)."""
    ids = [t for t in cfg["tasks"] if task_ids is None or t in set(task_ids)]
    deliverables = _read_json(paths.run_dir() / DELIVERABLES_FILE)
    tasks = {}
    for task_id in ids:
        task = cfg["tasks"][task_id]
        tr = TaskResult(task_id, task["target"], task["unit"])
        folder = paths.run_dir(task_id)
        tr.info = _read_json(folder / "task.json")
        selection = _read_json(folder / "selection.json")
        if selection is not None and tr.info is not None:
            if selection.get("task_fingerprint") == tr.info.get("task_fingerprint"):
                tr.selection = selection
            else:
                tr.stale.append("selection.json (task_fingerprint differs from task.json)")
        evaluation = _read_json(folder / "evaluation.json")
        if evaluation is not None:
            if deliverables is not None and evaluation.get("run_id") == deliverables.get("run_id") and tr.selection:
                tr.evaluation = evaluation
            else:
                tr.stale.append("evaluation.json (not from the run in deliverables.json)")
        if deliverables is not None and task_id in deliverables.get("tasks", {}):
            tr.deliverable = deliverables["tasks"][task_id]
        tasks[task_id] = tr
    path = Path(predictions) if predictions is not None else paths.predictions_dir() / EXAMPLE_PREDICTIONS
    table = read_csv(path) if path.is_file() else None
    manifest = _read_json(paths.processed_dir() / "data_manifest.json")
    # sql_checks.json belongs to the current preparation only when its manifest lists it (PostgreSQL
    # mode); a file left by an earlier PostgreSQL run is not shown for a CSV-mode preparation.
    sql_checks = (_read_json(paths.processed_dir() / "sql_checks.json")
                  if "sql_checks.json" in ((manifest or {}).get("files") or {}) else None)
    posthoc, posthoc_stale = load_posthoc(tasks)
    return Results(
        cfg=dict(cfg), task_ids=ids, tasks=tasks,
        quality=_read_json(paths.processed_dir() / "quality_report.json"),
        manifest=manifest,
        sql_checks=sql_checks,
        deliverables=deliverables, predictions=table,
        predictions_file=(paths.rel_to_root(path) if path.is_file() and _inside_root(path) else
                          (str(path) if path.is_file() else None)),
        bo=load_bo(cfg), posthoc=posthoc, posthoc_stale=posthoc_stale,
        external=load_external(cfg, deliverables),
        joint=load_joint(cfg, deliverables),
    )


def _inside_root(path: Path) -> bool:
    try:
        path.resolve().relative_to(paths.ROOT)
        return True
    except ValueError:
        return False
