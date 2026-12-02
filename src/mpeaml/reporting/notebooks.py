"""Input checks run at the top of each notebook."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .. import paths
from ..bo_sim import OUTPUT_FILES as BO_FILES, RESULT_FILE as BO_RESULT_FILE
from ..config import resolve_config
from ..export import DELIVERABLES_FILE
from ..fileio import sha256_file
from .text import code, EXAMPLE_PREDICTIONS, md_table, MISSING, report_file, REPORT_STEMS
from .results import load_results, Results, TaskResult
from .summary import BO_IDENTITY_SECTION, IDENTITY_SECTION, read_bo_identity, read_identity


RUN_ALL_HINT = "Run `python -m mpeaml.run_all` first (committed results are made with `--notebooks`)."
PROCESSED_FILES = ("data_manifest.json", "quality_report.json", "records.csv", "record_elements.csv",
                   "element_dict.csv", "groups.csv", "reference_pairs.csv")
TRAIN_TABLES = (
    "stage_a_results", "fold_records", "fold_composition", "overall_table", "stability_table", "assessment_table",
    "tree_comparison", "tuning_effect", "selection_stability", "feature_version_comparison", "physics_base_comparison",
    "split_sensitivity", "learning_curve", "param_stability", "monotone_comparison", "final_oof", "group_mae",
)
EVALUATE_TABLES = ("test_predictions", "metrics_layer1", "metrics_layer2", "locked_stability", "group_comparison",
                   "large_errors", "coverage_errors", "shap_global", "shap_values", "tree_shap_agreement",
                   "perm_importance", "perm_importance_folds", "feature_effects", "base_gap_by_system")
ALL_TARGET_TABLES = ("metrics_layer1", "metrics_layer2", "locked_stability", "group_comparison", "predictions")

NOTEBOOK_REPORT = {stem: report_file(stem) for stem in REPORT_STEMS}
NOTEBOOK_SUMMARY = NOTEBOOK_REPORT["summary"]

# Files each display notebook reads. Scopes: "root" (ROOT-relative), "task" (runs/<task_id>/ of
# every task), "ready" (modeling_ready tasks), "evaluated" (status "evaluated" in deliverables.json).
NOTEBOOK_INPUTS = {
    "00_leakage_demo": {
        "root": (f"reports/{NOTEBOOK_REPORT['02_model_selection']}",),
        "task": ("task.json", "dataset.csv"),
        "ready": ("selection.json", "tables/split_sensitivity.csv"),
    },
    "01_data_overview": {
        "root": (f"reports/{NOTEBOOK_REPORT['01_data']}", *(f"data/processed/{name}" for name in PROCESSED_FILES)),
        "task": ("task.json", "dataset.csv", "eligibility.csv"),
    },
    "02_model_selection": {
        "root": (f"reports/{NOTEBOOK_REPORT['02_model_selection']}",),
        "task": ("task.json",),
        "ready": ("dataset.csv", "selection.json", *(f"tables/{name}.csv" for name in TRAIN_TABLES)),
    },
    "03_evaluation_and_interpretation": {
        "root": (f"reports/{NOTEBOOK_REPORT['03_evaluation']}", f"runs/{DELIVERABLES_FILE}",
                 *(f"runs/all_targets/{name}.csv" for name in ALL_TARGET_TABLES)),
        "task": ("task.json",),
        "ready": ("selection.json", "tables/fold_records.csv", "tables/physics_base_comparison.csv"),
        "evaluated": ("evaluation.json", *(f"tables/{name}.csv" for name in EVALUATE_TABLES)),
    },
    "04_prediction_demo": {
        "root": (f"reports/{NOTEBOOK_REPORT['04_prediction']}", f"runs/{DELIVERABLES_FILE}", "examples/new_alloys.csv",
                 f"predictions/{EXAMPLE_PREDICTIONS}"),
        "task": ("task.json",),
    },
    # "bo": runs/bo/<bo.task>/ — bo.json, and the tables when the run completed.
    "05_bo_retrospective": {
        "root": (f"reports/{NOTEBOOK_REPORT['05_bo']}",),
        "task": ("task.json",),
        "bo": (BO_RESULT_FILE,),
    },
}


class NotebookInputsError(RuntimeError):
    """The inputs of a display notebook are missing or do not match reports/summary.md."""

    def __init__(self, problems: Sequence[str]):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))

    def _render_traceback_(self) -> list[str]:
        # IPython shows these lines instead of a traceback (no local paths in the outputs).
        return [f"This notebook stops here: its inputs are missing or do not match reports/{NOTEBOOK_SUMMARY}.",
                RUN_ALL_HINT, *(f"- {p}" for p in self.problems)]


@dataclass
class NotebookCheck:
    """Result of the opening check of a display notebook."""

    notebook: str
    rows: list[dict] = field(default_factory=list)

    def add(self, item: str, target: str, ok: bool, detail: str = "") -> bool:
        self.rows.append({"item": item, "target": target, "ok": bool(ok), "detail": detail})
        return bool(ok)

    @property
    def ok(self) -> bool:
        return bool(self.rows) and all(r["ok"] for r in self.rows)

    def problems(self) -> list[str]:
        return [f"{r['item']} {r['target']}: {r['detail']}" for r in self.rows if not r["ok"]]

    def markdown(self) -> str:
        failed = [r for r in self.rows if not r["ok"]]
        head = (f"Input check: all {len(self.rows)} items passed." if not failed else
                f"Input check: {len(failed)}/{len(self.rows)} items failed. {RUN_ALL_HINT}")
        rows = [{"item": r["item"], "target": r["target"] if "`" in r["target"] else code(r["target"]),
                 "result": "OK" if r["ok"] else "**NG**", "detail": r["detail"] or MISSING} for r in self.rows]
        return head + "\n\n" + md_table(rows, (("item", "check"), ("target", "target"), ("result", "result"), ("detail", "detail")))

    def stop_if_failed(self) -> None:
        if not self.ok:
            raise NotebookInputsError(self.problems() or ["nothing was checked"])


def _file_check(check: NotebookCheck, label: str, folder: Path, names: Iterable[str]) -> None:
    names = list(dict.fromkeys(names))
    absent = [n for n in names if not (folder / n).is_file()]
    check.add("files", label, not absent, f"{len(names)} present" if not absent else "missing: " + ", ".join(absent))


def _identity_problems(t: TaskResult, fingerprint: str | None) -> list[str]:
    if t.info is None:
        return ["task.json is missing"]
    problems = []
    if t.info.get("task_fingerprint") != fingerprint:
        problems.append(f"task_fingerprint differs from {NOTEBOOK_SUMMARY}")
    hashed = [("dataset_file", "dataset_sha256"), ("folds_file", "folds_sha256")]
    for file_key, sha_key in hashed:
        if t.info.get(file_key) and t.info.get(sha_key):
            path = paths.from_root(t.info[file_key])
            if path.is_file() and sha256_file(path) != t.info[sha_key]:
                problems.append(f"sha256 of {path.name} differs from task.json")
    manifest = t.info.get("data_manifest") or {}
    if manifest.get("file"):
        path = paths.from_root(manifest["file"])
        if not path.is_file() or sha256_file(path) != manifest.get("sha256"):
            problems.append("data_manifest.json differs from the record in task.json")
    return problems + list(t.stale)


def notebook_results(notebook: str) -> tuple[Results | None, NotebookCheck]:
    """Load the results a display notebook shows and check them: the files
    it reads exist, and the task fingerprints and the evaluate run_id match the identity table
    of reports/summary.md. The config is the one recorded there. Nothing is computed; call
    `check.stop_if_failed()` to stop the notebook when a check fails."""
    if notebook not in NOTEBOOK_INPUTS:
        raise ValueError(f"unknown notebook {notebook!r}; expected one of {sorted(NOTEBOOK_INPUTS)}")
    check = NotebookCheck(notebook)
    identity = read_identity(paths.reports_dir() / NOTEBOOK_SUMMARY)
    if not check.add("identity table", f"reports/{NOTEBOOK_SUMMARY}", identity is not None,
                     "present" if identity else f"file or section \"{IDENTITY_SECTION}\" missing"):
        return None, check
    config = paths.ROOT / "configs" / f"{identity['config']}.yaml"
    if not check.add("config", f"configs/{config.name}", config.is_file(),
                     f"recorded in {NOTEBOOK_SUMMARY}" if config.is_file() else "missing"):
        return None, check
    cfg = resolve_config(config)
    unknown = [t for t in identity["tasks"] if t not in cfg["tasks"]]
    if not check.add("tasks", NOTEBOOK_SUMMARY, not unknown, f"{len(identity['tasks'])} tasks" if not unknown else
                     "tasks not in the config: " + ", ".join(unknown)):
        return None, check
    results = load_results(cfg, list(identity["tasks"]))
    spec = NOTEBOOK_INPUTS[notebook]
    shared = list(spec.get("root", ()))
    label = f"`{shared[0]}`" + (f" and {len(shared) - 1} more" if len(shared) > 1 else "") if shared else "—"
    _file_check(check, label, paths.ROOT, shared)
    for t in results.selected():
        names = list(spec.get("task", ()))
        if t.ready:
            names += spec.get("ready", ())
        if (t.deliverable or {}).get("status") == "evaluated":
            names += spec.get("evaluated", ())
        _file_check(check, f"runs/{t.task_id}/", paths.run_dir(t.task_id), names)
    for t in results.selected():
        fingerprint = identity["tasks"][t.task_id]
        problems = _identity_problems(t, fingerprint)
        check.add("fingerprint", t.task_id, not problems,
                  f"match ({(fingerprint or '')[:12]}…)" if not problems else "; ".join(problems))
    run_id = (results.deliverables or {}).get("run_id")
    check.add("run_id", f"runs/{DELIVERABLES_FILE}", run_id == identity["run_id"],
              f"match ({run_id or 'none'})" if run_id == identity["run_id"] else
              f"{run_id or 'none'} ({NOTEBOOK_SUMMARY}: {identity['run_id'] or 'none'})")
    if "bo" in spec:
        _bo_check(check, results)
    return results, check


def _bo_check(check: NotebookCheck, results: Results) -> None:
    """Notebook 05: the BO files exist, are current (BoResult.stale) and match the BO identity
    table of reports/summary.md."""
    bo = results.bo
    folder = f"runs/bo/{bo.task_id}/"
    names = [BO_RESULT_FILE, *(BO_FILES.values() if bo.status == "completed" else ())]
    _file_check(check, folder, bo.folder, names)
    check.add("current", folder + BO_RESULT_FILE, bo.record is not None and not bo.stale,
              "matches the current config and data" if bo.record is not None and not bo.stale else
              ("bo.json is missing" if bo.record is None else "; ".join(bo.stale)))
    expected = read_bo_identity(paths.reports_dir() / NOTEBOOK_SUMMARY)
    record = bo.record or {}
    got = {"run_id": record.get("run_id"), "task_fingerprint": record.get("task_fingerprint")}
    ok = expected is not None and all(expected.get(k) == v for k, v in got.items())
    check.add("BO identity", f"reports/{NOTEBOOK_SUMMARY}", ok,
              f"match (run_id {got['run_id']})" if ok else
              (f"section \"{BO_IDENTITY_SECTION}\" missing" if expected is None else
               f"bo.json has run_id {got['run_id'] or 'none'} ({NOTEBOOK_SUMMARY}: {expected.get('run_id') or 'none'})"))
