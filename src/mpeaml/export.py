"""Model bundles, model cards, the separate-process load check, stale files and the
deliverables list of `evaluate`.

A bundle holds the final pipeline exactly as `train` saved it (never refitted) next to plain
settings only (strings, numbers, lists, dicts), so it loads without this package. The
independent check proves that: runs/independent_check.py imports only the standard library,
numpy, pandas, joblib, scikit-learn and lightgbm, runs once under `python -I`, and blocks any
import of mpeaml. It is a reproducibility check, not a test of generalization.
"""

from __future__ import annotations

import logging
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import SPEC_VERSION, paths
from .fileio import read_csv, read_json, sha256_file, to_native, write_joblib, write_json
from .models import nonstandard_components

log = logging.getLogger("mpeaml.export")

BUNDLE_FILE = "model_bundle.joblib"
CARD_FILE = "model_card.md"
CHECK_SCRIPT = "independent_check.py"
CHECK_INPUTS = "independent_check_inputs.json"
CHECK_RESULT = "independent_check_result.json"
STALE_FILE = "stale_files.json"
OUTPUTS_FILE = "evaluate_outputs.json"
DELIVERABLES_FILE = "deliverables.json"
ALL_TARGETS_FILE = "all_targets_evaluation.joblib"
ALL_TARGETS_DIR = "all_targets"
CHECK_TIMEOUT = 1800        # seconds; the check only loads bundles and predicts a few records
# Files evaluate writes per task (relative to runs/<task_id>/ or models/<task_id>/).
TASK_RUN_FILES = ("evaluation.joblib", "evaluation.json")
EVAL_TABLES = (
    "test_predictions", "metrics_layer1", "metrics_layer2", "locked_stability", "group_comparison",
    "large_errors", "coverage_errors", "shap_global", "shap_values", "tree_shap_agreement",
    "perm_importance", "perm_importance_folds", "feature_effects", "base_gap_by_system",
)
TASK_MODEL_FILES = (BUNDLE_FILE, CARD_FILE)
RUN_FILES = (
    ALL_TARGETS_FILE, CHECK_SCRIPT, CHECK_INPUTS, CHECK_RESULT, DELIVERABLES_FILE,
    *(f"{ALL_TARGETS_DIR}/{name}.csv" for name in ("metrics_layer1", "metrics_layer2", "locked_stability",
                                                   "group_comparison", "predictions")),
)

DATA_CITATION = (
    "Borg, C. K. H. et al. Expanded dataset of mechanical properties and observed phases of multi-principal "
    "element alloys. Scientific Data 7, 430 (2020). https://doi.org/10.1038/s41597-020-00768-9"
)
DATA_SOURCE = "MPEA_dataset.csv of CitrineInformatics/MPEA_dataset (Apache-2.0)"
TASK_LABELS = {
    "hv": "Vickers hardness (room temperature)",
    "ys": "0.2% yield strength (compression or tension)",
    "uts_t": "Ultimate tensile strength (tensile tests only)",
    "elong_t": "Tensile elongation (tensile tests only)",
    "ys_ht": "0.2% yield strength at temperatures other than room temperature",
    "e_exp": "Measured Young's modulus",
}
MAIN_PARAMS = {
    "LightGBM": ("n_estimators", "learning_rate", "num_leaves", "min_child_samples", "reg_lambda", "subsample",
                 "colsample_bytree"),
    "RF": ("n_estimators", "max_features", "min_samples_leaf", "bootstrap"),
    "ExtraTrees": ("n_estimators", "max_features", "min_samples_leaf", "bootstrap"),
    "Ridge": ("alpha",),
    "LinearRegression": ("fit_intercept",),
    "GP": ("nu", "ard", "normalize_y", "n_restarts_optimizer", "noise_init", "bounds"),
}


@dataclass(frozen=True)
class RunContext:
    """Provenance shared by every output of one evaluate run."""

    run_id: str
    created_at: str
    config_name: str
    code_commit: str | None
    data_commit: str
    software: dict


# ------------------------------------------------------------------ bundle


def element_dict_records() -> list[dict]:
    """The element dictionary (data/processed/element_dict.csv) as plain records."""
    frame = read_csv(paths.processed_dir() / "element_dict.csv")
    return to_native(frame.to_dict("records"))


def bundle_record(task, ctx: RunContext, elements: list[dict]) -> dict:
    """model_bundle.joblib contents: the final pipeline from final_model.joblib as
    it is, plus plain settings only."""
    info, selection = task.info, task.selection
    return {
        "pipeline": task.final_model["pipeline"],
        "scheme": selection["scheme"],
        "scheme_id": selection["scheme_id"],
        "kept_columns": list(selection["kept_columns"]),
        "task_id": task.task_id,
        "target": info["target"],
        "unit": info["unit"],
        "feature_spec": info["feature_spec"],
        "element_dict": elements,
        "element_dict_source": info["element_dict_source"],
        "base_rule": info["base_rule"],
        "coverage_reference": info["coverage_reference"],
        "strong_min_flags": int(info["config"]["evaluation"]["strong_min_flags"]),
        "evaluation_scope": info["evaluation_scope"],
        "floor_control": selection["floor_control"],
        "selection_status": selection["status"],
        "software": {"train": selection["software"], "evaluate": ctx.software},
        "run_id": ctx.run_id,
        "spec_version": SPEC_VERSION,
        "data_commit": info["data_commit"],
        "code_commit": ctx.code_commit,
        "task_fingerprint": info["task_fingerprint"],
        "created_at": ctx.created_at,
    }


def export_bundle(task, ctx: RunContext, elements: list[dict]) -> dict:
    """Write models/<task_id>/model_bundle.joblib after confirming it holds standard
    scikit-learn / LightGBM objects and plain settings only."""
    bundle = bundle_record(task, ctx, elements)
    problems = nonstandard_components(bundle, "bundle")
    if problems:
        raise AssertionError(f"{task.task_id}: the bundle holds non-standard objects:\n" + "\n".join(problems))
    settings = {k: v for k, v in bundle.items() if k != "pipeline"}
    if to_native(settings) != settings:
        raise AssertionError(f"{task.task_id}: bundle settings are not plain JSON-native values")
    path = write_joblib(bundle, paths.model_dir(task.task_id) / BUNDLE_FILE)
    log.info("[%s] exported %s", task.task_id, paths.rel_to_root(path))
    return {"path": paths.rel_to_root(path), "sha256": sha256_file(path)}


# ------------------------------------------------------- independent check

INDEPENDENT_CHECK_SOURCE = '''"""Independent load check of the exported model bundles.

Written by `python -m mpeaml.evaluate` and run once as

    python -I runs/independent_check.py runs/independent_check_inputs.json runs/independent_check_result.json

from the repository root. Isolated mode (-I) keeps the repository, src/ and the current
directory off sys.path, and importing mpeaml is blocked below, so every bundle must load and
predict with the standard library, numpy, pandas, joblib, scikit-learn and lightgbm only.
This proves that the bundles do not depend on mpeaml; it does not test generalization.
"""

import importlib.abc
import importlib.metadata
import json
import platform
import sys

BLOCKED = "mpeaml"
PACKAGES = ("numpy", "pandas", "scikit-learn", "lightgbm", "shap", "joblib")
RTOL, ATOL = 1e-6, 1e-8


class BlockPackage(importlib.abc.MetaPathFinder):
    """Refuse any import of mpeaml (an editable install would otherwise still be found)."""

    attempts = 0

    def find_spec(self, name, path=None, target=None):
        if name == BLOCKED or name.startswith(BLOCKED + "."):
            BlockPackage.attempts += 1
            raise ModuleNotFoundError(f"{name} is blocked in the independent load check")
        return None


sys.meta_path.insert(0, BlockPackage())

import joblib  # noqa: E402
import lightgbm  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402,F401


def version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def invert(t, base, mode):
    """Inverse of the target mode: direct t; delta base + t; ratio base * exp(t)."""
    t = np.asarray(t, dtype=float)
    if mode in ("direct", "none"):
        return t
    base = np.asarray(base, dtype=float)
    if mode == "delta":
        return base + t
    if mode == "ratio":
        return base * np.exp(t)
    raise ValueError(f"unknown mode {mode!r}")


def frame(task, scheme):
    data = pd.DataFrame(task["rows"], columns=task["columns"])
    for column in data.columns:
        if column not in scheme["categorical"]:
            data[column] = pd.to_numeric(data[column])
    return data[list(scheme["columns"])]


def check_task(task):
    bundle = joblib.load(task["bundle"])
    scheme = bundle["scheme"]
    if bundle["run_id"] != task["run_id"]:
        raise ValueError(f"bundle run_id {bundle['run_id']} is not {task['run_id']}")
    base = None if task["base_y"] is None else np.asarray(task["base_y"], dtype=float)
    if scheme["model"] == "Base":
        pred = np.asarray(base, dtype=float)
    else:
        pred = invert(bundle["pipeline"].predict(frame(task, scheme)), base, scheme["mode"])
    expected = np.asarray(task["expected"], dtype=float)
    diff = float(np.max(np.abs(pred - expected))) if len(expected) else 0.0
    same = bool(pred.shape == expected.shape and np.allclose(pred, expected, rtol=RTOL, atol=ATOL))
    return {
        "task_id": task["task_id"], "status": "passed" if same else "failed", "n_samples": len(expected),
        "max_abs_diff": diff, "model": scheme["model"], "mode": scheme["mode"], "error": None,
    }


def main(argv):
    with open(argv[1], encoding="utf-8") as handle:
        inputs = json.load(handle)
    rows = []
    for task in inputs["tasks"]:
        try:
            rows.append(check_task(task))
        except Exception as exc:  # one result row per task: load errors are recorded, not raised
            rows.append({"task_id": task["task_id"], "status": "load_error", "n_samples": len(task["expected"]),
                         "max_abs_diff": None, "model": None, "mode": None, "error": f"{type(exc).__name__}: {exc}"})
    result = {
        "run_id": inputs["run_id"],
        "isolated_mode": bool(sys.flags.isolated),
        "mpeaml_blocked": True,
        "mpeaml_import_attempts": BlockPackage.attempts,
        "mpeaml_loaded": any(m == BLOCKED or m.startswith(BLOCKED + ".") for m in sys.modules),
        "versions": {"python": platform.python_version(), **{name: version(name) for name in PACKAGES}},
        "tasks": rows,
    }
    with open(argv[2], "w", encoding="utf-8", newline="\\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
'''


def independent_check_samples(task, predictions: pd.DataFrame | None, n: int) -> dict:
    """Up to n records spread over the evaluated records with their saved predictions: test
    predictions with a test set, else the final model's predictions of development records."""
    scheme = task.scheme
    frame = task.test if task.has_test else task.dev
    expected = predictions["predicted"].to_numpy(dtype=float) if task.has_test else np.asarray(task.fit_pred, float)
    if task.has_test and predictions["record_id"].tolist() != frame["record_id"].tolist():
        raise AssertionError(f"{task.task_id}: test predictions are not in test-record order")
    picks = sorted(set(np.round(np.linspace(0, len(frame) - 1, min(n, len(frame)))).astype(int).tolist()))
    columns = list(scheme["columns"])
    rows = frame.iloc[picks][columns].astype(object).where(frame.iloc[picks][columns].notna(), None)
    return {
        "task_id": task.task_id,
        "bundle": f"models/{task.task_id}/{BUNDLE_FILE}",
        "record_ids": frame["record_id"].iloc[picks].tolist(),
        "prediction_source": "test" if task.has_test else "development_final_fit",
        "columns": columns,
        "rows": to_native(rows.to_numpy().tolist()),
        "base_y": to_native(frame["base_y"].iloc[picks].to_numpy(dtype=float)) if task.has_base else None,
        "expected": to_native(expected[picks]),
    }


def independent_load_check(samples: Sequence[dict], ctx: RunContext) -> dict:
    """Write runs/independent_check.py and its inputs, run it once with `python -I`, and return
    one result per task."""
    runs = paths.run_dir()
    script = runs / CHECK_SCRIPT
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(INDEPENDENT_CHECK_SOURCE, encoding="utf-8", newline="\n")
    inputs, output = runs / CHECK_INPUTS, runs / CHECK_RESULT
    write_json({"run_id": ctx.run_id, "tasks": [{**s, "run_id": ctx.run_id} for s in samples]}, inputs)
    output.unlink(missing_ok=True)
    command = [sys.executable, "-I", *(paths.rel_to_root(p) for p in (script, inputs, output))]
    log.info("independent load check: python -I %s (%d bundle(s))", " ".join(command[2:]), len(samples))
    written = [script, inputs]
    try:
        done = subprocess.run(command, cwd=paths.ROOT, capture_output=True, text=True, timeout=CHECK_TIMEOUT,
                              check=False)
    except subprocess.TimeoutExpired:
        log.error("independent load check did not finish in %d s", CHECK_TIMEOUT)
        return {"status": "failed", "reason": f"timeout after {CHECK_TIMEOUT} s", "tasks": {}, "files": written}
    if done.stderr.strip():
        log.info("independent check stderr:\n%s", done.stderr.strip())
    if done.returncode != 0 or not output.is_file():
        log.error("independent load check exited with code %d (see the log for its stderr)", done.returncode)
        return {"status": "failed", "reason": f"script exited with code {done.returncode}", "tasks": {},
                "files": written}
    result = read_json(output)
    written.append(output)
    tasks = {row["task_id"]: row for row in result["tasks"]}
    clean = result["isolated_mode"] and not result["mpeaml_loaded"] and result["run_id"] == ctx.run_id
    status = "passed" if clean and all(r["status"] == "passed" for r in tasks.values()) else "failed"
    for row in tasks.values():
        log.info("independent check [%s]: %s (n=%d, max abs diff %s)%s", row["task_id"], row["status"],
                 row["n_samples"], row["max_abs_diff"], f" {row['error']}" if row["error"] else "")
    return {
        "status": status, "reason": None if clean else "the check did not run isolated or mpeaml was loaded",
        "isolated_mode": result["isolated_mode"], "mpeaml_blocked": result["mpeaml_blocked"],
        "mpeaml_loaded": result["mpeaml_loaded"], "mpeaml_import_attempts": result["mpeaml_import_attempts"],
        "versions": result["versions"], "tasks": tasks, "files": written,
    }


# --------------------------------------------------------------- model card


def _fmt(value, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}g}"
    return str(value)


def _pct(value) -> str:
    return "n/a" if value is None else f"{float(value):+.1f}%"


def main_params(scheme: Mapping) -> str:
    params = scheme["params"]
    keys = [k for k in MAIN_PARAMS.get(scheme["model"], ()) if k in params]
    if not keys:
        return "none (control)" if scheme["model"] in ("Mean", "Base") else "defaults"
    return ", ".join(f"`{k}={params[k]}`" for k in keys)


def main_systems(dev: pd.DataFrame, n: int) -> str:
    counts = dev["system_key"].value_counts()
    top = counts.head(n)
    return ", ".join(f"{key} ({int(c)} records)" for key, c in top.items()) + (
        f" and {len(counts) - len(top)} more systems" if len(counts) > len(top) else "")


def model_card(task, result: Mapping, ctx: RunContext, cfg: Mapping) -> str:
    """model_card.md (8 items); every number comes from the records. `task` needs
    task_id, info, selection, scheme, dev and locked_is_control; `result` the test and load_check
    entries of the evaluation."""
    f = _fmt

    info, selection, scheme = task.info, task.selection, task.scheme
    cv, stab = selection["cv_metrics"], selection["cv_stability"]
    test = result.get("test")
    classes = info["element_classes"] or {}
    coverage = info["coverage_reference"] or {}
    temperature = (coverage.get("numeric") or {}).get("test_temperature")
    label = TASK_LABELS.get(task.task_id, info["target"])
    unit = info["unit"]
    floor = selection["floor_control"]
    load = result.get("load_check") or {}
    tuned = " (nested tuning with Optuna)" if selection["tuned"] else ""
    n_folds = len(selection["selection_fold_mae"])
    lines = [
        f"# Model card: `{task.task_id}` ({label})",
        "",
        f"- spec_version: `{SPEC_VERSION}` / config: `{ctx.config_name}` / run_id: `{ctx.run_id}`",
        f"- code_commit: `{ctx.code_commit or 'unknown'}` / data_commit: `{info['data_commit']}`",
        f"- Created (UTC): {ctx.created_at}",
        "",
        "## 1. Target property and unit",
        "",
        f"{label}. Target column `{info['target']}`, unit {unit}. Evaluation scope `{info['evaluation_scope']}`.",
        "",
        "## 2. Final model, mode and main parameters",
        "",
        f"- Model: `{scheme['model']}`{tuned}, mode: `{scheme['mode']}`, feature version: `{scheme['feature_version']}`",
        f"- Main parameters: {main_params(scheme)}",
        f"- Selection status: `{selection['status']}` (floor: {floor} control)",
        "",
        "## 3. Training records and groups",
        "",
        (f"Final fit on all {selection['n_dev_records']} development records ({selection['n_dev_groups']} groups). "
          f"Development-side evaluation: group CV with {selection['n_reps']} sets × {selection['n_folds']} folds."),
        "",
        "## 4. Test and CV scores",
        "",
    ]
    if test is not None:
        m = test["metrics"]
        lines += [
            (f"- Test ({test['n_test_records']} records, {test['n_test_groups']} groups): R² {f(m['r2'], 3)}, "
              f"MAE {f(m['mae'])} {unit}, RMSE {f(m['rmse'])} {unit}"),
        ]
    else:
        lines.append(f"- No test set (`{info['evaluation_scope']}`). Development OOF scores are not independent test scores.")
    lines += [
        (f"- CV MAE: {f(cv['mae_mean'])} ± {f(cv['mae_std'])} {unit} (mean ± SD, {n_folds} folds), "
          f"worst-fold MAE {f(stab['mae_max'])} {unit} (`{stab['worst_fold']}`)"),
    ]
    if test is not None:
        share = f(100 * test["test_percentile"], 3)
        lines.append((f"- In the distribution of validation-fold MAE, the test MAE is `{test['test_position']}` "
                       f"({share}% of folds at or below the test MAE)."))
    if selection["n_reps"] == 1:
        lines.append("- Only one fold set (repeats = 1), so stability across partitions was not checked.")
    lines += ["", "## 5. Improvement over the mean control and the floor", ""]
    if test is not None:
        base = (f", Base control {f(test['base_mae'])}"
                if test["base_mae"] is not None else "")
        lines += [
            f"- Test MAE: model {f(test['metrics']['mae'])}, mean control {f(test['mean_mae'])}" + base + f" ({unit})",
            (f"- Improvement over the floor ({floor}): {_pct(test['improvement_vs_floor_pct'])} "
              f"(below the floor: {f(test['beats_floor'])})"),
            f"- Test groups better than the floor: {f(test['groups']['n_groups_improved'])} / {test['groups']['n_groups']}",
        ]
    lines += [
        (f"- Development (CV): {_pct(selection['improvement_vs_floor_pct'])} against the floor of "
          f"{f(selection['floor_mae'])} {unit}; share of folds better than the floor {f(stab['beat_floor_rate'], 3)}"),
    ]
    if task.locked_is_control:
        lines.append(f"- The selected scheme is a control, so the floor ({floor}) is used as the prediction for now.")
    untestable, unlearned = classes.get("untestable", []), classes.get("unlearned", [])
    lines += [
        "",
        "## 6. Domain of application",
        "",
        (f"- Main alloy systems (element sets of the development records): "
          f"{main_systems(task.dev, int(cfg['report']['highlight_systems']))}"),
        f"- Elements in the development records: {len(coverage.get('elements', []))}",
        f"- Untestable elements: {len(untestable)}" + (f" ({', '.join(untestable)})" if untestable else ""),
        f"- Unlearned elements: {len(unlearned)}" + (f" ({', '.join(unlearned)})" if unlearned else ""),
        ("- Test temperature range: " + (f"{f(temperature[0])} to {f(temperature[1])} °C" if temperature
                                          else "not an input (room temperature only)")),
        f"- Processing categories: {', '.join((coverage.get('categorical') or {}).get('processing', []))}",
        ("- Inputs outside the range get an input-coverage status (In-domain / Partial / Strong extrapolation): a "
          "risk indicator, not a confidence level."),
        "",
        "## 7. Main limitations",
        "",
        ("- Data compiled from the literature, with systematic differences between publications; processing details "
          "and laboratory differences that the inputs cannot tell apart remain in the error."),
        ("- The test set is an internal hold-out from the same data, not prospective external validation, and it has "
          "few groups."),
        ("- All alloy systems are modeled together, so the conclusions mainly reflect the systems with most data; "
          "treat predictions for sparse systems with care."),
        "- Interpretations such as SHAP are associations in the model's predictions, not causal effects.",
    ]
    if test is not None and not test["beats_floor"]:
        lines.append(f"- On the test set, the MAE did not fall below the floor ({floor}).")
    lines += [
        "",
        "## 8. Model file and data source",
        "",
        (f"- Model: `models/{task.task_id}/{BUNDLE_FILE}` (standard sklearn and LightGBM objects and plain settings "
          f"only; predictions are transformed back according to `scheme[\"mode\"]`)"),
        f"- Separate-process load check: `{load.get('status', 'not_run')}`",
        f"- Data: {DATA_CITATION}",
        f"- Source: {DATA_SOURCE}, commit `{info['data_commit']}`. The data are not redistributed.",
        "",
    ]
    return "\n".join(lines)


def write_model_card(task, result: Mapping, ctx: RunContext, cfg: Mapping) -> Path:
    path = paths.model_dir(task.task_id) / CARD_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(model_card(task, result, ctx, cfg), encoding="utf-8", newline="\n")
    return path


# ------------------------------------------------------------ stale files


def evaluate_output_candidates(task_ids: Iterable[str]) -> list[Path]:
    """Every file evaluate may have written before: per-task files of the given tasks and of
    every task folder found, plus the run-level files."""
    runs, models = paths.run_dir(), paths.model_dir()
    folders = set(task_ids)
    for base in (runs, models):
        if base.is_dir():
            folders |= {p.name for p in base.iterdir() if p.is_dir() and p.name != "logs"}
    out = []
    for task_id in sorted(folders):
        out += [runs / task_id / name for name in TASK_RUN_FILES]
        out += [runs / task_id / "tables" / f"{name}.csv" for name in EVAL_TABLES]
        out += [models / task_id / name for name in TASK_MODEL_FILES]
    out += [runs / name for name in RUN_FILES]
    return out


def record_stale(written: Iterable[Path], task_ids: Iterable[str], ctx: RunContext) -> dict:
    """runs/stale_files.json: files from earlier evaluate runs that this run did not rewrite.
    They are listed, never deleted. runs/evaluate_outputs.json remembers who wrote what."""
    runs = paths.run_dir()
    written = {paths.rel_to_root(p) for p in written}
    previous = {}
    manifest = runs / OUTPUTS_FILE
    if manifest.is_file():
        previous = read_json(manifest).get("files", {})
    candidates = {paths.rel_to_root(p) for p in evaluate_output_candidates(task_ids) if p.is_file()}
    candidates |= {p for p in previous if paths.from_root(p).is_file()}
    stale = sorted(candidates - written)
    files = [{"path": p, "last_written_run_id": previous.get(p)} for p in stale]
    record = {
        "spec_version": SPEC_VERSION, "run_id": ctx.run_id, "created_at": ctx.created_at, "n_stale": len(files),
        "note": "written by an earlier evaluate run and not rewritten by this one; not deleted automatically",
        "files": files,
    }
    write_json(record, runs / STALE_FILE)
    files_now = {p: ctx.run_id for p in written} | {f["path"]: f["last_written_run_id"] for f in files}
    write_json({"run_id": ctx.run_id, "files": dict(sorted(files_now.items()))}, manifest)
    if files:
        log.warning("%d stale file(s) from earlier runs listed in %s (not deleted)", len(files),
                    paths.rel_to_root(runs / STALE_FILE))
    return record


# ------------------------------------------------------------ deliverables


def file_state(path: Path, written: set[str]) -> dict:
    rel = paths.rel_to_root(path)
    exists = path.is_file()
    return {"path": rel, "exists": exists, "written_this_run": rel in written,
            "sha256": sha256_file(path) if exists else None}


def usability(result: Mapping) -> tuple[bool, list[str]]:
    """Usable: every check, the load reproduction, the export and the independent
    check passed, there is a test set, the test MAE is below the floor, and the locked scheme is
    not a control. Otherwise the reasons."""
    reasons = []
    if result["status"] != "evaluated":
        return False, [result.get("reason") or result["status"]]
    test = result.get("test")
    if result.get("export") is None:
        reasons.append("bundle not exported")
    load = result.get("load_check") or {}
    if load.get("status") != "passed":
        reasons.append(f"independent load check {load.get('status', 'not_run')}")
    if test is None:
        reasons.append(f"no test set ({result['evaluation_scope']})")
    elif not test["beats_floor"]:
        reasons.append("test MAE is not below the floor MAE")
    if result["locked_is_control"]:
        reasons.append("the locked scheme is a control")
    return not reasons, reasons


def deliverables(results: Mapping[str, Mapping], independent: Mapping, ctx: RunContext, written: Iterable[Path],
                 stale: Mapping, requested: Sequence[str], all_tasks: Sequence[str]) -> dict:
    """runs/deliverables.json."""
    written = {paths.rel_to_root(p) for p in written}
    tasks = {}
    for task_id, r in results.items():
        usable, reasons = usability(r)
        test = r.get("test")
        selection = r.get("selection") or {}
        stability = selection.get("cv_stability") or {}
        assessment = selection.get("assessment") or {}
        files = {
            "bundle": file_state(paths.model_dir(task_id) / BUNDLE_FILE, written),
            "model_card": file_state(paths.model_dir(task_id) / CARD_FILE, written),
            "evaluation": file_state(paths.run_dir(task_id) / "evaluation.joblib", written),
            "evaluation_json": file_state(paths.run_dir(task_id) / "evaluation.json", written),
        }
        load = r.get("load_check") or {}
        tasks[task_id] = {
            "status": r["status"],
            "selection_status": selection.get("status"),
            "evaluation_scope": r["evaluation_scope"],
            "scheme_id": selection.get("scheme_id"),
            "floor_control": selection.get("floor_control"),
            "beats_floor": None if test is None else test["beats_floor"],
            "test_mae": None if test is None else test["metrics"]["mae"],
            "floor_mae_test": None if test is None else test["floor_mae"],
            "consistency_checks": {c["check"]: c["status"] for c in r.get("checks", [])},
            "repro_check": r.get("repro_check", "not_run"),
            "load_check": load.get("status", "not_run"),
            "load_check_max_abs_diff": load.get("max_abs_diff"),
            "files": files,
            "stability_grade": assessment.get("stability_grade"),
            "beat_floor_rate": stability.get("beat_floor_rate"),
            "usable": usable,
            "not_usable_reasons": reasons,
            "reason": r.get("reason"),
        }
    record = {
        "spec_version": SPEC_VERSION, "run_id": ctx.run_id, "created_at": ctx.created_at,
        "config_name": ctx.config_name, "code_commit": ctx.code_commit, "data_commit": ctx.data_commit,
        "software": ctx.software,
        "requested_tasks": list(requested),
        "not_requested_tasks": [t for t in all_tasks if t not in requested],
        "usable_tasks": [t for t, d in tasks.items() if d["usable"]],
        "usable_rule": ("consistency, load reproduction, export and independent load checks passed; a test set "
                        "exists; test MAE below the floor; locked scheme not a control. "
                        "stability_grade and beat_floor_rate are descriptive and not part of the rule."),
        "independent_check": {k: v for k, v in independent.items() if k not in ("tasks", "files")},
        "stale_files": {"n_stale": stale["n_stale"], "file": f"runs/{STALE_FILE}"},
        "tasks": tasks,
    }
    path = write_json(to_native(record), paths.run_dir() / DELIVERABLES_FILE)
    log.info("usable models: %s (%s)", ", ".join(record["usable_tasks"]) or "none", paths.rel_to_root(path))
    return record
