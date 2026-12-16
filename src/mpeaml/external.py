"""External validation (protocol EV1): the locked model on an independent laboratory's data.

    python -m mpeaml.external [--inspect | --register] [--config FILE] [--log-level LEVEL]

The rules are in docs/design_decisions.md (External validation (EV1)). The steps are run in this
order, each committed on its own:

1. ``--inspect`` downloads the external file (md5 checked, and sha256 once it is pinned) and prints its
   sha256, the md5 check, its size, the number of data lines, the column names and the license field of
   the Figshare record. It reads the header line and counts lines; no data value is read or printed.
2. After ``source.sha256`` and the column names are written into the external block of the config,
   ``--register`` checks the header against the config (no data row is read), computes the registered
   references and controls from the development side only, and writes docs/external_registration.json.
   The file is written once and never rewritten.
3. The default mode evaluates the locked model on the external data and writes runs/external/. It stops
   without a registration, without a pinned sha256 that matches the file, when the external block
   differs from the registered one with no change_log entry dated on or after the registration, or when
   the locked model differs from the registered one.

The model is never refitted, tuned or reselected here, and nothing written here is read by prepare,
train, evaluate, bo or posthoc.

Archived (protocol 2.3): EV1 tested the model of spec_version `report.external_spec` (2.2). When the
current spec_version differs, the validation is archived: every mode of this module refuses, run_all
skips the step and `report` keeps the committed EV1 report, figures and README blocks as they are.
Retraining the model on a new development set and testing it again on data whose values have already
been seen would not be a registered test.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import re
import subprocess
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import SPEC_VERSION, paths
from .cli import base_parser, close_logging, setup_logging, timed
from .config import ConfigError, resolve_config, select_tasks
from .evaluation import make_run_id
from .export import BUNDLE_FILE
from .features import COVERAGE_FLAGS, COVERAGE_STATES
from .fetch import USER_AGENT, DownloadError, download
from .fileio import (
    code_commit, now_iso, read_csv, read_json, sha256_file, software_versions, to_native, write_csv, write_json,
)
from .normalize import FormulaError, canonical_table, parse_composition
from .predict import STATUS_PREDICTED, element_frame, load_bundle, parse_inputs, predict_task, read_deliverables

log = logging.getLogger("mpeaml.external")  # not __name__: it is "__main__" under `python -m`

PROTOCOL = "ev1"
REGISTRATION_FILE = "docs/external_registration.json"     # ROOT-relative; written once by --register
RESULT_FILE = "external.json"                               # runs/external/
ALLOYS_FILE = "external_alloys.csv"
ROWS_FILE = "external_rows.csv"
BOOTSTRAP_FILE = "bootstrap.csv"
OUTPUT_FILES = (ALLOYS_FILE, ROWS_FILE, BOOTSTRAP_FILE)
HV_PER_GPA = 1000.0 / 9.80665                               # HV = GPa x 1000 / 9.80665
MIN_JUDGED = 10              # main-set compositions needed to judge H1-H4 (descriptive statistics only below)
SUM_TOL_PCT = 1.0            # atomic percentages summing this far from 100 are listed (and still normalized)
TOP_SHARE = 0.10             # screening hits: the same share as RANK_TOP_SHARE of reporting/evaluation.py
MIN_RANK = 3                 # Spearman rho needs at least this many pairs (MIN_RANK_RECORDS of reporting/evaluation.py)
TIE_TOL = 1e-12              # equal L1 distances (nearest_alloy ties are averaged)
SETS = ("P", "S", "K")       # new compositions / needing the dictionary extension / known compositions
CONTROLS = ("mean", "family_mean", "nearest_alloy")
EXCLUSION_REASONS = ("target_invalid", "composition_invalid")
NOT_EVALUABLE = "not_evaluable"
VERDICTS = {
    "H1": ("larger", "smaller", "indistinguishable", NOT_EVALUABLE),
    "H2": ("consistent", "below", "above", NOT_EVALUABLE),
    "H3": ("usable", "indicative", "not_better", NOT_EVALUABLE),
    "H4": ("ranks", "does_not_rank", NOT_EVALUABLE),
    "H5": ("tracks_error", "inverted", "indistinguishable", NOT_EVALUABLE),
}
ROW_COLUMNS = ("alloy_id", "file_row", "formula", "comp_key", "at_pct_sum", "sum_off", "hardness", "hv", "excluded",
               "exclusion_reasons")
ALLOY_COLUMNS = (
    "alloy_ids", "comp_key", "formula", "set", "n_rows", "y_ext", "y_sd", "predicted", "abs_error", "coverage_status",
    "coverage_flags", "unseen_elements", "warnings", "pred_mean", "pred_family_mean", "pred_nearest_alloy",
    "nearest_distance", "literature_cast_median",
)
BOOTSTRAP_COLUMNS = ("statistic", "set", "n", "n_boot", "n_valid", "estimate", "mean", "sd", "lower", "upper")
FIGSHARE_DOI = re.compile(r"10\.6084/m9\.figshare\.(\d+)(?:\.v(\d+))?")
FIGSHARE_API = "https://api.figshare.com/v2/articles/{article}"
TIMEOUT_S = 60
NOT_READ_BEFORE = ("any value of the external file (only its header, size, line count and hashes)",
                   "the result tables and figures of the data paper (only its methods)")


class ExternalError(RuntimeError):
    """The external step cannot go on; the message says why."""


class GuardError(ExternalError):
    """Stopped by a protection rule of the protocol (registration, hashes, change log, locked model)."""


# ------------------------------------------------------------------ files


def folder() -> Path:
    return paths.external_dir()


def registration_path() -> Path:
    return paths.from_root(REGISTRATION_FILE)


def raw_path(cfg: Mapping) -> Path:
    return paths.from_root(cfg["external"]["source"]["raw_file"])


def md5_file(path: str | os.PathLike[str], chunk_size: int = 1 << 20) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def block_sha256(block: Mapping, *, with_change_log: bool) -> str:
    """sha256 of the resolved external block (json.dumps with sort_keys), with or without change_log."""
    data = {k: v for k, v in block.items() if with_change_log or k != "change_log"}
    text = json.dumps(to_native(data), sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ensure_file(cfg: Mapping, *, require_sha256: bool) -> dict:
    """Download the external file when it is absent (fetch.download), then check its md5 against
    source.md5 and, once pinned, its sha256 against source.sha256. Reads bytes only, never values."""
    src = cfg["external"]["source"]
    path = raw_path(cfg)
    rel = paths.rel_to_root(path)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.download")
        log.info("downloading %s", src["url"])
        download(src["url"], tmp)
        digest = md5_file(tmp)
        if digest != src["md5"]:
            tmp.unlink(missing_ok=True)
            raise ExternalError(f"the downloaded file has md5 {digest}, not source.md5 {src['md5']}; it was discarded")
        os.replace(tmp, path)
        log.info("saved %s (%d bytes)", rel, path.stat().st_size)
    md5, sha = md5_file(path), sha256_file(path)
    if md5 != src["md5"]:
        raise ExternalError(f"{rel} has md5 {md5}, not source.md5 {src['md5']}: delete it and run again to download "
                            "the registered file")
    pinned = src["sha256"]
    if pinned is None and require_sha256:
        raise GuardError("external.source.sha256 is null: pin it from the output of `python -m mpeaml.external "
                         "--inspect` before registering or evaluating")
    if pinned is not None and sha != pinned:
        raise GuardError(f"{rel} has sha256 {sha}, not the pinned external.source.sha256 {pinned}")
    return {"path": rel, "bytes": path.stat().st_size, "md5": md5, "md5_matches": True, "sha256": sha,
            "sha256_matches": None if pinned is None else True}


def read_header(path: str | os.PathLike[str]) -> list[str]:
    """The column names of the first line. Only the bytes up to the first newline are decoded."""
    with open(path, "rb") as handle:
        first = handle.readline()
    text = first.decode("utf-8-sig").rstrip("\r\n")
    return [name.strip() for name in next(csv.reader([text]))] if text.strip() else []


def count_lines(path: str | os.PathLike[str]) -> int:
    """Non-blank lines after the header (bytes are counted, never decoded)."""
    with open(path, "rb") as handle:
        handle.readline()
        return sum(1 for line in handle if line.strip())


def column_problems(header: Sequence[str], columns: Mapping) -> list[str]:
    """Configured columns absent from the header, and configured columns that are not filled in."""
    problems = []
    if not columns["elements"]:
        problems.append("external.columns.elements is empty (copy the column names from --inspect)")
    if columns["hardness"] is None:
        problems.append("external.columns.hardness is null (copy the column name from --inspect)")
    wanted = [*columns["elements"].values(), *([columns["hardness"]] if columns["hardness"] else [])]
    missing = [name for name in wanted if name not in header]
    if missing:
        problems.append(f"column(s) {missing} are not in the header {list(header)}")
    return problems


def suggested_columns(header: Sequence[str], family: Sequence[str]) -> list[str]:
    """YAML lines for external.columns guessed from the column names only (to be checked by hand)."""
    elements = {}
    for name in header:
        match = re.match(r"\s*([A-Z][a-z]?)\b", name)
        if match and match.group(1) in family and match.group(1) not in elements:
            elements[match.group(1)] = name
    hardness = next((name for name in header if "hard" in name.lower()), None)
    pairs = ", ".join(f'{symbol}: "{name}"' for symbol, name in sorted(elements.items()))
    return [f"elements: {{{pairs}}}", f"hardness: {json.dumps(hardness) if hardness else 'null'}"]


def figshare_license(doi: str) -> str:
    """The `license` field of the Figshare record of `doi` as JSON ('empty' when not stated); the
    reason when it cannot be read. The record holds metadata only, never data values."""
    match = FIGSHARE_DOI.fullmatch(doi.strip())
    if match is None:
        return "not a Figshare DOI"
    article, version = match.groups()
    url = FIGSHARE_API.format(article=article) + (f"/versions/{version}" if version else "")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            record = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError) as exc:
        return f"not retrieved ({exc})"
    value = record.get("license") if isinstance(record, dict) else None
    empty = value in (None, "", {}) or (isinstance(value, dict) and not str(value.get("name") or "").strip())
    return ("empty (not stated) " if empty else "") + json.dumps(value, ensure_ascii=False)


# ---------------------------------------------------------------- inspect


def inspect(cfg: Mapping) -> list[str]:
    """Lines printed by --inspect: hashes, md5 check, size, data lines, column names, Figshare license
    field and a guess of the column mapping. No data value."""
    ext = cfg["external"]
    info = ensure_file(cfg, require_sha256=False)
    path = raw_path(cfg)
    header = read_header(path)
    pinned = ext["source"]["sha256"]
    lines = [
        "External validation EV1 --inspect (header, size, line count and hashes only; no data value is read)",
        f"file: {info['path']}",
        f"bytes: {info['bytes']}",
        f"md5: {info['md5']} (matches external.source.md5)",
        f"sha256: {info['sha256']}" + (" (matches external.source.sha256)" if pinned else
                                       " (external.source.sha256 is not pinned yet)"),
        f"data lines: {count_lines(path)}",
        f"columns ({len(header)}): " + ", ".join(json.dumps(name, ensure_ascii=False) for name in header),
        f"Figshare license field: {figshare_license(ext['source']['doi'])}",
        "suggested external.columns (from the names only; check before use):",
        *(f"  {line}" for line in suggested_columns(header, ext["family_elements"])),
    ]
    return lines


# ------------------------------------------------------- development side


@dataclass
class Development:
    """What the external step reads from the development side of the locked task."""

    task_id: str
    run_id: str                       # evaluate run of the bundle (deliverables.json)
    deliverable: dict                 # deliverables.json entry of the task
    bundle: dict                      # model_bundle.joblib after predict.load_bundle's checks
    bundle_sha256: str
    info: dict                        # task.json
    selection: dict                   # selection.json
    dataset: pd.DataFrame             # dataset.csv: every eligible record (dev and test)
    split_sensitivity: pd.DataFrame   # tables/split_sensitivity.csv
    test_predictions: pd.DataFrame    # tables/test_predictions.csv
    final_oof: pd.DataFrame           # tables/final_oof.csv

    @property
    def dev(self) -> pd.DataFrame:
        return self.dataset.loc[self.dataset["role"].eq("dev")].reset_index(drop=True)


def development_side(cfg: Mapping) -> Development:
    """The locked model and the development-side tables of external.task, checked as `predict` checks
    a bundle (usable, file sha256, spec_version, run_id, data_commit, scikit-learn / lightgbm versions)."""
    task_id = cfg["external"]["task"]
    try:
        deliverables = read_deliverables()
    except FileNotFoundError as exc:
        raise ExternalError(str(exc)) from exc
    bundle, why = load_bundle(task_id, deliverables, cfg, software_versions())
    if bundle is None:
        raise ExternalError(f"the locked {task_id} model cannot be used: {why}")
    run = paths.run_dir(task_id)
    for name in ("task.json", "selection.json", *(f"tables/{t}.csv" for t in
                                                  ("split_sensitivity", "test_predictions", "final_oof"))):
        if not (run / name).is_file():
            raise ExternalError(f"{paths.rel_to_root(run / name)} is missing (run the pipeline first)")
    info, selection = read_json(run / "task.json"), read_json(run / "selection.json")
    fingerprints = {info.get("task_fingerprint"), selection.get("task_fingerprint"), bundle.get("task_fingerprint")}
    if len(fingerprints) != 1:
        raise ExternalError(f"task.json, selection.json and the bundle of {task_id} come from different task data "
                            "(task_fingerprint differs); re-run the pipeline")
    return Development(
        task_id=task_id, run_id=deliverables["run_id"], deliverable=deliverables["tasks"][task_id], bundle=bundle,
        bundle_sha256=sha256_file(paths.model_dir(task_id) / BUNDLE_FILE), info=info, selection=selection,
        dataset=read_csv(paths.from_root(info["dataset_file"])),
        split_sensitivity=read_csv(run / "tables" / "split_sensitivity.csv"),
        test_predictions=read_csv(run / "tables" / "test_predictions.csv"),
        final_oof=read_csv(run / "tables" / "final_oof.csv"),
    )


def key_fractions(comp_key: str) -> dict[str, float]:
    """'Hf:0.2000;Nb:0.8000' -> {'Hf': 0.2, 'Nb': 0.8}."""
    pairs = (part.split(":") for part in str(comp_key).split(";") if part)
    return {element: float(value) for element, value in pairs}


def family_records(dev: pd.DataFrame, ext: Mapping) -> pd.DataFrame:
    """Development records of the assumed processing whose elements all belong to family_elements."""
    family = set(ext["family_elements"])
    same = dev["processing"].astype(str).eq(ext["assume"]["processing"])
    inside = dev["comp_key"].map(lambda key: set(key_fractions(key)) <= family)
    return dev.loc[same & inside].reset_index(drop=True)


def nearest_candidates(dev: pd.DataFrame, ext: Mapping) -> pd.DataFrame:
    """Candidates of nearest_alloy: development compositions of the assumed processing, the median of
    their records (comp_key order)."""
    same = dev.loc[dev["processing"].astype(str).eq(ext["assume"]["processing"])]
    grouped = same.groupby("comp_key", sort=True)["y"]
    return pd.DataFrame({"comp_key": grouped.median().index.tolist(),
                         "y_median": grouped.median().to_numpy(dtype=float),
                         "n_records": grouped.size().to_numpy(dtype=int)})


def table_sha256(candidates: pd.DataFrame) -> str:
    """sha256 of the candidate table (composition and value, full precision)."""
    rows = [[str(k), float(v)] for k, v in zip(candidates["comp_key"], candidates["y_median"], strict=True)]
    return hashlib.sha256(json.dumps(rows, allow_nan=False).encode("utf-8")).hexdigest()


def spearman(a: Sequence[float], b: Sequence[float]) -> float | None:
    """Spearman rho as reporting/evaluation.py computes it (pandas, average ranks); None below MIN_RANK
    pairs or when undefined."""
    a, b = pd.Series(a, dtype=float).reset_index(drop=True), pd.Series(b, dtype=float).reset_index(drop=True)
    if len(a) < MIN_RANK:
        return None
    rho = a.corr(b, method="spearman")
    return None if pd.isna(rho) else float(rho)


def reference_values(dev: Development, ext: Mapping) -> dict:
    """The registered references (full precision): composition-grouped CV MAE, the composition-and-
    publication CV MAE (expected value), the internal test Spearman rho and the OOF MAE of the family records."""
    split = dev.split_sensitivity
    strict = split.loc[split["method"].astype(str).eq("comp_key+doi") & split["status"].astype(str).eq("done"), "mae"]
    if len(strict) != 1 or not np.isfinite(float(strict.iloc[0])):
        raise ExternalError("tables/split_sensitivity.csv has no completed comp_key+doi row (split_sensitivity must "
                            "be enabled)")
    test = dev.test_predictions
    rho = spearman(test["actual"], test["predicted"])
    family = family_records(dev.dev, ext)
    oof = dev.final_oof.loc[dev.final_oof["record_id"].isin(set(family["record_id"]))]
    cv = dev.selection["cv_metrics"]
    return {
        "cv_mae": float(cv["mae_mean"]), "cv_mae_sd": cv.get("mae_std"),
        "strict_mae": float(strict.iloc[0]),
        "test_rho": rho, "n_test": int(len(test)),
        "family_oof_mae": float(oof["abs_error"].mean()) if len(oof) else None,
        "family_oof_n_records": int(len(oof)),
    }


def control_values(dev: Development, ext: Mapping) -> dict:
    """The trivial predictions, from the development records only (the training data of the final model)."""
    records = dev.dev
    family = family_records(records, ext)
    candidates = nearest_candidates(records, ext)
    processing = ext["assume"]["processing"]
    return {
        "mean": {"value": float(records["y"].mean()), "n_records": int(len(records))},
        "family_mean": {"value": float(family["y"].mean()) if len(family) else None, "n_records": int(len(family)),
                        "n_compositions": int(family["comp_key"].nunique()), "processing": processing,
                        "elements": list(ext["family_elements"])},
        "nearest_alloy": {"n_candidates": int(len(candidates)), "n_records": int(candidates["n_records"].sum()),
                          "processing": processing, "aggregate": "median of the records of a composition",
                          "distance": "L1 of atomic fractions; ties averaged", "table_sha256": table_sha256(candidates)},
    }


def frame_differences(a: pd.DataFrame, b: pd.DataFrame) -> list[str]:
    """'element.column: a vs b' for every differing cell of two element tables (rows by element)."""
    a, b = a.set_index("element"), b.set_index("element")
    out = [f"{el}: missing from the recomputed table" for el in a.index if el not in b.index]
    for el in a.index.intersection(b.index):
        for column in a.columns:
            x, y = a.at[el, column], b.at[el, column]
            if (pd.isna(x) and pd.isna(y)) or (not pd.isna(x) and not pd.isna(y) and x == y):
                continue
            out.append(f"{el}.{column}: {x!r} in the bundle, {y!r} recomputed")
    return out


def dictionary_extension(bundle: Mapping, elements: Sequence[str]) -> list[dict]:
    """Element-dictionary rows for the `elements` that the bundle's dictionary lacks, from
    elements.build_element_dict. Stops when the rows the bundle already holds are not reproduced exactly
    by the same function (another pymatgen version, for example)."""
    from .elements import build_element_dict

    current = element_frame(bundle).sort_values("element").reset_index(drop=True)
    known = set(current["element"])
    missing = sorted(set(elements) - known)
    if not missing:
        return []
    try:
        rebuilt = canonical_table("elements", build_element_dict(sorted(known), extra=missing))
    except ValueError as exc:
        raise ExternalError(f"the element dictionary cannot be extended with {', '.join(missing)}: {exc}") from exc
    differences = frame_differences(current, rebuilt.loc[rebuilt["element"].isin(known)])
    if differences:
        shown = "; ".join(differences[:5]) + ("; ..." if len(differences) > 5 else "")
        raise ExternalError("the element dictionary of the model bundle is not reproduced by elements.build_element_dict "
                            f"here ({shown}); the extension would not be consistent with the model, so it stops")
    return to_native(rebuilt.loc[rebuilt["element"].isin(missing)].to_dict("records"))


def extended_bundle(bundle: Mapping, rows: Sequence[Mapping]) -> dict:
    """A copy of the bundle whose element dictionary holds the extra rows; the model, its columns and
    its settings are the same objects."""
    return {**bundle, "element_dict": [*bundle["element_dict"], *[dict(r) for r in rows]]}


# -------------------------------------------------------------- register


def read_registration() -> dict:
    path = registration_path()
    if not path.is_file():
        raise GuardError(f"{REGISTRATION_FILE} is missing: the external validation is not registered (run "
                         "`python -m mpeaml.external --register` and commit it before the evaluation)")
    return read_json(path)


def registration_problems(cfg: Mapping) -> list[str]:
    ext = cfg["external"]
    problems = []
    if not ext["enabled"]:
        problems.append("external.enabled is false")
    if ext["source"]["sha256"] is None:
        problems.append("external.source.sha256 is null (pin it from --inspect)")
    if ext["change_log"]:
        problems.append("external.change_log must be empty at registration (it logs changes made after it)")
    return problems


def register(cfg: Mapping) -> dict:
    """Write docs/external_registration.json once: the external block, the file's hashes and header,
    the locked model, the references and the controls. No data row of the external file is read."""
    ext = cfg["external"]
    if archived_reason(cfg):
        raise GuardError(archived_reason(cfg))
    path = registration_path()
    if path.exists():
        raise GuardError(f"{REGISTRATION_FILE} already exists: it is written once and never rewritten (a new "
                         "registration needs a new protocol)")
    problems = registration_problems(cfg)
    if problems:
        raise GuardError("cannot register: " + "; ".join(problems))
    source = ensure_file(cfg, require_sha256=True)
    header = read_header(raw_path(cfg))
    problems = column_problems(header, ext["columns"])
    if problems:
        raise GuardError("cannot register: " + "; ".join(problems))
    dev = development_side(cfg)
    bundle = dev.bundle
    extension = dictionary_extension(bundle, ext["columns"]["elements"])
    record = {
        "protocol": ext["protocol"], "spec_version": SPEC_VERSION, "registered_at": now_iso(),
        "code_commit": code_commit(paths.ROOT), "config_name": cfg["config_name"],
        "external_config": {k: v for k, v in ext.items() if k != "change_log"},
        "external_config_sha256": block_sha256(ext, with_change_log=False),
        "source_file": {"path": source["path"], "doi": ext["source"]["doi"], "bytes": source["bytes"],
                        "sha256": source["sha256"], "md5": source["md5"], "header": header},
        "not_read_before_registration": list(NOT_READ_BEFORE),
        "locked_model": {
            "task_id": dev.task_id, "bundle_run_id": dev.run_id, "bundle_sha256": dev.bundle_sha256,
            "scheme_id": bundle["scheme_id"], "kept_columns": list(bundle["kept_columns"]),
            "task_fingerprint": dev.info["task_fingerprint"], "data_commit": bundle["data_commit"],
            "cv_mae": float(dev.selection["cv_metrics"]["mae_mean"]), "test_mae": dev.deliverable["test_mae"],
        },
        "references": reference_values(dev, ext),
        "controls": control_values(dev, ext),
        "dictionary": {"model_elements": sorted(element_frame(bundle)["element"]),
                       "extension_elements": [row["element"] for row in extension], "extension_rows": extension},
        "statistics": {"unit": "composition", "interval": "bootstrap percentile", **ext["bootstrap"],
                       "rng": "numpy.random.default_rng(seed)", "min_judged": MIN_JUDGED, "top_share": TOP_SHARE},
        "verdict_texts_sha256": verdict_texts_sha256(),
        "software": software_versions(),
    }
    write_json(to_native(record), path)
    log.info("registered: wrote %s (commit it before any external value is read)", REGISTRATION_FILE)
    return record


def verdict_texts_sha256() -> str:
    """sha256 of the fixed verdict wording (English and Japanese) of reporting/external.py."""
    from .reporting.external import VERDICT_TEXTS

    text = json.dumps(VERDICT_TEXTS, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# -------------------------------------------------------------- guards


def config_changed(ext: Mapping, registration: Mapping) -> bool:
    """True when the external block (without change_log) differs from the registered one; GuardError when
    it does and change_log has no entry dated on or after the registration date."""
    if block_sha256(ext, with_change_log=False) == registration["external_config_sha256"]:
        return False
    registered = str(registration["registered_at"])[:10]
    if not any(entry["date"] >= registered for entry in ext["change_log"]):
        raise GuardError(f"the external block differs from the one registered on {registered}, and external.change_log "
                         "has no entry dated on or after that day: log every change after registration (date, change, "
                         "reason, seen_results)")
    return True


def check_registration(cfg: Mapping, registration: Mapping) -> None:
    ext = cfg["external"]
    for key, want in (("protocol", ext["protocol"]), ("spec_version", SPEC_VERSION)):
        if registration.get(key) != want:
            raise GuardError(f"{REGISTRATION_FILE} {key} {registration.get(key)!r} is not {want!r}")
    if registration["locked_model"]["task_id"] != ext["task"]:
        raise GuardError(f"{REGISTRATION_FILE} registers task {registration['locked_model']['task_id']!r}, the config "
                         f"names {ext['task']!r}")


def locked_model_check(dev: Development, registration: Mapping) -> dict:
    """The locked model is the registered one: the same bundle file, or (after the pipeline was run again)
    the same scheme_id, kept_columns, CV MAE and test MAE at full precision. GuardError otherwise."""
    reg = registration["locked_model"]
    current = {"bundle_sha256": dev.bundle_sha256, "scheme_id": dev.bundle["scheme_id"],
               "kept_columns": list(dev.bundle["kept_columns"]), "cv_mae": float(dev.selection["cv_metrics"]["mae_mean"]),
               "test_mae": dev.deliverable["test_mae"]}
    out = {"task_id": dev.task_id, "bundle_run_id": dev.run_id, "registered_bundle_run_id": reg["bundle_run_id"],
           "scheme_id": current["scheme_id"], "bundle_sha256": current["bundle_sha256"],
           "task_fingerprint": dev.info["task_fingerprint"], "rerun": False}
    if current["bundle_sha256"] == reg["bundle_sha256"]:
        return out
    differ = [key for key in ("scheme_id", "kept_columns", "cv_mae", "test_mae") if current[key] != reg[key]]
    if differ:
        raise GuardError("the locked model differs from the registered one (bundle sha256 differs, and so do "
                         f"{', '.join(differ)}): the external validation tests the registered model only")
    return {**out, "rerun": True}


# ------------------------------------------------------------ data rows


def _number(text) -> float | None:
    """A finite number from a CSV cell, else None (empty, text or non-finite)."""
    if text is None or (isinstance(text, float) and math.isnan(text)) or str(text).strip() == "":
        return None
    try:
        value = float(str(text).strip())
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def amount_text(value: float) -> str:
    """An atomic percentage as a formula amount, never in scientific notation ('20', '33.5')."""
    return np.format_float_positional(float(value), trim="-")


def to_hv(value: float, unit: str) -> float:
    return value * HV_PER_GPA if unit == "GPa" else value


def parse_rows(frame: pd.DataFrame, ext: Mapping) -> pd.DataFrame:
    """One row per line of the external file (file order; alloy_id ge001, ge002, ...): the formula of the
    elements above 0 at.%, comp_key, the hardness in HV and the exclusion reasons. Exclusions only:
    target_invalid (hardness empty, not a finite number or <= 0) and composition_invalid (an element cell
    empty, not a number or negative, or all zero). No outlier is removed."""
    columns = ext["columns"]
    unit = ext["hardness_unit"]
    rows = []
    for i, row in enumerate(frame.to_dict("records")):
        reasons, notes = [], []
        amounts: dict[str, float] = {}
        for element, name in sorted(columns["elements"].items()):
            value = _number(row[name])
            if value is None:
                notes.append(f"{element} not a number")
            elif value < 0:
                notes.append(f"{element} negative")
            else:
                amounts[element] = value
        if not notes and not any(v > 0 for v in amounts.values()):
            notes.append("all elements 0")
        formula = comp_key = None
        if not notes:
            formula = " ".join(f"{el}{amount_text(v)}" for el, v in sorted(amounts.items()) if v > 0)
            try:
                comp_key = parse_composition(formula).comp_key
            except FormulaError as exc:
                notes.append("; ".join(exc.problems))
                formula = None
        if notes:
            reasons.append("composition_invalid (" + "; ".join(notes) + ")")
        hardness = _number(row[columns["hardness"]])
        if hardness is None or hardness <= 0:
            reasons.append("target_invalid")
        total = math.fsum(amounts.values()) if formula is not None else None    # valid compositions only
        rows.append({
            "alloy_id": f"ge{i + 1:03d}", "file_row": i + 1, "formula": formula, "comp_key": comp_key,
            "at_pct_sum": total, "sum_off": total is not None and abs(total - 100.0) > SUM_TOL_PCT,
            "hardness": hardness, "hv": None if hardness is None or hardness <= 0 else to_hv(hardness, unit),
            "excluded": bool(reasons), "exclusion_reasons": "; ".join(reasons) or None,
        })
    return pd.DataFrame(rows, columns=list(ROW_COLUMNS))


def read_rows(cfg: Mapping) -> pd.DataFrame:
    """The data rows of the external file (evaluation only, after every guard has passed)."""
    path = raw_path(cfg)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""], encoding="utf-8-sig")
    frame.columns = [str(c).strip() for c in frame.columns]
    problems = column_problems(list(frame.columns), cfg["external"]["columns"])
    if problems:
        raise ExternalError("; ".join(problems))
    return parse_rows(frame, cfg["external"])


def merge_compositions(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per comp_key of the rows kept (first appearance order): alloy_ids, formula, n_rows,
    y_ext = median HV, y_sd (ddof 1, two rows or more)."""
    kept = rows.loc[~rows["excluded"].astype(bool)]
    out = []
    for key, part in kept.groupby("comp_key", sort=False):
        hv = part["hv"].to_numpy(dtype=float)
        out.append({"alloy_ids": ";".join(part["alloy_id"]), "comp_key": key, "formula": part["formula"].iloc[0],
                    "n_rows": int(len(part)), "y_ext": float(np.median(hv)),
                    "y_sd": float(np.std(hv, ddof=1)) if len(hv) >= 2 else None})
    return pd.DataFrame(out, columns=["alloy_ids", "comp_key", "formula", "n_rows", "y_ext", "y_sd"])


# ------------------------------------------------------------------ sets


def max_fraction_difference(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    return max(abs(a.get(el, 0.0) - b.get(el, 0.0)) for el in set(a) | set(b))


def l1_distance(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    return math.fsum(abs(a.get(el, 0.0) - b.get(el, 0.0)) for el in set(a) | set(b))


def assign_sets(alloys: pd.DataFrame, known_elements: set[str], dev_keys: Sequence[str], tol: float) -> list[str]:
    """S: an element the locked model's dictionary lacks; else K: within `tol` (max |difference of atomic
    fraction|) of a development composition of the task, whatever its processing; else P."""
    dev = [key_fractions(k) for k in dict.fromkeys(dev_keys)]
    out = []
    for key in alloys["comp_key"]:
        fractions = key_fractions(key)
        if set(fractions) - set(known_elements):
            out.append("S")
        elif any(max_fraction_difference(fractions, d) <= tol + TIE_TOL for d in dev):
            out.append("K")
        else:
            out.append("P")
    return out


def main_sets(counts: Mapping[str, int], min_primary: int) -> list[str]:
    """P when it holds at least min_primary compositions, else P and S."""
    return ["P"] if counts.get("P", 0) >= min_primary else ["P", "S"]


def nearest_alloy(key: str, candidates: pd.DataFrame) -> tuple[float | None, float | None]:
    """(value, L1 distance) of the nearest candidate composition; ties are averaged."""
    if candidates.empty:
        return None, None
    fractions = key_fractions(key)
    distances = np.array([l1_distance(fractions, key_fractions(k)) for k in candidates["comp_key"]])
    best = float(distances.min())
    tied = distances <= best + TIE_TOL
    return float(candidates["y_median"].to_numpy(dtype=float)[tied].mean()), best


def literature_median(key: str, cast: pd.DataFrame, tol: float) -> float | None:
    """Median y of the task's records (development or test) of the assumed processing within `tol` of
    the composition (D1)."""
    fractions = key_fractions(key)
    near = [max_fraction_difference(fractions, key_fractions(k)) <= tol + TIE_TOL for k in cast["comp_key"]]
    values = cast.loc[near, "y"].to_numpy(dtype=float)
    return float(np.median(values)) if len(values) else None


# ------------------------------------------------------------ statistics


def interval(values: np.ndarray, level: float) -> tuple[float | None, float | None]:
    """Percentile interval of a bootstrap distribution (NaN draws ignored)."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return None, None
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)


def resample(n: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of n_boot resamples of n compositions with replacement (n_boot x n)."""
    return rng.integers(0, n, size=(n_boot, n))


def spearman_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Spearman rho of each row pair (average ranks, as pandas); NaN where a row is constant."""
    from scipy.stats import rankdata

    ra, rb = rankdata(a, axis=1), rankdata(b, axis=1)
    ra, rb = ra - ra.mean(axis=1, keepdims=True), rb - rb.mean(axis=1, keepdims=True)
    den = np.sqrt((ra ** 2).sum(axis=1) * (rb ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (ra * rb).sum(axis=1) / np.where(den > 0, den, 1.0), np.nan)


def summary_row(statistic: str, part: str, n: int, estimate, draws: np.ndarray, level: float) -> dict:
    draws = np.asarray(draws, dtype=float)
    valid = draws[np.isfinite(draws)]
    low, high = interval(draws, level)
    return {"statistic": statistic, "set": part, "n": int(n), "n_boot": int(len(draws)), "n_valid": int(len(valid)),
            "estimate": None if estimate is None else float(estimate),
            "mean": float(valid.mean()) if len(valid) else None,
            "sd": float(valid.std(ddof=1)) if len(valid) > 1 else None, "lower": low, "upper": high}


def h1_verdict(low: float | None, high: float | None, cv_mae: float) -> str:
    if low is None:
        return NOT_EVALUABLE
    return "larger" if low > cv_mae else "smaller" if high < cv_mae else "indistinguishable"


def h2_verdict(low: float | None, high: float | None, strict_mae: float) -> str:
    if low is None:
        return NOT_EVALUABLE
    return "below" if high < strict_mae else "above" if low > strict_mae else "consistent"


def h3_verdict(improvement: float | None, diff_low: float | None, diff_high: float | None,
               min_effect_pct: float) -> tuple[str, bool | None]:
    """(verdict, difference indistinguishable from zero)."""
    if improvement is None:
        return NOT_EVALUABLE, None
    verdict = "usable" if improvement >= min_effect_pct else "indicative" if improvement > 0 else "not_better"
    zero = None if diff_low is None else bool(diff_low <= 0 <= diff_high)
    return verdict, zero


def h4_verdict(low: float | None, high: float | None, test_rho: float | None) -> tuple[str, bool | None]:
    """(verdict, interval below the internal test rho)."""
    if low is None:
        return NOT_EVALUABLE, None
    return ("ranks" if low > 0 else "does_not_rank"), (None if test_rho is None else bool(high < test_rho))


def h5_verdict(low: float | None, high: float | None) -> str:
    if low is None:
        return NOT_EVALUABLE
    return "tracks_error" if low > 0 else "inverted" if high < 0 else "indistinguishable"


def h5_groups(new: pd.DataFrame, min_group: int) -> tuple[str, pd.DataFrame, pd.DataFrame] | None:
    """The two coverage groups compared by H5 on the new compositions: In-domain against Partial + Strong,
    or Partial against Strong when In-domain has fewer than min_group; None when a group is too small."""
    status = new["coverage_status"].astype(str)
    inside = new.loc[status.eq(COVERAGE_STATES[0])]
    if len(inside) >= min_group:
        low, high, name = inside, new.loc[status.isin(COVERAGE_STATES[1:])], "in_domain_vs_flagged"
    else:
        low, high, name = (new.loc[status.eq(COVERAGE_STATES[1])], new.loc[status.eq(COVERAGE_STATES[2])],
                           "partial_vs_strong")
    if len(low) < min_group or len(high) < min_group:
        return None
    return name, low, high


def analyse(alloys: pd.DataFrame, registration: Mapping, ext: Mapping, main: Sequence[str]) -> tuple[dict, list[dict]]:
    """Every metric, verdict and descriptive item of the evaluation; returns (results, bootstrap summary rows).

    Statistics are per composition. Each set's interval starts a fresh numpy.random.default_rng(seed); the
    model and the three controls share the resamples of the main set (paired); H5 draws the low-risk group,
    then the high-risk group, from one fresh generator."""
    boot = ext["bootstrap"]
    n_boot, seed, level = int(boot["n"]), int(boot["seed"]), float(boot["level"])
    refs = registration["references"]
    predicted = alloys.loc[alloys["predicted"].notna()]
    rows: list[dict] = []
    part = predicted.loc[predicted["set"].isin(main)].reset_index(drop=True)
    y, pred = part["y_ext"].to_numpy(dtype=float), part["predicted"].to_numpy(dtype=float)
    err = np.abs(y - pred)
    n = len(part)
    label = "+".join(main)
    metrics = {"n": n, "mae": float(err.mean()) if n else None,
               "rmse": float(np.sqrt(np.mean((y - pred) ** 2))) if n else None,
               "r2": float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)) if n > 1 and np.ptp(y) > 0 else None,
               "rho": spearman(y, pred), "controls": {}}
    judged = n >= MIN_JUDGED
    if n:
        k = max(1, int(round(TOP_SHARE * n)))
        frame = pd.DataFrame({"y": y, "pred": pred})
        hits = len(set(frame.nlargest(k, "pred").index) & set(frame.nlargest(k, "y").index))
        metrics["top_share"] = {"share": TOP_SHARE, "k": k, "hits": hits}
    idx = resample(n, n_boot, np.random.default_rng(seed)) if n else None
    if n:
        model_boot = err[idx].mean(axis=1)
        metrics["mae_ci"] = list(interval(model_boot, level))
        rows.append(summary_row("mae_model", label, n, metrics["mae"], model_boot, level))
        rho_boot = spearman_rows(y[idx], pred[idx]) if n >= MIN_RANK else np.full(n_boot, np.nan)
        metrics["rho_ci"] = list(interval(rho_boot, level))
        rows.append(summary_row("spearman_rho", label, n, metrics["rho"], rho_boot, level))
        for control in CONTROLS:
            values = part[f"pred_{control}"].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                metrics["controls"][control] = None
                continue
            c_err = np.abs(y - values)
            c_boot = c_err[idx].mean(axis=1)
            diff = c_boot - model_boot
            with np.errstate(invalid="ignore", divide="ignore"):
                gain_boot = 100 * diff / c_boot
            c_mae = float(c_err.mean())
            gain = 100 * (c_mae - metrics["mae"]) / c_mae if c_mae > 0 else None
            metrics["controls"][control] = {"mae": c_mae, "mae_ci": list(interval(c_boot, level)),
                                            "difference": c_mae - metrics["mae"], "difference_ci": list(interval(diff, level)),
                                            "improvement_pct": gain, "improvement_ci": list(interval(gain_boot, level))}
            rows.append(summary_row(f"mae_{control}", label, n, c_mae, c_boot, level))
            rows.append(summary_row(f"difference_{control}", label, n, c_mae - metrics["mae"], diff, level))
            rows.append(summary_row(f"improvement_pct_{control}", label, n, gain, gain_boot, level))
    available = {c: v for c, v in metrics["controls"].items() if v is not None}
    strongest = min(available, key=lambda c: (available[c]["mae"], CONTROLS.index(c))) if available else None

    hyp: dict = {}
    low, high = (metrics.get("mae_ci") or [None, None]) if judged else (None, None)
    hyp["H1"] = {"verdict": h1_verdict(low, high, refs["cv_mae"]), "reference": refs["cv_mae"], "mae": metrics["mae"],
                 "interval": [low, high]}
    hyp["H2"] = {"verdict": h2_verdict(low, high, refs["strict_mae"]), "reference": refs["strict_mae"],
                 "mae": metrics["mae"], "interval": [low, high]}
    s = available.get(strongest) if judged else None
    verdict, zero = h3_verdict(None if s is None else s["improvement_pct"], *(s["difference_ci"] if s else (None, None)),
                               float(ext["min_effect_pct"]))
    hyp["H3"] = {"verdict": verdict, "strongest": strongest if judged else None,
                 "improvement_pct": None if s is None else s["improvement_pct"],
                 "improvement_ci": None if s is None else s["improvement_ci"],
                 "difference_ci": None if s is None else s["difference_ci"], "indistinguishable_from_zero": zero,
                 "min_effect_pct": float(ext["min_effect_pct"])}
    r_low, r_high = (metrics.get("rho_ci") or [None, None]) if judged else (None, None)
    verdict, below = h4_verdict(r_low, r_high, refs.get("test_rho"))
    hyp["H4"] = {"verdict": verdict, "rho": metrics["rho"], "interval": [r_low, r_high], "test_rho": refs.get("test_rho"),
                 "below_internal": below}

    new = predicted.loc[predicted["set"].isin(("P", "S"))].reset_index(drop=True)
    groups = h5_groups(new, int(ext["min_group"]))
    if groups is None:
        hyp["H5"] = {"verdict": NOT_EVALUABLE, "comparison": None, "n_low": None, "n_high": None}
    else:
        name, g_low, g_high = groups
        e_low, e_high = g_low["abs_error"].to_numpy(dtype=float), g_high["abs_error"].to_numpy(dtype=float)
        rng = np.random.default_rng(seed)
        b_low = e_low[resample(len(e_low), n_boot, rng)].mean(axis=1)
        b_high = e_high[resample(len(e_high), n_boot, rng)].mean(axis=1)
        diff = b_high - b_low
        d_low, d_high = interval(diff, level)
        hyp["H5"] = {"verdict": h5_verdict(d_low, d_high), "comparison": name, "n_low": int(len(e_low)),
                     "n_high": int(len(e_high)), "mae_low": float(e_low.mean()), "mae_high": float(e_high.mean()),
                     "difference": float(e_high.mean() - e_low.mean()), "interval": [d_low, d_high]}
        rows.append(summary_row("h5_difference", name, len(e_low) + len(e_high), hyp["H5"]["difference"], diff, level))

    by_set = {}
    for name in SETS:
        sub = predicted.loc[predicted["set"].eq(name)]
        e = sub["abs_error"].to_numpy(dtype=float)
        entry = {"n": int(len(sub)), "mae": float(e.mean()) if len(e) else None, "mae_ci": [None, None]}
        if len(e):
            draws = e[resample(len(e), n_boot, np.random.default_rng(seed))].mean(axis=1)
            entry["mae_ci"] = list(interval(draws, level))
            rows.append(summary_row("mae_model", name, len(e), entry["mae"], draws, level))
        by_set[name] = entry

    k_rows = predicted.loc[predicted["set"].eq("K")]
    lit = k_rows.loc[k_rows["literature_cast_median"].notna()]
    replicated = alloys.loc[alloys["n_rows"].astype(int) >= 2, "y_sd"].dropna()
    descriptive = {
        "D1": {"n_matched": int(len(lit)),
               "lab_vs_literature_mae": float(np.mean(np.abs(lit["y_ext"] - lit["literature_cast_median"])))
               if len(lit) else None, "n_k": int(len(k_rows)), "model_mae_k": by_set["K"]["mae"]},
        "D2": {"n_replicated": int(len(replicated)),
               "median_sd": float(replicated.median()) if len(replicated) else None},
        "D3": {"family_oof_mae": refs.get("family_oof_mae"), "n_records": refs.get("family_oof_n_records")},
        "D4": {"n": int(len(new)), "rho": spearman(new["nearest_distance"], new["abs_error"])},
        "coverage": [{"coverage_status": status, "n": int(len(g)), "mae": float(g["abs_error"].mean()) if len(g) else None}
                     for status in COVERAGE_STATES
                     for g in [new.loc[new["coverage_status"].astype(str).eq(status)]]],
        "flags": [{"flag": flag, "n": int(len(g)), "mae": float(g["abs_error"].mean()) if len(g) else None}
                  for flag in COVERAGE_FLAGS
                  for g in [new.loc[new["coverage_flags"].fillna("").astype(str).str.split(";").map(lambda f, x=flag: x in f)]]],
    }
    results = {"main": {"sets": list(main), **metrics, "strongest_control": strongest, "judged": judged},
               "by_set": by_set, "hypotheses": hyp, "descriptive": descriptive}
    return results, rows


# -------------------------------------------------------------- evaluate


def predict_compositions(cfg: Mapping, bundle: Mapping, alloys: pd.DataFrame) -> pd.DataFrame:
    """predict_task of the locked task for each composition (alloy_id = its row ids), as `predict` would for
    an input row with processing and test_temperature from external.assume and no test_type or rt_ys."""
    if alloys.empty:
        return pd.DataFrame(columns=["predicted", "coverage_status", "coverage_flags", "unseen_elements", "warnings",
                                     "reason"])
    assume = cfg["external"]["assume"]
    text = pd.DataFrame({"alloy_id": alloys["alloy_ids"].to_numpy(), "formula": alloys["formula"].to_numpy(),
                         "processing": assume["processing"], "test_type": None,
                         "test_temperature": repr(float(assume["test_temperature"])), "rt_ys": None},
                        index=range(len(alloys))).astype(object).where(lambda f: f.notna(), None)
    parsed = parse_inputs(text, cfg)
    out = predict_task(cfg["external"]["task"], bundle, parsed, cfg)
    out.index = alloys.index
    return out


def _clear_outputs() -> None:
    for name in (*OUTPUT_FILES, RESULT_FILE):
        (folder() / name).unlink(missing_ok=True)


def evaluate(cfg: Mapping) -> dict:
    """Evaluate the locked model on the external data after the guards; writes runs/external/."""
    ext = cfg["external"]
    if archived_reason(cfg):
        raise GuardError(archived_reason(cfg))
    registration = read_registration()
    check_registration(cfg, registration)
    source = ensure_file(cfg, require_sha256=True)
    changed = config_changed(ext, registration)
    dev = development_side(cfg)
    model = locked_model_check(dev, registration)
    candidates = nearest_candidates(dev.dev, ext)
    if table_sha256(candidates) != registration["controls"]["nearest_alloy"]["table_sha256"]:
        raise GuardError("the nearest_alloy candidates differ from the registered table (sha256): the development "
                         "records of the locked task changed")

    rows = read_rows(cfg)
    alloys = merge_compositions(rows)
    bundle = dev.bundle
    known = set(element_frame(bundle)["element"])
    alloys["set"] = assign_sets(alloys, known, dev.dev["comp_key"].tolist(), float(ext["match_tol"]))
    counts = {name: int(alloys["set"].eq(name).sum()) for name in SETS}
    main = main_sets(counts, int(ext["min_primary"]))
    needed = sorted({el for key in alloys.loc[alloys["set"].eq("S"), "comp_key"] for el in key_fractions(key)} - known)
    extension = dictionary_extension(bundle, needed) if needed else []
    registered_rows = {row["element"]: row for row in registration["dictionary"]["extension_rows"]}
    for row in extension:
        if registered_rows.get(row["element"]) != row:
            raise GuardError(f"the dictionary row of {row['element']} differs from the registered one")

    result = pd.DataFrame(index=alloys.index, columns=["predicted", "coverage_status", "coverage_flags",
                                                      "unseen_elements", "warnings", "reason"], dtype=object)
    for in_s, use in ((False, bundle), (True, extended_bundle(bundle, extension))):
        part = alloys.loc[alloys["set"].eq("S") == in_s]
        if len(part):
            result.loc[part.index] = predict_compositions(cfg, use, part)[list(result.columns)].to_numpy(dtype=object)
    alloys = alloys.join(result)
    alloys["predicted"] = pd.to_numeric(alloys["predicted"], errors="coerce")
    alloys["abs_error"] = (alloys["predicted"] - alloys["y_ext"]).abs()
    controls = registration["controls"]
    alloys["pred_mean"] = controls["mean"]["value"]
    alloys["pred_family_mean"] = controls["family_mean"]["value"]
    nearest = [nearest_alloy(key, candidates) for key in alloys["comp_key"]]
    alloys["pred_nearest_alloy"] = [v for v, _ in nearest]
    alloys["nearest_distance"] = [d for _, d in nearest]
    cast = dev.dataset.loc[dev.dataset["processing"].astype(str).eq(ext["assume"]["processing"])]
    alloys["literature_cast_median"] = [literature_median(key, cast, float(ext["match_tol"])) if s == "K" else None
                                        for key, s in zip(alloys["comp_key"], alloys["set"], strict=True)]
    not_predicted = alloys.loc[alloys["predicted"].isna()]
    for _, row in not_predicted.iterrows():
        log.warning("external: %s not predicted: %s", row["alloy_ids"], row["reason"])

    analysis, boot_rows = analyse(alloys, registration, ext, main)
    _clear_outputs()
    out_dir = folder()
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {ALLOYS_FILE: alloys[list(ALLOY_COLUMNS)], ROWS_FILE: rows,
              BOOTSTRAP_FILE: pd.DataFrame(boot_rows, columns=list(BOOTSTRAP_COLUMNS))}
    files = {}
    for name, table in tables.items():
        path = write_csv(table, out_dir / name)
        files[name] = {"rows": int(len(table)), "sha256": sha256_file(path)}
    excluded = rows.loc[rows["excluded"].astype(bool)]
    record = {
        "protocol": ext["protocol"], "spec_version": SPEC_VERSION, "run_id": make_run_id(), "created_at": now_iso(),
        "code_commit": code_commit(paths.ROOT), "config_name": cfg["config_name"],
        "registration_sha256": sha256_file(registration_path()), "registered_at": registration["registered_at"],
        "config_sha256": block_sha256(ext, with_change_log=True),
        "registered_config_sha256": registration["external_config_sha256"], "config_changed_after_registration": changed,
        "change_log": to_native(ext["change_log"]),
        "source": {"doi": ext["source"]["doi"], "file": source["path"], "sha256": source["sha256"], "md5": source["md5"],
                   "bytes": source["bytes"], "n_rows": int(len(rows))},
        "locked_model": model,
        "rows": {"n_rows": int(len(rows)), "n_excluded": int(len(excluded)),
                 "exclusions": {reason: int(excluded["exclusion_reasons"].str.contains(reason).sum())
                                for reason in EXCLUSION_REASONS},
                 "n_sum_off": int(rows["sum_off"].astype(bool).sum()),
                 "sum_off_ids": rows.loc[rows["sum_off"].astype(bool), "alloy_id"].tolist()},
        "sets": {"n_compositions": int(len(alloys)), **counts, "main": list(main),
                 "n_main": int(alloys["set"].isin(main).sum()),
                 "main_reason": (f"P has {counts['P']} compositions (min_primary {ext['min_primary']})"),
                 "n_not_predicted": int(len(not_predicted)), "n_merged_rows": int(len(rows) - len(excluded) - len(alloys))},
        "dictionary_extension": {"elements": needed, "rows": extension},
        "references": registration["references"],
        "controls": {"mean": controls["mean"]["value"], "family_mean": controls["family_mean"]["value"],
                     "nearest_alloy": {"n_candidates": int(len(candidates)),
                                       "table_sha256": controls["nearest_alloy"]["table_sha256"]}},
        **analysis,
        "bootstrap": dict(ext["bootstrap"]),
        "files": files,
        "software": software_versions(),
    }
    write_json(to_native(record), out_dir / RESULT_FILE)
    h = record["hypotheses"]
    log.info("external: %d row(s), %d excluded, %d composition(s) (P %d, S %d, K %d), main set %s (n=%d): MAE %s; "
             "H1 %s, H2 %s, H3 %s, H4 %s, H5 %s; wrote %s", len(rows), len(excluded), len(alloys), counts["P"],
             counts["S"], counts["K"], "+".join(main), record["main"]["n"], record["main"]["mae"], h["H1"]["verdict"],
             h["H2"]["verdict"], h["H3"]["verdict"], h["H4"]["verdict"], h["H5"]["verdict"], paths.rel_to_root(out_dir))
    return record


# ------------------------------------------------------------------- git


def _git(root: Path, *args: str) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, encoding="utf-8",
                              errors="replace", check=False)
    except FileNotFoundError:
        return None


def registration_commit(root: Path | None = None) -> str | None:
    """The commit that added docs/external_registration.json (git log --diff-filter=A); None outside git or
    before it is committed."""
    result = _git(root or paths.ROOT, "log", "--diff-filter=A", "--format=%H", "--", REGISTRATION_FILE)
    if result is None or result.returncode != 0:
        return None
    commits = result.stdout.split()
    return commits[-1] if commits else None


def is_ancestor(ancestor: str, commit: str, root: Path | None = None) -> bool | None:
    """git merge-base --is-ancestor; None when git cannot tell (unknown commit, no git)."""
    result = _git(root or paths.ROOT, "merge-base", "--is-ancestor", ancestor, commit)
    if result is None or result.returncode not in (0, 1):
        return None
    return result.returncode == 0


# ------------------------------------------------------------------- CLI


def archived_reason(cfg: Mapping) -> str | None:
    """Why the external validation is archived (report.external_spec is not the current spec_version), or None."""
    tested = cfg["report"]["external_spec"]
    if tested == SPEC_VERSION:
        return None
    return (f"archived: EV1 tested the locked model of spec_version {tested} (report.external_spec) and the "
            f"current spec_version is {SPEC_VERSION}; the external values have been seen, so testing a retrained "
            "model on them again would not be a registered test (docs/design_decisions.md, Protocol 2.3)")


def skip_reason(cfg: Mapping, task_ids: Sequence[str]) -> str | None:
    """Why the external step does nothing (run_all skips it); None when it runs."""
    ext = cfg["external"]
    archived = archived_reason(cfg)
    if archived:
        return archived
    if not ext["enabled"]:
        return f"external.enabled is false in config {cfg['config_name']!r}"
    if ext["task"] not in task_ids:
        return f"external.task {ext['task']} is not among the selected tasks"
    if not registration_path().is_file():
        return (f"not registered ({REGISTRATION_FILE} is missing; see docs/development.md, External validation)")
    return None


def main(argv: list[str] | None = None) -> int:
    parser = base_parser("external", "External validation EV1 of the locked model (docs/design_decisions.md).")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inspect", action="store_true",
                      help="download the external file; show its hashes, size, line count, column names and the "
                           "Figshare license field (no data value)")
    mode.add_argument("--register", action="store_true",
                      help=f"write {REGISTRATION_FILE} once from the header and the development-side results "
                           "(no data row is read)")
    args = parser.parse_args(argv)
    setup_logging("external", args.log_level)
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
    ext = cfg["external"]
    archived = archived_reason(cfg)
    if archived:
        log.error("external: refused, %s", archived)
        return 1
    if not ext["enabled"]:
        log.info("external: external.enabled is false in config %r; nothing to do", cfg["config_name"])
        return 0
    if ext["task"] not in task_ids:
        log.info("external: external.task %s is not among the selected tasks; nothing to do", ext["task"])
        return 0
    try:
        if args.inspect:
            print("\n".join(inspect(cfg)), flush=True)
        elif args.register:
            register(cfg)
        else:
            with timed(log, "external"):
                evaluate(cfg)
    except DownloadError as exc:
        log.error("download failed: %s", exc)
        log.error("download %s by hand and save it as %s, then run again", ext["source"]["url"],
                  ext["source"]["raw_file"])
        return 1
    except ExternalError as exc:
        log.error("external: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
