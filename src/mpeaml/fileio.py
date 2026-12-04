"""File I/O rules: CSV/JSON formats, sha256, manifest, fingerprint, versions."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import subprocess
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .paths import ROOT

CSV_ENCODING = "utf-8-sig"
# Columns always read as strings (IDs must not turn into numbers).
ID_COLUMNS = (
    "record_id", "target_record_id", "reference_record_id",
    "alloy_id", "prediction_id", "run_id", "scheme_id",
)
# Recorded in selection.json and bundles; "python" is always added.
SOFTWARE_PACKAGES = (
    "numpy", "pandas", "scikit-learn", "optuna", "lightgbm", "shap", "joblib", "pymatgen",
)
# Changes under these paths mark the code commit as dirty.
CODE_PATHS = ("src", "configs", "db", "pyproject.toml", "requirements.txt")
# Code commit of a checkout without git metadata (the Docker image: a build argument). Read only
# when ROOT is not a git repository; a value that is not a full commit hash is ignored.
CODE_COMMIT_ENV = "MPEAML_CODE_COMMIT"
_COMMIT_PATTERN = re.compile(r"[0-9a-f]{40}(-dirty)?")


def now_iso() -> str:
    """Current UTC time, ISO 8601 with seconds (for created_at)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write(path: str | os.PathLike[str], write: Callable[[Path], object]) -> Path:
    """Write to a temporary sibling, then replace the target."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


# ------------------------------------------------------------------- CSV


def write_csv(frame: pd.DataFrame, path: str | os.PathLike[str]) -> Path:
    """Write utf-8-sig CSV with '\\n' line endings and no index; missing values become empty fields."""
    return _atomic_write(
        path, lambda tmp: frame.to_csv(tmp, index=False, encoding=CSV_ENCODING, lineterminator="\n")
    )


def append_csv(frame: pd.DataFrame, path: str | os.PathLike[str], columns: Iterable[str]) -> Path:
    """Append rows to a CSV written by write_csv (created with a header when absent). The
    existing header must equal `columns`; existing rows are never rewritten."""
    path, columns = Path(path), list(columns)
    if not path.is_file() or path.stat().st_size == 0:
        return write_csv(frame[columns], path)
    header = read_csv(path, nrows=0).columns.tolist()
    if header != columns:
        raise ValueError(f"{path.name}: header {header} differs from the expected columns {columns}")
    with open(path, "a", encoding="utf-8", newline="") as handle:
        frame[columns].to_csv(handle, index=False, header=False, lineterminator="\n")
    return path


def read_csv(path: str | os.PathLike[str], str_columns: Iterable[str] = (), **kwargs: Any) -> pd.DataFrame:
    """Read a CSV written by write_csv: ID columns stay strings, only empty fields are missing,
    and floats parse exactly (round_trip)."""
    dtype = {name: str for name in (*ID_COLUMNS, *str_columns)}
    return pd.read_csv(
        path, encoding=CSV_ENCODING, dtype=dtype, keep_default_na=False, na_values=[""],
        float_precision="round_trip", **kwargs,
    )


# ------------------------------------------------------------------ JSON


def to_native(value: Any) -> Any:
    """Convert numpy/pandas scalars, arrays and tuples to JSON-native values; NaN/NA become None."""
    if value is None or type(value) in (str, bool, int):
        return value
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if math.isnan(number):
            return None
        if math.isinf(number):
            raise ValueError("infinite values cannot be stored as JSON")
        return number
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, str):
        return str(value)
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.ndarray):
        return [to_native(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [to_native(v) for v in value]
    if isinstance(value, Mapping):
        out = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"JSON keys must be strings, got {type(key).__name__} {key!r}")
            out[str(key)] = to_native(item)
        return out
    raise TypeError(f"no JSON-native form for {type(value).__name__}")


def json_problems(value: Any, path: str = "$") -> list[str]:
    """Where `value` is not JSON-native: exact dict/list/str/int/float/bool/None, finite floats only."""
    problems: list[str] = []
    _collect_problems(value, path, problems)
    return problems


def _collect_problems(value: Any, path: str, problems: list[str]) -> None:
    kind = type(value)
    if kind is float:
        if not math.isfinite(value):
            problems.append(f"{path}: non-finite float {value!r} (use None for missing)")
    elif value is None or kind in (str, int, bool):
        return
    elif kind is list:
        for i, item in enumerate(value):
            _collect_problems(item, f"{path}[{i}]", problems)
    elif kind is dict:
        for key, item in value.items():
            if type(key) is not str:
                problems.append(f"{path}: key {key!r} is not a string")
            _collect_problems(item, f"{path}.{key}", problems)
    else:
        problems.append(f"{path}: {kind.__name__} is not JSON-native")


def _require_native(value: Any) -> None:
    problems = json_problems(value)
    if problems:
        shown = "\n".join(f"  - {p}" for p in problems[:20])
        raise ValueError(f"value is not JSON-native ({len(problems)} problem(s)):\n{shown}")


def write_json(value: Any, path: str | os.PathLike[str]) -> Path:
    """Write JSON-native data (UTF-8, indent 2, no NaN/Infinity); read_json returns an equal object."""
    _require_native(value)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    return _atomic_write(path, lambda tmp: tmp.write_text(text, encoding="utf-8", newline="\n"))


def read_json(path: str | os.PathLike[str]) -> Any:
    """Read JSON, rejecting NaN/Infinity literals."""
    with open(path, encoding="utf-8") as handle:
        return json.load(handle, parse_constant=_reject_constant)


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-standard JSON constant {name}")


def json_round_trip(value: Any) -> Any:
    """`value` written as JSON and read back (to check that a record survives the round trip)."""
    _require_native(value)
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False), parse_constant=_reject_constant)


# ---------------------------------------------------------------- joblib


def write_joblib(value: Any, path: str | os.PathLike[str], compress: int = 3) -> Path:
    """joblib.dump through a temporary sibling (a partly written file never replaces the target)."""
    import joblib

    return _atomic_write(path, lambda tmp: joblib.dump(value, tmp, compress=compress))


def read_joblib(path: str | os.PathLike[str]) -> Any:
    import joblib

    return joblib.load(path)


# ------------------------------------------------- hashes and manifests


def sha256_file(path: str | os.PathLike[str], chunk_size: int = 1 << 20) -> str:
    """Hex sha256 of a file's bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(
    path: str | os.PathLike[str],
    files: Iterable[str | os.PathLike[str]],
    *,
    spec_version: str,
    data_commit: str,
    raw_sha256: str,
    created_at: str | None = None,
) -> dict:
    """Write data_manifest.json; "files" keys are paths relative to the manifest's folder.

    CSV entries get rows/columns as read by read_csv; other files get None.
    """
    path = Path(path)
    base = path.parent.resolve()
    entries = {}
    for file in files:
        file = Path(file).resolve()
        rows, columns = read_csv(file).shape if file.suffix.lower() == ".csv" else (None, None)
        entries[file.relative_to(base).as_posix()] = {
            "rows": rows, "columns": columns, "sha256": sha256_file(file),
        }
    manifest = {
        "spec_version": spec_version,
        "data_commit": data_commit,
        "raw_sha256": raw_sha256,
        "created_at": created_at or now_iso(),
        "files": dict(sorted(entries.items())),
    }
    write_json(manifest, path)
    return manifest


def check_manifest(path: str | os.PathLike[str]) -> list[str]:
    """Re-hash every file listed in a manifest; returns the problems (empty when all match)."""
    path = Path(path)
    problems = []
    for name, entry in read_json(path)["files"].items():
        file = path.parent / name
        if not file.is_file():
            problems.append(f"{name}: missing")
        elif (digest := sha256_file(file)) != entry["sha256"]:
            problems.append(f"{name}: sha256 {digest} differs from manifest {entry['sha256']}")
    return problems


def task_fingerprint(
    dataset_sha256: str, folds_sha256: str | None, feature_groups: dict, split: dict
) -> str:
    """sha256 of json.dumps({dataset_sha256, folds_sha256, feature_groups, split},
    sort_keys=True, ensure_ascii=False), as defined."""
    payload = {
        "dataset_sha256": dataset_sha256,
        "folds_sha256": folds_sha256,
        "feature_groups": feature_groups,
        "split": split,
    }
    _require_native(payload)
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ------------------------------------------------------------- versions


def software_versions(packages: Iterable[str] = SOFTWARE_PACKAGES) -> dict[str, str | None]:
    """Python version and installed package versions (None when not installed)."""
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def code_commit(root: str | os.PathLike[str] = ROOT) -> str | None:
    """git_code_commit; outside git, the MPEAML_CODE_COMMIT value (Docker build argument) when
    it is a full commit hash; else None."""
    return git_code_commit(root) or env_code_commit()


def git_code_commit(root: str | os.PathLike[str] = ROOT) -> str | None:
    """HEAD of the git repository at `root`, with '-dirty' if CODE_PATHS have uncommitted
    or untracked changes; None if git is missing or `root` is not a repository top level."""
    try:
        top = _git(root, "rev-parse", "--show-toplevel")
        head = _git(root, "rev-parse", "HEAD")
        status = _git(root, "status", "--porcelain", "--untracked-files=all", "--", *CODE_PATHS)
    except FileNotFoundError:  # git executable not installed
        return None
    if top is None or head is None or Path(top).resolve() != Path(root).resolve():
        return None
    return head if status == "" else f"{head}-dirty"


def env_code_commit() -> str | None:
    """MPEAML_CODE_COMMIT when it is a 40-character commit hash (optionally '-dirty'), else None."""
    value = os.environ.get(CODE_COMMIT_ENV, "").strip()
    return value if _COMMIT_PATTERN.fullmatch(value) else None


def working_tree_changes(root: str | os.PathLike[str] = ROOT) -> list[str] | None:
    """Paths with uncommitted or untracked changes in the whole git working tree at `root`
    (`git status --porcelain`, ignored files excluded); None if git or the repository is missing."""
    try:
        status = _git(root, "status", "--porcelain", "--untracked-files=all")
    except FileNotFoundError:
        return None
    if status is None:
        return None
    return [line[3:] for line in status.splitlines() if line.strip()]


def _git(root: str | os.PathLike[str], *args: str) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True, encoding="utf-8", errors="replace", check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None
