"""Repository root and standard locations."""

from __future__ import annotations

import os
import re
from pathlib import Path

ROOT_ENV = "MPEAML_ROOT"


def find_root() -> Path:
    """Return MPEAML_ROOT if set, else the directory two levels above src/mpeaml."""
    env = os.environ.get(ROOT_ENV, "").strip()
    if env:
        root = Path(env).expanduser().resolve()
        if not root.is_dir():
            raise NotADirectoryError(f"{ROOT_ENV} is not a directory: {env}")
        return root
    root = Path(__file__).resolve().parents[2]
    if not (root / "pyproject.toml").is_file():
        raise RuntimeError(
            f"repository root not found above the installed package; set {ROOT_ENV} "
            "(needed for non-editable installs such as Docker)"
        )
    return root


ROOT = find_root()


def _task_part(task_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_]+", task_id):
        raise ValueError(f"invalid task_id for a path: {task_id!r}")
    return task_id


def data_dir() -> Path:
    return ROOT / "data"


def raw_dir() -> Path:
    return ROOT / "data" / "raw"


def processed_dir() -> Path:
    return ROOT / "data" / "processed"


def run_dir(task_id: str | None = None) -> Path:
    """runs/ or runs/<task_id>/."""
    base = ROOT / "runs"
    return base if task_id is None else base / _task_part(task_id)


def model_dir(task_id: str | None = None) -> Path:
    """models/ or models/<task_id>/."""
    base = ROOT / "models"
    return base if task_id is None else base / _task_part(task_id)


def bo_dir(task_id: str | None = None) -> Path:
    """runs/bo/ or runs/bo/<task_id>/ (retrospective BO simulation)."""
    base = ROOT / "runs" / "bo"
    return base if task_id is None else base / _task_part(task_id)


def external_dir() -> Path:
    """runs/external/ (external validation; the external file itself goes to data/external/)."""
    return ROOT / "runs" / "external"


def joint_dir() -> Path:
    """runs/joint/ (joint evaluation of two properties; descriptive only)."""
    return ROOT / "runs" / "joint"


def log_dir() -> Path:
    return ROOT / "runs" / "logs"


def predictions_dir() -> Path:
    return ROOT / "predictions"


def reports_dir() -> Path:
    return ROOT / "reports"


def figures_dir() -> Path:
    return ROOT / "figures"


def from_root(rel: str | os.PathLike[str]) -> Path:
    """Resolve a ROOT-relative path taken from the config; absolute paths are rejected."""
    path = Path(rel)
    if path.is_absolute() or path.drive:
        raise ValueError(f"expected a path relative to ROOT, got {rel!s}")
    return ROOT / path


def rel_to_root(path: str | os.PathLike[str]) -> str:
    """ROOT-relative POSIX path for records; raises ValueError outside ROOT."""
    return Path(path).resolve().relative_to(ROOT).as_posix()
