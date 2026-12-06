"""Committed files carry no local paths of the machine that made them, and the executed notebooks
carry no errors. Regenerated reports, notebooks and figures are committed after each production run,
so these checks keep a local home directory or a failed cell from slipping in with them."""

import json
import re
import subprocess

import pytest

from mpeaml import paths

TEXT_SUFFIXES = {".md", ".ipynb", ".py", ".yaml", ".yml", ".json", ".txt", ".toml", ".cfg", ".sql", ".csv", ".example"}
LOCAL_PATH = re.compile(r"[A-Za-z]:(\\\\|\\|/)Users(\\\\|\\|/)|/home/[a-z][\w.-]*/|/Users/[A-Za-z][\w.-]*/")
SELF = "tests/test_hygiene.py"


def tracked_files() -> list[str]:
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=paths.ROOT, capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout (e.g. the Docker image): nothing committed to check")
    return [f for f in out.stdout.decode("utf-8").split("\0") if f]


def test_committed_text_files_hold_no_local_paths():
    found = []
    for rel in tracked_files():
        path = paths.ROOT / rel
        if rel == SELF or path.suffix not in TEXT_SUFFIXES or not path.is_file():
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if LOCAL_PATH.search(line):
                found.append(f"{rel}:{number}: {line.strip()[:120]}")
    assert not found, "local paths in committed files:\n" + "\n".join(found)


def test_executed_notebooks_hold_no_errors():
    notebooks = sorted((paths.ROOT / "notebooks").glob("*.ipynb"))
    if not notebooks:
        pytest.skip("no notebooks")
    found = []
    for nb in notebooks:
        cells = json.loads(nb.read_text(encoding="utf-8"))["cells"]
        for i, cell in enumerate(cells):
            for out in cell.get("outputs", []):
                text = "".join(out.get("text", ""))
                if out.get("output_type") == "error" or (out.get("name") == "stderr" and "Traceback" in text):
                    found.append(f"{nb.name} cell {i}: {out.get('ename') or 'stderr traceback'}")
    assert not found, "errors in executed notebooks:\n" + "\n".join(found)
