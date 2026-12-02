"""Shared pytest setup: `db` tests are skipped without the optional db
dependencies (SQLAlchemy, psycopg) or without DATABASE_URL, `bo`
tests without the optional bo dependencies (torch, botorch, gpytorch), and `prepared` runs
`prepare` once on the fetched data in a temporary ROOT."""

import os
import shutil

import pytest


def pytest_collection_modifyitems(config, items):
    from mpeaml.bo_sim import INSTALL_HINT, missing_bo_dependencies
    from mpeaml.extras import DB_INSTALL_HINT, missing_db_dependencies

    skips = {}
    missing_db = missing_db_dependencies()
    if missing_db:
        skips["db"] = pytest.mark.skip(reason=f"{', '.join(missing_db)} not installed ({DB_INSTALL_HINT})")
    elif not os.environ.get("DATABASE_URL", "").strip():
        skips["db"] = pytest.mark.skip(reason="DATABASE_URL is not set (db tests need PostgreSQL)")
    missing = missing_bo_dependencies()
    if missing:
        skips["bo"] = pytest.mark.skip(reason=f"{', '.join(missing)} not installed ({INSTALL_HINT})")
    for item in items:
        for marker, skip in skips.items():
            if marker in item.keywords:
                item.add_marker(skip)


@pytest.fixture(scope="session")
def prepared(tmp_path_factory):
    """`prepare --source csv` for every task with ROOT in a temporary folder (the repository's
    data/ and runs/ are not touched). Returns the root, the config and task.json per task."""
    from mpeaml import paths, prepare
    from mpeaml.config import resolve_config
    from mpeaml.fetch import raw_path

    cfg = resolve_config()
    source = raw_path(cfg)
    if not source.is_file():
        pytest.skip("raw data not fetched (python -m mpeaml.fetch)")
    root = tmp_path_factory.mktemp("root")
    target = root / cfg["data"]["raw_file"]
    target.parent.mkdir(parents=True)
    shutil.copyfile(source, target)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(paths, "ROOT", root)
        tasks = prepare.run(cfg, "csv")
    return {"root": root, "cfg": cfg, "tasks": tasks}
