"""Load the normalized tables and views into PostgreSQL.

    python -m mpeaml.load_db [--config FILE] [--log-level LEVEL]

The connection comes only from DATABASE_URL. Schema mpea is dropped and recreated. Needs the
optional db extra (pip install -e ".[db]"); without it the command stops with that hint.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

from .cli import base_parser, close_logging, setup_logging, timed
from .config import ConfigError, resolve_config, select_tasks
from .extras import MissingDependencyError, missing_db_dependencies, require_db
from .fetch import DataVersionError, raw_path, verify_raw
from .normalize import NormalizeError, normalize_raw, read_raw

log = logging.getLogger("mpeaml.load_db")  # not __name__: it is "__main__" under `python -m`


def run(cfg: Mapping) -> dict[str, int]:
    """Verify the raw file, normalize it (same code as CSV mode) and load the database."""
    require_db()
    from .db import SCHEMA, get_engine, load_tables  # optional db extra

    path = raw_path(cfg)
    verify_raw(cfg, path)
    engine = get_engine()  # fails early without DATABASE_URL; connects on first use
    try:
        with timed(log, "normalize raw data"):
            normalized = normalize_raw(read_raw(path), cfg)
        with timed(log, f"load schema {SCHEMA}"):
            return load_tables(engine, normalized.tables(), cfg)
    finally:
        engine.dispose()


def main(argv: list[str] | None = None) -> int:
    parser = base_parser("load_db", "Load the normalized tables and views into PostgreSQL.")
    args = parser.parse_args(argv)
    setup_logging("load_db", args.log_level)
    try:
        return _main(args)
    finally:
        close_logging()


def _main(args) -> int:
    try:
        cfg = resolve_config(args.config)
        select_tasks(cfg, args.tasks)  # validated for consistency; the load is task independent
    except ConfigError as exc:
        log.error("%s", exc)
        return 2
    try:
        run(cfg)
    except (DataVersionError, MissingDependencyError, NormalizeError) as exc:
        log.error("%s", exc)
        return 1
    except Exception as exc:
        if missing_db_dependencies():
            raise
        from .db import describe_error

        message = describe_error(exc)
        if message is None:
            raise
        log.error("%s", message)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
