"""Optional dependencies of PostgreSQL mode (the `db` extra of pyproject.toml).

CSV mode, the default, needs neither SQLAlchemy nor psycopg, so `prepare`, `run_all` and the
tests import the database code only when PostgreSQL mode is asked for. This module imports
nothing optional itself. The bo extra has its own check in bo_sim.
"""

from __future__ import annotations

import importlib.util

DB_DEPENDENCIES = ("sqlalchemy", "psycopg")
DB_INSTALL_HINT = 'pip install -e ".[db]"   (SQLAlchemy and psycopg 3; PostgreSQL mode only)'


class MissingDependencyError(RuntimeError):
    """An optional dependency group needed by the requested mode is not installed."""


def missing_db_dependencies() -> list[str]:
    """The packages of the db extra that are not installed."""
    return [name for name in DB_DEPENDENCIES if importlib.util.find_spec(name) is None]


def require_db() -> None:
    """Raise MissingDependencyError with the install command when the db extra is incomplete."""
    missing = missing_db_dependencies()
    if missing:
        raise MissingDependencyError(
            f"PostgreSQL mode needs the optional package(s) {', '.join(missing)}. Install them with:\n  {DB_INSTALL_HINT}")
