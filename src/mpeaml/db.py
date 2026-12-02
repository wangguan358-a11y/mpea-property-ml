"""PostgreSQL access: connection, SQL files, loading and reading the four tables.

The connection comes only from the DATABASE_URL environment variable. Passwords are never
logged: URLs are rendered with the password hidden and error texts are redacted.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from urllib.parse import quote, quote_plus

import numpy as np
import pandas as pd
import sqlalchemy as sa
from sqlalchemy.engine import URL, Connection, Engine, make_url
from sqlalchemy.exc import ArgumentError, OperationalError

from .config import TARGET_COLUMNS
from .fileio import to_native
from .normalize import TABLE_NAMES, TABLES, canonical_table
from .paths import ROOT

log = logging.getLogger(__name__)

ENV_VAR = "DATABASE_URL"
DRIVER = "postgresql+psycopg"
SCHEMA = "mpea"
DB_DIR = ROOT / "db"
SCHEMA_SQL = DB_DIR / "schema.sql"
VIEWS_SQL = DB_DIR / "views.sql"
QUERIES_DIR = DB_DIR / "queries"
LOAD_ORDER = ("source_references", "elements", "records", "record_elements")  # referenced tables first

# Quality checks: db/queries/check_<name>.sql reads the view; keys identify a row.
CHECKS = {
    "element_usage": ("v_element_usage", ("element",)),
    "property_coverage": ("v_property_coverage", ("property", "test_type", "temperature_class")),
    "duplicate_input_keys": ("v_duplicate_input_keys", ("comp_key", "processing", "test_type", "test_temperature")),
    "reference_candidates": ("v_reference_candidates", ("target_record_id", "reference_record_id")),
}

_PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
_SQL_WORD = re.compile(r"[A-Za-z0-9_]+")
_DOLLAR_TAG = re.compile(r"\$(?:[A-Za-z_][A-Za-z0-9_]*)?\$")


class DatabaseConfigError(RuntimeError):
    """DATABASE_URL is missing or unusable (the message never contains its value)."""


# ------------------------------------------------------------ connection


def database_url(environ: Mapping[str, str] | None = None) -> URL:
    """Parsed DATABASE_URL; plain postgresql:// URLs are switched to the psycopg 3 driver."""
    environ = os.environ if environ is None else environ
    text = environ.get(ENV_VAR, "").strip()
    if not text:
        raise DatabaseConfigError(
            f"{ENV_VAR} is not set (see .env.example: "
            "postgresql+psycopg://mpea:<password>@localhost:5432/mpea)"
        )
    try:
        url = make_url(text)
    except ArgumentError:
        raise DatabaseConfigError(f"{ENV_VAR} is not a valid database URL") from None
    if url.drivername in ("postgresql", "postgres"):
        url = url.set(drivername=DRIVER)
    if url.drivername != DRIVER:
        raise DatabaseConfigError(f"{ENV_VAR} must be a PostgreSQL URL for {DRIVER}, got {url.drivername!r}")
    return url


def redact_url(url: URL) -> str:
    """URL text with the password replaced by ***."""
    return url.render_as_string(hide_password=True)


def redact(text: str, url: URL | None = None) -> str:
    """`text` with the DATABASE_URL password (plain or URL-encoded) replaced by ***."""
    if url is None:
        try:
            url = database_url()
        except DatabaseConfigError:
            return text
    password = url.password
    if password:
        for form in {str(password), quote(str(password), safe=""), quote_plus(str(password))}:
            text = text.replace(form, "***")
    return text


def describe_error(exc: BaseException) -> str | None:
    """Log text for a PostgreSQL-mode failure (DATABASE_URL unusable, database unreachable),
    with the password redacted; None for any other exception (the caller re-raises it)."""
    if isinstance(exc, DatabaseConfigError):
        return str(exc)
    if isinstance(exc, OperationalError):
        return "database error: " + redact(str(exc.orig if exc.orig is not None else exc))
    return None


def get_engine(url: URL | None = None) -> Engine:
    """SQLAlchemy engine for DATABASE_URL (or `url`), UTF-8 client encoding."""
    url = database_url() if url is None else url
    log.info("database: %s", redact_url(url))
    return sa.create_engine(
        url,
        hide_parameters=True,
        pool_pre_ping=True,
        connect_args={"client_encoding": "utf8", "application_name": "mpeaml"},
    )


# -------------------------------------------------------------- SQL files


def _sql_list(values: Iterable[str], where: str) -> str:
    values = list(values)
    bad = [v for v in values if not isinstance(v, str) or not _SQL_WORD.fullmatch(v)]
    if bad or not values:
        raise ValueError(f"{where}: values must be non-empty words of [A-Za-z0-9_], got {bad or values}")
    return ", ".join(f"'{v}'" for v in values)


def _sql_float(value: float) -> str:
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"expected a finite number, got {value!r}")
    return f"CAST({number!r} AS double precision)"


def sql_params(cfg: Mapping) -> dict[str, str]:
    """Placeholder values for schema.sql and views.sql, rendered from the resolved config."""
    data = cfg["data"]
    low, high = data["rt_range"]
    keys = list(cfg["reference"]["keys"])
    _sql_list(keys, "reference.keys")
    return {
        "processing_vocab": _sql_list(data["processing_vocab"], "data.processing_vocab"),
        "test_type_vocab": _sql_list(data["test_type_vocab"], "data.test_type_vocab"),
        "element_categories": _sql_list(cfg["elements"]["categories"], "elements.categories"),
        "rt_min": _sql_float(low),
        "rt_max": _sql_float(high),
        "ys_positive": "TRUE" if "ys" in cfg["positive_targets"] else "FALSE",
        "reference_match": " AND ".join(f"t.{k} = c.{k}" for k in keys),
    }


def render_sql(text: str, params: Mapping[str, str], source: str = "SQL") -> str:
    """Replace {{name}} placeholders; every placeholder needs a value."""
    missing = sorted({m.group(1) for m in _PLACEHOLDER.finditer(text)} - set(params))
    if missing:
        raise ValueError(f"{source}: no value for placeholder(s) {', '.join(missing)}")
    return _PLACEHOLDER.sub(lambda m: params[m.group(1)], text)


def split_sql(text: str) -> list[str]:
    """Statements of a SQL script, without comments; ';' inside quotes does not split."""
    statements: list[str] = []
    buf: list[str] = []
    i, n = 0, len(text)
    while i < n:
        if text.startswith("--", i):
            end = text.find("\n", i)
            i = n if end < 0 else end
            continue
        if text.startswith("/*", i):
            end = text.find("*/", i + 2)
            if end < 0:
                raise ValueError("unterminated block comment")
            buf.append(" ")
            i = end + 2
            continue
        char = text[i]
        if char in "'\"":
            end = i + 1
            while True:
                end = text.find(char, end)
                if end < 0:
                    raise ValueError(f"unterminated {char} quote")
                if text.startswith(char * 2, end):
                    end += 2
                    continue
                break
            buf.append(text[i:end + 1])
            i = end + 1
            continue
        if char == "$" and (tag := _DOLLAR_TAG.match(text, i)):
            end = text.find(tag.group(0), tag.end())
            if end < 0:
                raise ValueError("unterminated dollar quote")
            end += len(tag.group(0))
            buf.append(text[i:end])
            i = end
            continue
        if char == ";":
            statement = "".join(buf).strip()
            if statement:
                statements.append(statement)
            buf = []
        else:
            buf.append(char)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        statements.append(tail)
    return statements


def _execute(conn: Connection, statement: str):
    # no_parameters: the DBAPI receives the text as is (no placeholder parsing of '%').
    return conn.exec_driver_sql(statement, execution_options={"no_parameters": True})


def apply_sql(conn: Connection, path: str | os.PathLike[str], params: Mapping[str, str]) -> int:
    """Run every statement of a SQL file on `conn`; returns the number of statements."""
    path = Path(path)
    statements = split_sql(path.read_text(encoding="utf-8"))
    for statement in statements:
        _execute(conn, render_sql(statement, params, path.name))
    log.info("applied %s (%d statements)", path.name, len(statements))
    return len(statements)


def read_query(conn: Connection, path: str | os.PathLike[str]) -> pd.DataFrame:
    """Result of a single-statement SQL file, columns as selected."""
    path = Path(path)
    statements = split_sql(path.read_text(encoding="utf-8"))
    if len(statements) != 1:
        raise ValueError(f"{path.name}: expected one statement, found {len(statements)}")
    result = _execute(conn, statements[0])
    return pd.DataFrame(result.all(), columns=list(result.keys()))


# ------------------------------------------------------------ load / read


def _table(name: str) -> sa.TableClause:
    return sa.table(name, *(sa.column(col) for col, _ in TABLES[name]), schema=SCHEMA)


def _rows(frame: pd.DataFrame) -> list[dict]:
    columns = list(frame.columns)
    values = [frame[col].tolist() for col in columns]
    return [dict(zip(columns, map(to_native, row), strict=True)) for row in zip(*values, strict=True)]


def table_counts(conn: Connection) -> dict[str, int]:
    return {name: int(_execute(conn, f"SELECT count(*) FROM {SCHEMA}.{name}").scalar_one()) for name in TABLE_NAMES}


def load_tables(engine: Engine, tables: Mapping[str, pd.DataFrame], cfg: Mapping) -> dict[str, int]:
    """Recreate schema mpea, insert the four tables and create the views in one transaction.

    Row counts are compared with `tables` before commit; any failure rolls everything back.
    """
    params = sql_params(cfg)
    frames = {name: canonical_table(name, tables[name]) for name in TABLE_NAMES}
    expected = {name: len(frame) for name, frame in frames.items()}
    with engine.begin() as conn:
        apply_sql(conn, SCHEMA_SQL, params)
        for name in LOAD_ORDER:
            if expected[name]:
                conn.execute(sa.insert(_table(name)), _rows(frames[name]))
            log.info("inserted %d rows into %s.%s", expected[name], SCHEMA, name)
        apply_sql(conn, VIEWS_SQL, params)
        counts = table_counts(conn)
        if counts != expected:
            raise RuntimeError(f"row counts after loading {counts} differ from the normalized tables {expected}")
    log.info("row counts match the normalized tables: %s", counts)
    return counts


def read_tables(engine: Engine) -> dict[str, pd.DataFrame]:
    """The four tables via db/queries/read_<table>.sql, with canonical dtypes."""
    with engine.connect() as conn:
        return {
            name: canonical_table(name, read_query(conn, QUERIES_DIR / f"read_{name}.sql"))
            for name in TABLE_NAMES
        }


# --------------------------------------------------------- quality checks


def pandas_check(name: str, tables: Mapping[str, pd.DataFrame], cfg: Mapping) -> pd.DataFrame:
    """pandas version of a quality-check view (reference candidates come instead)."""
    records, record_elements = tables["records"], tables["record_elements"]
    if name == "element_usage":
        used = record_elements.merge(
            records[["record_id", "comp_key", "doi"]], on="record_id", how="left", validate="many_to_one"
        )
        grouped = used.groupby("element", sort=True)
        usage = pd.DataFrame({
            "n_compositions": grouped["comp_key"].nunique(),
            "n_records": grouped.size(),
            "n_references": grouped["doi"].nunique(),
        })
        usage = usage.reindex(pd.Index(tables["elements"]["element"], name="element"), fill_value=0)
        return usage.reset_index()
    if name == "property_coverage":
        low, high = cfg["data"]["rt_range"]
        temperature = records["test_temperature"]
        temperature_class = np.select(
            [temperature.isna().to_numpy(), ((temperature >= low) & (temperature <= high)).to_numpy()],
            ["missing", "rt"], "non_rt",
        )
        parts = []
        for prop in TARGET_COLUMNS:
            has = records[prop].notna().to_numpy()
            parts.append(pd.DataFrame({
                "property": prop,
                "test_type": records.loc[has, "test_type"].to_numpy(),
                "temperature_class": temperature_class[has],
            }))
        frame = pd.concat(parts, ignore_index=True)
        keys = ["property", "test_type", "temperature_class"]
        return frame.groupby(keys, dropna=False, sort=True).size().rename("n_records").reset_index()
    if name == "duplicate_input_keys":
        keys = ["comp_key", "processing", "test_type", "test_temperature"]
        rows = records.loc[records["comp_key"].notna() & records["ys"].notna(), [*keys, "ys"]]
        grouped = rows.groupby(keys, dropna=False, sort=True)["ys"]
        out = pd.DataFrame({
            "n_records": grouped.size(),
            "n_distinct_ys": grouped.nunique(),
            "ys_min": grouped.min(),
            "ys_max": grouped.max(),
        }).reset_index()
        return out.loc[out["n_distinct_ys"] > 1].reset_index(drop=True)
    raise ValueError(f"no pandas version of check {name!r}")


def frames_match(a: pd.DataFrame, b: pd.DataFrame, keys: Iterable[str]) -> tuple[bool, str | None]:
    """Same columns and the same rows (any order); NULL equals NaN; values compare exactly."""
    if list(a.columns) != list(b.columns):
        return False, f"columns differ: {list(a.columns)} vs {list(b.columns)}"
    if len(a) != len(b):
        return False, f"{len(a)} vs {len(b)} rows"
    keys = list(keys)
    a = a.sort_values(keys, na_position="last", kind="mergesort").reset_index(drop=True)
    b = b.sort_values(keys, na_position="last", kind="mergesort").reset_index(drop=True)
    for col in a.columns:
        for i, (u, v) in enumerate(zip(a[col].tolist(), b[col].tolist(), strict=True)):
            u_na, v_na = bool(pd.isna(u)), bool(pd.isna(v))
            if (u_na and v_na) or (not u_na and not v_na and u == v):
                continue
            return False, f"{col} differs in row {i} (sorted by {', '.join(keys)}): {u!r} vs {v!r}"
    return True, None


def sql_checks(
    engine: Engine,
    tables: Mapping[str, pd.DataFrame],
    cfg: Mapping,
    reference_pairs: pd.DataFrame | None = None,
) -> dict[str, dict]:
    """Compare each check query with its pandas counterpart (JSON-native result).

    `reference_pairs` is the reference candidate table; without it that check is skipped.
    """
    results = {}
    with engine.connect() as conn:
        for name, (view, keys) in CHECKS.items():
            if name == "reference_candidates" and reference_pairs is None:
                continue
            query = QUERIES_DIR / f"check_{name}.sql"
            from_sql = read_query(conn, query)
            if name == "reference_candidates":
                expected = reference_pairs[list(from_sql.columns)].drop_duplicates().reset_index(drop=True)
            else:
                expected = pandas_check(name, tables, cfg)
            match, detail = frames_match(from_sql, expected, keys)
            results[name] = {
                "view": f"{SCHEMA}.{view}",
                "query": query.relative_to(ROOT).as_posix(),
                "sql_rows": len(from_sql),
                "pandas_rows": len(expected),
                "match": match,
                "detail": detail,
            }
    return results
