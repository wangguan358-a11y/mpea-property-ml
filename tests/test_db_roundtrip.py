"""CSV mode and PostgreSQL mode give identical tables; SQL files and views.

Tests marked `db` need DATABASE_URL and are skipped without it (tests/conftest.py). They use the
disposable development database and recreate schema mpea, exactly as `python -m mpeaml.load_db`.
`prepare` is run with both sources and its tables and task data must have the same sha256.
"""

import logging
import re
import shutil

import pandas as pd
import pytest

sa = pytest.importorskip("sqlalchemy", reason="PostgreSQL mode needs the optional db extra (pip install -e \".[db]\")")
from sqlalchemy.exc import IntegrityError  # noqa: E402

from mpeaml import db, load_db, paths, prepare  # noqa: E402
from mpeaml.config import resolve_config  # noqa: E402
from mpeaml.fetch import raw_path, verify_raw  # noqa: E402
from mpeaml.fileio import read_json, sha256_file, write_csv  # noqa: E402
from mpeaml.normalize import TABLE_FILES, TABLE_NAMES, TABLES, normalize_raw, read_raw  # noqa: E402
from mpeaml.tasks import reference_candidates  # noqa: E402

URL_TEXT = "postgresql+psycopg://mpea:s3cretPW@localhost:5432/mpea"


@pytest.fixture(scope="module")
def cfg():
    return resolve_config()


def select_list(path):
    """Column names of the SELECT list of a single-statement query file."""
    (statement,) = db.split_sql(path.read_text(encoding="utf-8"))
    body = re.search(r"SELECT\s+(.*?)\s+FROM\s", statement, re.S | re.I).group(1)
    return [item.strip().strip('"') for item in body.split(",")]


# ------------------------------------------------------- SQL files (no DB)


def test_split_sql_handles_comments_and_quotes():
    script = """
    -- leading comment; with a semicolon
    CREATE TABLE t (a text CHECK (a <> ';'));  /* block; comment */
    INSERT INTO t VALUES ('it''s; fine'), ("x;y");
    CREATE FUNCTION f() RETURNS int AS $body$ SELECT 1; $body$ LANGUAGE sql;
    SELECT 1  -- no trailing semicolon
    """
    statements = db.split_sql(script)
    assert len(statements) == 4
    assert statements[0] == "CREATE TABLE t (a text CHECK (a <> ';'))"
    assert "'it''s; fine'" in statements[1] and '"x;y"' in statements[1]
    assert "$body$ SELECT 1; $body$" in statements[2]
    assert statements[3] == "SELECT 1"
    with pytest.raises(ValueError):
        db.split_sql("SELECT 'open")


def test_render_sql_requires_every_placeholder():
    assert db.render_sql("a IN ({{ vocab }}) AND {{x}}", {"vocab": "'A'", "x": "TRUE"}) == "a IN ('A') AND TRUE"
    with pytest.raises(ValueError, match="no value for placeholder"):
        db.render_sql("{{missing}}", {})


def test_sql_params_come_from_the_config(cfg):
    params = db.sql_params(cfg)
    assert params["processing_vocab"] == "'CAST', 'ANNEAL', 'WROUGHT', 'POWDER', 'OTHER'"
    assert params["test_type_vocab"] == "'C', 'T'"
    assert params["rt_min"] == "CAST(15.0 AS double precision)"
    assert params["rt_max"] == "CAST(30.0 AS double precision)"
    assert params["ys_positive"] == "TRUE"
    assert params["reference_match"] == (
        "t.doi = c.doi AND t.comp_key = c.comp_key AND t.processing = c.processing AND t.test_type = c.test_type"
    )


def test_sql_files_render_with_the_config(cfg):
    params = db.sql_params(cfg)
    for path in (db.SCHEMA_SQL, db.VIEWS_SQL, *sorted(db.QUERIES_DIR.glob("*.sql"))):
        for statement in db.split_sql(path.read_text(encoding="utf-8")):
            rendered = db.render_sql(statement, params, path.name)
            assert "{{" not in rendered and "%" not in rendered, path.name


def test_read_queries_select_the_table_columns_in_order():
    for name in TABLE_NAMES:
        assert select_list(db.QUERIES_DIR / f"read_{name}.sql") == [c for c, _ in TABLES[name]], name


def test_schema_declares_the_table_columns_in_order():
    text = db.SCHEMA_SQL.read_text(encoding="utf-8")
    for name in TABLE_NAMES:
        body = re.search(rf"CREATE TABLE {db.SCHEMA}\.{name} \((.*?)\n\);", text, re.S).group(1)
        declared = [m.group(1) for m in re.finditer(r'^\s+"?([A-Za-z_]+)"?\s+(?:text|integer|boolean|double)', body, re.M)]
        assert declared == [c for c, _ in TABLES[name]], name


def test_check_queries_match_the_pandas_columns(cfg):
    tables = normalize_raw(_tiny_raw(cfg), cfg).tables()
    for name in ("element_usage", "property_coverage", "duplicate_input_keys"):
        expected = list(db.pandas_check(name, tables, cfg).columns)
        assert select_list(db.QUERIES_DIR / f"check_{name}.sql") == expected, name
    assert set(db.CHECKS) == {p.stem.removeprefix("check_") for p in db.QUERIES_DIR.glob("check_*.sql")}


def _tiny_raw(cfg):
    column_map = cfg["data"]["column_map"]
    row = {"formula": "Co1 Ni1", "doi": "10.1000/a", "ys": "300.0", "test_temperature": "25.0"}
    return pd.DataFrame([{raw: row.get(std) for raw, std in column_map.items()}], dtype=object)


# ---------------------------------------------- connection settings (no DB)


def test_database_url_comes_only_from_the_environment():
    with pytest.raises(db.DatabaseConfigError, match="DATABASE_URL is not set"):
        db.database_url({})
    url = db.database_url({"DATABASE_URL": URL_TEXT.replace("+psycopg", "")})
    assert url.drivername == "postgresql+psycopg"
    for bad in ("mysql://u:s3cretPW@h/db", "not a url"):
        with pytest.raises(db.DatabaseConfigError) as info:
            db.database_url({"DATABASE_URL": bad})
        assert "s3cretPW" not in str(info.value)


def test_passwords_are_redacted(caplog):
    url = db.database_url({"DATABASE_URL": "postgresql+psycopg://mpea:p%40ss%2Fword@localhost/mpea"})
    assert "p@ss/word" not in db.redact_url(url) and "***" in db.redact_url(url)
    text = 'failed for "p@ss/word" and p%40ss%2Fword'
    assert db.redact(text, url) == 'failed for "***" and ***'
    pytest.importorskip("psycopg", reason="creating an engine loads the psycopg driver (db extra)")
    with caplog.at_level(logging.INFO, logger="mpeaml"):
        db.get_engine(url).dispose()
    assert "p@ss" not in caplog.text and "p%40ss" not in caplog.text and "***" in caplog.text


# ----------------------------------------------------------- database


@pytest.fixture(scope="module")
def csv_tables(cfg):
    verify_raw(cfg)
    return normalize_raw(read_raw(raw_path(cfg)), cfg).tables()


@pytest.fixture(scope="module")
def engine():
    engine = db.get_engine()
    yield engine
    engine.dispose()


@pytest.fixture(scope="module")
def db_tables(engine, csv_tables, cfg):
    db.load_tables(engine, csv_tables, cfg)
    return db.read_tables(engine)


@pytest.mark.db
def test_four_tables_are_identical(csv_tables, db_tables, tmp_path):
    for name in TABLE_NAMES:
        pd.testing.assert_frame_equal(db_tables[name], csv_tables[name], check_exact=True)
        from_csv = write_csv(csv_tables[name], tmp_path / "csv" / TABLE_FILES[name])
        from_db = write_csv(db_tables[name], tmp_path / "postgres" / TABLE_FILES[name])
        assert sha256_file(from_csv) == sha256_file(from_db), name


@pytest.mark.db
def test_row_counts(engine, csv_tables, db_tables):
    with engine.connect() as conn:
        assert db.table_counts(conn) == {name: len(frame) for name, frame in csv_tables.items()}


@pytest.mark.db
def test_quality_views_match_pandas(engine, db_tables, cfg):
    results = db.sql_checks(engine, db_tables, cfg)
    assert set(results) == {"element_usage", "property_coverage", "duplicate_input_keys"}
    for name, result in results.items():
        assert result["match"], (name, result["detail"])
        assert result["sql_rows"] == result["pandas_rows"]


def _expected_candidates(records, cfg):
    """Independent pandas reading (1)-(3) for the view."""
    low, high = cfg["data"]["rt_range"]
    keys = cfg["reference"]["keys"]
    valid = records["composition_valid"] & (records["ys"] > 0)
    temp = records["test_temperature"]
    room = temp.between(low, high)
    targets = records[valid & temp.notna() & ~room].dropna(subset=keys)
    references = records[valid & room].dropna(subset=keys)
    pairs = targets.merge(references, on=keys, suffixes=("_t", "_c"))
    pairs = pairs[pairs["record_id_t"] != pairs["record_id_c"]]
    return pd.DataFrame({
        "target_record_id": pairs["record_id_t"],
        "reference_record_id": pairs["record_id_c"],
        "doi": pairs["doi"], "comp_key": pairs["comp_key"],
        "processing": pairs["processing"], "test_type": pairs["test_type"],
        "target_temperature": pairs["test_temperature_t"],
        "reference_temperature": pairs["test_temperature_c"],
        "target_y": pairs["ys_t"], "reference_y": pairs["ys_c"],
    })


@pytest.mark.db
def test_reference_candidates_view(engine, db_tables, cfg):
    with engine.connect() as conn:
        view = db.read_query(conn, db.QUERIES_DIR / "check_reference_candidates.sql")
    expected = _expected_candidates(db_tables["records"], cfg)
    assert len(view) > 0
    match, detail = db.frames_match(view, expected, db.CHECKS["reference_candidates"][1])
    assert match, detail
    # The reference candidate table of mpeaml.tasks gives the same rows.
    match, detail = db.frames_match(view, reference_candidates(db_tables["records"], cfg),
                                    db.CHECKS["reference_candidates"][1])
    assert match, detail
    # Through sql_checks, with the same table standing in for the reference candidate table.
    results = db.sql_checks(engine, db_tables, cfg, reference_pairs=expected.assign(task_id="ys_ht"))
    assert results["reference_candidates"]["match"]


@pytest.mark.db
def test_prepare_gives_identical_files_for_both_sources(db_tables, cfg, tmp_path, monkeypatch):
    raw = raw_path(cfg)
    roots = {}
    for source in prepare.SOURCES:
        root = roots[source] = tmp_path / source
        (root / cfg["data"]["raw_file"]).parent.mkdir(parents=True)
        shutil.copyfile(raw, root / cfg["data"]["raw_file"])
        monkeypatch.setattr(paths, "ROOT", root)
        prepare.run(cfg, source)
    monkeypatch.undo()

    csv_root, pg_root = roots["csv"], roots["postgres"]
    compared = sorted(
        p.relative_to(csv_root).as_posix() for p in csv_root.rglob("*")
        if p.suffix == ".csv" or p.name == "quality_report.json"
    )
    assert "data/processed/records.csv" in compared and "runs/ys_ht/dataset.csv" in compared
    assert "data/processed/groups.csv" in compared and "runs/ys_ht/folds.csv" in compared
    assert "data/processed/holdout.csv" in compared          # the shared test list (protocol 2.3)
    for name in compared:
        assert sha256_file(csv_root / name) == sha256_file(pg_root / name), name
    # rows, columns, values and grouping: the task fingerprints (dataset + folds + feature groups +
    # split) and the recorded split / groups of every task are the same in both modes
    for task_id in cfg["tasks"]:
        a, b = (read_json(r / "runs" / task_id / "task.json") for r in (csv_root, pg_root))
        assert a["source"] == "csv" and b["source"] == "postgres"
        for key in ("task_fingerprint", "split", "groups", "feature_groups", "eligibility_summary"):
            assert a[key] == b[key], (task_id, key)
    checks = read_json(pg_root / "data/processed/sql_checks.json")
    assert set(checks) == set(db.CHECKS)
    assert all(check["match"] for check in checks.values()), checks
    assert "sql_checks.json" in read_json(pg_root / "data/processed/data_manifest.json")["files"]
    assert not (csv_root / "data/processed/sql_checks.json").exists()


@pytest.mark.db
@pytest.mark.parametrize("statement", [
    "UPDATE mpea.records SET processing = 'XYZ' WHERE record_id = 'r00001'",
    "UPDATE mpea.records SET test_type = 'X' WHERE record_id = 'r00001'",
    "UPDATE mpea.records SET record_id = 'x1' WHERE record_id = 'r00001'",
    "UPDATE mpea.records SET comp_key = NULL WHERE composition_valid",
    "UPDATE mpea.record_elements SET fraction = 1.5",
    "UPDATE mpea.record_elements SET fraction = 0",
    "UPDATE mpea.record_elements SET amount_raw = 0",
    "UPDATE mpea.record_elements SET amount_raw = 'NaN'",
    "UPDATE mpea.elements SET category = 'noble'",
    "INSERT INTO mpea.record_elements VALUES ('r99999', 'Fe', 1, 1)",
    "INSERT INTO mpea.records (record_id, raw_row, composition_valid, composition_error, doi) "
    "VALUES ('r99999', 99999, false, 'x', 'no/such/doi')",
])
def test_constraints_reject_bad_rows(engine, db_tables, statement):
    with engine.connect() as conn:
        with pytest.raises(IntegrityError):
            conn.execute(sa.text(statement))
        conn.rollback()


@pytest.mark.db
def test_indexes(engine, db_tables):
    with engine.connect() as conn:
        rows = conn.execute(sa.text(
            "SELECT indexdef FROM pg_indexes WHERE schemaname = 'mpea' AND tablename = 'records'"
        )).scalars().all()
    assert any(d.endswith("(comp_key)") for d in rows)
    assert any(d.endswith("(doi)") for d in rows)


@pytest.mark.db
def test_load_db_cli_hides_the_password(monkeypatch, tmp_path, capsys, caplog, db_tables):
    monkeypatch.setattr("mpeaml.cli.log_dir", lambda: tmp_path)
    password = db.database_url().password
    with caplog.at_level(logging.INFO, logger="mpeaml"):
        assert load_db.main([]) == 0
    (log_file,) = tmp_path.glob("load_db_*.log")
    logged = log_file.read_text(encoding="utf-8") + capsys.readouterr().err + caplog.text
    assert "row counts match" in logged
    if password:
        assert password not in logged
