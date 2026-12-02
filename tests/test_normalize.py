"""Formula parsing, comp_key and the normalization rules."""

import copy
import math

import pandas as pd
import pytest

from mpeaml.config import resolve_config
from mpeaml.fetch import raw_path
from mpeaml.fileio import sha256_file, write_csv
from mpeaml.normalize import (
    FRACTION_TOL,
    TABLE_NAMES,
    TABLES,
    FormulaError,
    NormalizeError,
    make_comp_key,
    make_system_key,
    normalize_raw,
    parse_composition,
    parse_formula,
    read_raw,
    read_table_csv,
    to_fractions,
)

BASE_ROW = {
    "ref_id": "1", "formula": "Co1 Cr1 Ni1", "processing": "CAST", "test_type": "C",
    "test_temperature": "25.0", "ys": "500.0", "doi": "10.1000/a", "year": "2015", "title": "Paper A",
}


@pytest.fixture(scope="module")
def cfg():
    return resolve_config()


def raw_frame(cfg, *rows):
    """All-text raw frame with the original headers; `rows` override BASE_ROW by standard name."""
    column_map = cfg["data"]["column_map"]
    records = []
    for row in rows:
        values = {**BASE_ROW, **row}
        records.append({raw: values.get(std) for raw, std in column_map.items()})
    return pd.DataFrame(records, columns=list(column_map), dtype=object)


def normalized(cfg, *rows):
    return normalize_raw(raw_frame(cfg, *rows), cfg)


def stop_errors(cfg, frame):
    with pytest.raises(NormalizeError) as info:
        normalize_raw(frame, cfg)
    return info.value.errors


# ------------------------------------------------------------ parse_formula


def test_parse_formula_reads_pieces():
    assert parse_formula("Al0.5 Co1 Cr1") == {"Al": 0.5, "Co": 1.0, "Cr": 1.0}
    assert parse_formula("  Fe10\tNi.25   Co0.125 ") == {"Co": 0.125, "Fe": 10.0, "Ni": 0.25}


def test_parse_formula_sums_repeated_elements():
    assert parse_formula("Co1 Cr1 Co0.5") == {"Co": 1.5, "Cr": 1.0}
    assert parse_composition("Co1 Cr1 Co0.5").repeated_elements == ("Co",)
    assert parse_composition("Co1 Cr1").repeated_elements == ()


@pytest.mark.parametrize("formula", [
    "co1 Cr1",      # lower-case symbol
    "Co Cr1",       # no amount
    "Co-1 Cr1",     # sign
    "Co1. Cr1",     # trailing dot
    "Co1e2 Cr1",    # exponent
    "Co1,Cr1",      # separator other than whitespace
    "Coo1",         # three letters
    "Co0 Cr1",      # zero amount
    "Co0.0 Cr1",
    "Xx1 Cr1",      # not an element
    "",
    "   ",
    None,
    math.nan,
])
def test_parse_formula_rejects_bad_input(formula):
    with pytest.raises(FormulaError):
        parse_formula(formula)


def test_parse_formula_lists_every_bad_piece():
    with pytest.raises(FormulaError) as info:
        parse_formula("co1 Fe1 Xx2 Ni0")
    assert len(info.value.problems) == 3
    assert "'co1'" in str(info.value) and "'Xx'" in str(info.value) and "'Ni0'" in str(info.value)


# ------------------------------------------------------------ comp_key


def test_same_composition_gives_same_comp_key():
    key = make_comp_key(parse_formula("Co1 Cr1"))
    assert key == make_comp_key(parse_formula("Co20 Cr20")) == make_comp_key(parse_formula("Cr1 Co1"))
    assert key == "Co:0.5000;Cr:0.5000"


def test_comp_key_format_and_order():
    assert make_comp_key({"Co": 2, "Al": 1}) == "Al:0.3333;Co:0.6667"
    assert make_comp_key({"Co": 1, "C": 1, "Ca": 2}) == "C:0.2500;Ca:0.5000;Co:0.2500"
    assert make_comp_key(parse_formula("Al0.25 Co1 Fe1 Ni1")) == make_comp_key(parse_formula("Al1 Co4 Fe4 Ni4"))
    assert make_comp_key({"Al": 1, "Co": 2}) != make_comp_key({"Al": 1, "Co": 2.01})


def test_system_key_is_the_element_set():
    assert make_system_key(["Ni", "Al", "Co", "Al"]) == "Al-Co-Ni"
    assert parse_composition("Ni1 Al0.3 Co1").system_key == "Al-Co-Ni"


def test_fractions_sum_to_one():
    fractions = to_fractions(parse_formula("Al0.3 Co0.7 Cr0.1 Fe1.3333 Ni2.71 Ti0.05"))
    assert list(fractions) == sorted(fractions)
    assert abs(math.fsum(fractions.values()) - 1) < FRACTION_TOL
    assert all(0 < x <= 1 for x in fractions.values())


# ------------------------------------------------------------ normalize_raw


def test_exact_duplicates_are_removed_and_ids_follow_raw_rows(cfg):
    result = normalized(
        cfg,
        {"ys": "500.0"},
        {"ys": "500.0"},   # exact duplicate of row 1
        {"ys": "600.0"},
        {"ys": "500.0", "hv": "300.0"},   # differs in one column: kept
    )
    records = result.records
    assert result.report["duplicate_rows_removed"] == 1
    assert records["record_id"].tolist() == ["r00001", "r00002", "r00003"]
    assert records["raw_row"].tolist() == [1, 3, 4]
    assert records["ys"].tolist() == [500.0, 600.0, 500.0]


def test_comp_key_and_fractions_in_tables(cfg):
    result = normalized(cfg, {"formula": "Co1 Cr1"}, {"formula": "Co20 Cr20", "ys": "510.0"})
    records, elements = result.records, result.record_elements
    assert records["comp_key"].nunique() == 1
    assert records["system_key"].tolist() == ["Co-Cr", "Co-Cr"]
    sums = elements.groupby("record_id")["fraction"].sum()
    assert ((sums - 1).abs() < FRACTION_TOL).all()
    assert elements.loc[elements["record_id"] == "r00002", "amount_raw"].tolist() == [20.0, 20.0]
    assert elements[["record_id", "element"]].values.tolist() == [
        ["r00001", "Co"], ["r00001", "Cr"], ["r00002", "Co"], ["r00002", "Cr"],
    ]


def test_invalid_composition_is_flagged_not_repaired(cfg):
    result = normalized(cfg, {"formula": "Co1 Cr1"}, {"formula": "Co1 Cr", "ys": "1.0"}, {"formula": None})
    records = result.records.set_index("record_id")
    assert records["composition_valid"].tolist() == [True, False, False]
    assert records.loc["r00002", "comp_key"] is None and records.loc["r00002", "system_key"] is None
    assert "'Cr'" in records.loc["r00002", "composition_error"]
    assert set(result.record_elements["record_id"]) == {"r00001"}
    invalid = result.report["composition_invalid"]
    assert [(e["record_id"], e["raw_row"], e["formula"]) for e in invalid] == [
        ("r00002", 2, "Co1 Cr"), ("r00003", 3, None),
    ]


def test_repeated_elements_are_summed_and_reported(cfg):
    result = normalized(cfg, {"formula": "Co1 Cr1 Co1"})
    assert result.record_elements["amount_raw"].tolist() == [2.0, 1.0]
    assert result.records.loc[0, "comp_key"] == "Co:0.6667;Cr:0.3333"
    assert result.report["formulas_with_repeated_elements"][0]["elements"] == ["Co"]


def test_source_table_ignores_empty_values(cfg):
    result = normalized(
        cfg,
        {"title": None},
        {"title": "Paper A", "ys": "1.0"},
        {"doi": "10.1000/b", "ref_id": "2", "year": "2019", "title": None},
    )
    sources = result.source_references
    assert sources["doi"].tolist() == ["10.1000/a", "10.1000/b"]
    assert sources["title"].tolist() == ["Paper A", None]
    assert sources["year"].tolist() == [2015, 2019]
    assert sources["ref_id"].tolist() == ["1", "2"]
    assert "title" not in result.records.columns and "ref_id" not in result.records.columns


@pytest.mark.parametrize("field, other", [("title", "Paper B"), ("ref_id", "9"), ("year", "2016")])
def test_inconsistent_source_stops(cfg, field, other):
    errors = stop_errors(cfg, raw_frame(cfg, {}, {field: other, "ys": "1.0"}))
    assert len(errors) == 1
    assert "10.1000/a" in errors[0] and field in errors[0]


def test_missing_doi_and_bad_year_stop(cfg):
    errors = stop_errors(cfg, raw_frame(cfg, {"doi": None}, {"doi": "10.1000/c", "year": "20x5"}))
    assert any(e.startswith("doi: missing") and "r00001" in e for e in errors)
    assert any("year '20x5'" in e for e in errors)


def test_vocabulary_and_source_problems_are_listed_together(cfg):
    frame = raw_frame(
        cfg,
        {"processing": "CASTING"},
        {"processing": "CASTING", "ys": "1.0"},
        {"test_type": "X"},
        {"title": "Other title", "ys": "2.0"},
        {"processing": None, "test_type": None, "ys": "3.0"},  # empty is allowed
    )
    errors = stop_errors(cfg, frame)
    assert len(errors) == 3, errors
    assert any(e.startswith("processing: 'CASTING'") and "r00001, r00002" in e for e in errors)
    assert any(e.startswith("test_type: 'X'") for e in errors)
    assert any("title" in e for e in errors)


def test_missing_mapped_columns_are_listed(cfg):
    frame = raw_frame(cfg, {}).drop(columns=["FORMULA", "REFERENCE: doi"])
    errors = stop_errors(cfg, frame)
    assert len(errors) == 2
    assert all("data.column_map" in e for e in errors)


def test_unmapped_columns_are_reported(cfg):
    frame = raw_frame(cfg, {}).assign(**{"PROPERTY: extra": "1"})
    assert normalize_raw(frame, cfg).report["unmapped_columns"] == ["PROPERTY: extra"]


def test_non_numeric_values_are_flagged(cfg):
    result = normalized(cfg, {"ys": "abc", "hv": "inf"}, {"ys": " 1.5e2 ", "test_temperature": "-196"})
    records = result.records
    assert math.isnan(records.loc[0, "ys"]) and math.isnan(records.loc[0, "hv"])
    assert records["numeric_invalid"].tolist() == ["hv;ys", None]
    assert records.loc[1, "ys"] == 150.0 and records.loc[1, "test_temperature"] == -196.0
    problems = {(e["record_id"], e["column"], e["problem"]) for e in result.report["numeric_invalid"]}
    assert problems == {("r00001", "ys", "not a number"), ("r00001", "hv", "not finite")}


def test_raw_values_must_be_text(cfg):
    frame = raw_frame(cfg, {})
    frame["PROPERTY: YS (MPa)"] = [500.0]
    with pytest.raises(TypeError, match="read_raw"):
        normalize_raw(frame, cfg)


def test_extra_elements_enter_the_element_dict(cfg):
    edited = copy.deepcopy(cfg)
    edited["elements"]["extra"] = ["W"]
    result = normalize_raw(raw_frame(cfg, {}), resolve_config(edited))
    assert result.elements["element"].tolist() == ["Co", "Cr", "Ni", "W"]
    assert result.report["extra_elements"] == ["W"]


def test_tables_have_the_declared_columns_and_dtypes(cfg):
    tables = normalized(cfg, {}, {"formula": "bad"}).tables()
    assert tuple(tables) == TABLE_NAMES
    kinds = {"str": "object", "int": "Int64", "float": "float64", "bool": "bool"}
    for name, frame in tables.items():
        assert [c for c, _ in TABLES[name]] == list(frame.columns)
        assert [kinds[k] for _, k in TABLES[name]] == [str(t) for t in frame.dtypes], name


def test_tables_round_trip_through_csv(cfg, tmp_path):
    tables = normalized(cfg, {}, {"formula": "Al0.3 Co1 Cr1", "ys": None, "processing": None}).tables()
    for name, frame in tables.items():
        first = write_csv(frame, tmp_path / f"{name}.csv")
        back = read_table_csv(name, first)
        pd.testing.assert_frame_equal(back, frame)
        second = write_csv(back, tmp_path / f"{name}_again.csv")
        assert sha256_file(first) == sha256_file(second)


# ------------------------------------------------------------ real data


def test_real_data_invariants(cfg):
    path = raw_path(cfg)
    if not path.is_file():
        pytest.skip("raw data not fetched (python -m mpeaml.fetch)")
    result = normalize_raw(read_raw(path), cfg)
    records, elements = result.records, result.record_elements

    assert records["record_id"].tolist() == [f"r{i:05d}" for i in range(1, len(records) + 1)]
    assert records["raw_row"].is_monotonic_increasing and records["raw_row"].is_unique
    assert result.report["records"] + result.report["duplicate_rows_removed"] == result.report["raw_rows"]

    sums = elements.groupby("record_id")["fraction"].sum()
    assert ((sums - 1).abs() < FRACTION_TOL).all()
    valid = records.loc[records["composition_valid"], "record_id"]
    assert set(sums.index) == set(valid)

    sets = elements.groupby("record_id")["element"].apply(lambda s: "-".join(sorted(s)))
    by_id = records.set_index("record_id")
    assert (by_id.loc[sets.index, "system_key"] == sets).all()
    # One comp_key always means one element set.
    assert by_id.groupby("comp_key")["system_key"].nunique().max() == 1

    assert result.source_references["doi"].is_unique
    assert set(records["doi"]) <= set(result.source_references["doi"])
    assert set(elements["element"]) <= set(result.elements["element"])
