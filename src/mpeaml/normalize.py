"""Normalize the raw CSV into the four tables.

The same functions serve CSV mode and the PostgreSQL load, so both produce identical tables.
"""

from __future__ import annotations

import csv
import logging
import math
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .elements import ELEMENT_DICT_SCHEMA, build_element_dict, is_element_symbol, missing_attributes
from .fileio import CSV_ENCODING, read_csv

log = logging.getLogger(__name__)

FORMULA_PIECE = re.compile(r"([A-Z][a-z]?)([0-9]*\.?[0-9]+)")
FRACTION_TOL = 1e-9
COMP_KEY_DECIMALS = 4
_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_NON_FINITE = re.compile(r"[+-]?(?:inf|infinity|nan)", re.IGNORECASE)
_INTEGER = re.compile(r"[+-]?\d+")

# Standard columns parsed as numbers; the rest of the mapped columns stay text.
NUMERIC_COLUMNS = (
    "test_temperature", "hv", "ys", "uts", "elongation", "e_exp",
    "grain_size_um", "density_exp", "density_calc_src", "e_calc_src", "elongation_plastic",
    "o_wppm", "n_wppm", "c_wppm",
)
SOURCE_FIELDS = ("ref_id", "year", "title")

# Table -> ((column, kind), ...) with kind in {"str", "int", "float", "bool"}.
# Column order is the CSV and DB column order (db/schema.sql, db/queries/read_*.sql).
TABLES: dict[str, tuple[tuple[str, str], ...]] = {
    "source_references": (
        ("doi", "str"), ("ref_id", "str"), ("year", "int"), ("title", "str"),
    ),
    "records": (
        ("record_id", "str"), ("raw_row", "int"), ("formula", "str"),
        ("comp_key", "str"), ("system_key", "str"),
        ("composition_valid", "bool"), ("composition_error", "str"),
        ("doi", "str"), ("processing", "str"), ("test_type", "str"), ("test_temperature", "float"),
        ("hv", "float"), ("ys", "float"), ("uts", "float"), ("elongation", "float"), ("e_exp", "float"),
        ("microstructure", "str"), ("phase_class", "str"), ("grain_size_um", "float"),
        ("density_exp", "float"), ("density_calc_src", "float"), ("e_calc_src", "float"),
        ("elongation_plastic", "float"), ("o_wppm", "float"), ("n_wppm", "float"), ("c_wppm", "float"),
        ("numeric_invalid", "str"),
    ),
    "record_elements": (
        ("record_id", "str"), ("element", "str"), ("amount_raw", "float"), ("fraction", "float"),
    ),
    "elements": ELEMENT_DICT_SCHEMA,
}
TABLE_NAMES = tuple(TABLES)
TABLE_FILES = {
    "source_references": "source_references.csv",
    "records": "records.csv",
    "record_elements": "record_elements.csv",
    "elements": "element_dict.csv",
}


class FormulaError(ValueError):
    """A formula that does not follow `<Element><amount>` pieces separated by whitespace."""

    def __init__(self, formula: object, problems: Iterable[str]):
        self.formula = formula
        self.problems = list(problems)
        super().__init__(f"invalid formula {formula!r}: {'; '.join(self.problems)}")


class NormalizeError(ValueError):
    """Structural problems in the raw data; `errors` lists every problem found."""

    def __init__(self, errors: Iterable[str]):
        self.errors = list(errors)
        lines = "\n".join(f"  - {e}" for e in self.errors)
        super().__init__(f"raw data cannot be normalized ({len(self.errors)} problem(s)):\n{lines}")


@dataclass(frozen=True)
class Composition:
    amounts: dict[str, float]    # summed raw amounts, alphabetical
    fractions: dict[str, float]  # amount / total, alphabetical
    comp_key: str
    system_key: str
    repeated_elements: tuple[str, ...]


@dataclass(frozen=True)
class NormalizedTables:
    source_references: pd.DataFrame
    records: pd.DataFrame
    record_elements: pd.DataFrame
    elements: pd.DataFrame
    report: dict

    def tables(self) -> dict[str, pd.DataFrame]:
        return {name: getattr(self, name) for name in TABLE_NAMES}


# ------------------------------------------------------------ composition


def _parse(formula: object) -> tuple[dict[str, float], tuple[str, ...]]:
    if not isinstance(formula, str) or not formula.strip():
        raise FormulaError(formula, ["empty formula"])
    amounts: dict[str, float] = {}
    repeated: list[str] = []
    problems: list[str] = []
    for piece in formula.split():
        match = FORMULA_PIECE.fullmatch(piece)
        if match is None:
            problems.append(f"piece {piece!r} is not <Element><amount>")
            continue
        symbol, text = match.groups()
        if not is_element_symbol(symbol):
            problems.append(f"unknown element {symbol!r} in piece {piece!r}")
            continue
        value = float(text)
        if not (math.isfinite(value) and value > 0):
            problems.append(f"amount in piece {piece!r} must be a finite positive number")
            continue
        if symbol in amounts and symbol not in repeated:
            repeated.append(symbol)
        amounts[symbol] = amounts.get(symbol, 0.0) + value
    problems += [f"total amount of {el} is not finite" for el, v in amounts.items() if not math.isfinite(v)]
    if problems:
        raise FormulaError(formula, problems)
    return {el: amounts[el] for el in sorted(amounts)}, tuple(sorted(repeated))


def parse_formula(formula: object) -> dict[str, float]:
    """Element -> amount for a formula like 'Al0.5 Co1 Cr1'; repeated elements are summed.

    Raises FormulaError listing every bad piece; nothing is guessed or repaired.
    """
    return _parse(formula)[0]


def to_fractions(amounts: Mapping[str, float]) -> dict[str, float]:
    """Atomic fractions (alphabetical); checks that they sum to 1 within FRACTION_TOL."""
    if not amounts:
        raise ValueError("composition has no elements")
    total = math.fsum(amounts.values())
    fractions = {el: amounts[el] / total for el in sorted(amounts)}
    if abs(math.fsum(fractions.values()) - 1.0) >= FRACTION_TOL:
        raise AssertionError(f"fractions do not sum to 1: {fractions}")
    return fractions


def make_comp_key(amounts: Mapping[str, float]) -> str:
    """'Al:0.1111;Co:0.2222;...': alphabetical elements, fractions with 4 decimals."""
    return ";".join(f"{el}:{x:.{COMP_KEY_DECIMALS}f}" for el, x in to_fractions(amounts).items())


def make_system_key(elements: Iterable[str]) -> str:
    """'Al-Co-Cr-Fe-Ni': the element set, used for reporting and plot colors only."""
    return "-".join(sorted(set(elements)))


def parse_composition(formula: object) -> Composition:
    amounts, repeated = _parse(formula)
    return Composition(
        amounts=amounts,
        fractions=to_fractions(amounts),
        comp_key=make_comp_key(amounts),
        system_key=make_system_key(amounts),
        repeated_elements=repeated,
    )


# ------------------------------------------------------------ table dtypes


def _missing(value: object) -> bool:
    return value is None or value is pd.NA or (isinstance(value, (float, np.floating)) and math.isnan(value))


def _coerce(values: list, kind: str, where: str) -> pd.Series:
    if kind == "str":
        out = [None if _missing(v) else v for v in values]
        bad = [v for v in out if v is not None and not isinstance(v, str)]
        if bad:
            raise TypeError(f"{where}: expected text, got {type(bad[0]).__name__} {bad[0]!r}")
        return pd.Series(out, dtype=object)
    if kind == "int":
        out = []
        for v in values:
            if _missing(v):
                out.append(None)
            elif isinstance(v, (bool, np.bool_, str)) or float(v) != int(v):
                raise TypeError(f"{where}: expected an integer, got {v!r}")
            else:
                out.append(int(v))
        return pd.Series(pd.array(out, dtype="Int64"))
    if kind == "float":
        if any(isinstance(v, (bool, np.bool_, str)) for v in values):
            raise TypeError(f"{where}: expected numbers")
        return pd.Series([math.nan if _missing(v) else float(v) for v in values], dtype="float64")
    if kind == "bool":
        text = {"True": True, "False": False}
        out = [text.get(v, v) if isinstance(v, str) else v for v in values]
        if any(not isinstance(v, (bool, np.bool_)) for v in out):
            raise TypeError(f"{where}: expected true/false without missing values")
        return pd.Series([bool(v) for v in out], dtype=bool)
    raise ValueError(f"unknown column kind {kind!r}")


def canonical_table(name: str, frame: pd.DataFrame) -> pd.DataFrame:
    """`frame` with the columns and dtypes of TABLES[name] (str: object/None, int: Int64,
    float: float64, bool: bool), so CSV and DB copies write byte-identical CSV files."""
    schema = TABLES[name]
    expected = [col for col, _ in schema]
    missing = [c for c in expected if c not in frame.columns]
    extra = [str(c) for c in frame.columns if c not in expected]
    if missing or extra:
        raise ValueError(f"{name}: missing columns {missing}, unexpected columns {extra}")
    return pd.DataFrame(
        {col: _coerce(frame[col].tolist(), kind, f"{name}.{col}") for col, kind in schema}
    )


def read_table_csv(name: str, path: str | os.PathLike[str]) -> pd.DataFrame:
    """Read one of the four tables written with fileio.write_csv."""
    text_columns = [col for col, kind in TABLES[name] if kind == "str"]
    return canonical_table(name, read_csv(path, str_columns=text_columns))


# ------------------------------------------------------------- raw input


def read_raw(path: str | os.PathLike[str]) -> pd.DataFrame:
    """Raw CSV with every value as text; only empty fields are missing."""
    with open(path, encoding=CSV_ENCODING, newline="") as handle:
        header = next(csv.reader(handle), [])
    duplicated = sorted({h for h in header if header.count(h) > 1})
    if duplicated:
        raise NormalizeError([f"raw CSV header repeats column(s): {', '.join(map(repr, duplicated))}"])
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""], encoding=CSV_ENCODING)


def _examples(ids: Iterable[str], limit: int = 5) -> str:
    ids = list(ids)
    shown = ", ".join(ids[:limit])
    return shown + (f", ... ({len(ids)} records)" if len(ids) > limit else f" ({len(ids)} record(s))")


def _vocab_problems(frame: pd.DataFrame, column: str, vocab: list[str], setting: str) -> list[str]:
    values = frame[column]
    bad = values.notna() & ~values.isin(vocab)
    problems = []
    for value, ids in frame.loc[bad].groupby(column, sort=True)["record_id"]:
        problems.append(f"{column}: {value!r} is not in {setting} {vocab}: {_examples(ids)}")
    return problems


def _source_table(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """One row per doi; each of ref_id, year, title (ignoring empty values) must be unique."""
    problems = []
    no_doi = frame["doi"].isna()
    if no_doi.any():
        problems.append(f"doi: missing in {_examples(frame.loc[no_doi, 'record_id'])}")
    rows = []
    for doi, group in frame.loc[~no_doi].groupby("doi", sort=True):
        row = {"doi": doi}
        for field in SOURCE_FIELDS:
            values = sorted(group[field].dropna().unique())
            if len(values) > 1:
                shown = ", ".join(repr(v) for v in values[:5])
                problems.append(f"doi {doi}: {len(values)} different {field} values: {shown}")
            row[field] = values[0] if values else None
        year = row["year"]
        if year is not None:
            if _INTEGER.fullmatch(year.strip()):
                row["year"] = int(year)
            else:
                problems.append(f"doi {doi}: year {year!r} is not an integer")
        rows.append(row)
    table = pd.DataFrame(rows, columns=[c for c, _ in TABLES["source_references"]])
    return table, problems


def _to_number(text: str) -> tuple[float, str | None]:
    value = text.strip()
    if _NUMBER.fullmatch(value):
        number = float(value)
        return (number, None) if math.isfinite(number) else (math.nan, "not finite")
    if _NON_FINITE.fullmatch(value):
        return math.nan, "not finite"
    return math.nan, "not a number"


def _numeric_columns(frame: pd.DataFrame) -> tuple[dict[str, list[float]], list[str | None], list[dict]]:
    """Parsed numbers (invalid -> NaN), per-record ';'-joined invalid columns, and the list of problems."""
    values: dict[str, list[float]] = {}
    invalid_by_record: dict[str, list[str]] = {}
    invalid: list[dict] = []
    for col in NUMERIC_COLUMNS:
        parsed = []
        for record_id, text in zip(frame["record_id"], frame[col], strict=True):
            if _missing(text):
                parsed.append(math.nan)
                continue
            number, problem = _to_number(text)
            parsed.append(number)
            if problem:
                invalid_by_record.setdefault(record_id, []).append(col)
                invalid.append({"record_id": record_id, "column": col, "value": text, "problem": problem})
        values[col] = parsed
    flags = [";".join(invalid_by_record[r]) if r in invalid_by_record else None for r in frame["record_id"]]
    return values, flags, invalid


def _compositions(frame: pd.DataFrame) -> tuple[dict[str, list], pd.DataFrame, list[dict], list[dict]]:
    columns: dict[str, list] = {"comp_key": [], "system_key": [], "composition_valid": [], "composition_error": []}
    element_rows: list[tuple[str, str, float, float]] = []
    invalid: list[dict] = []
    repeated: list[dict] = []
    for record_id, raw_row, formula in zip(frame["record_id"], frame["raw_row"], frame["formula"], strict=True):
        try:
            comp = parse_composition(formula)
        except FormulaError as exc:
            reason = "; ".join(exc.problems)
            for key, value in (("comp_key", None), ("system_key", None),
                               ("composition_valid", False), ("composition_error", reason)):
                columns[key].append(value)
            invalid.append({
                "record_id": record_id, "raw_row": int(raw_row),
                "formula": None if _missing(formula) else formula, "reason": reason,
            })
            continue
        for key, value in (("comp_key", comp.comp_key), ("system_key", comp.system_key),
                           ("composition_valid", True), ("composition_error", None)):
            columns[key].append(value)
        if comp.repeated_elements:
            repeated.append({"record_id": record_id, "formula": formula, "elements": list(comp.repeated_elements)})
        element_rows += [(record_id, el, comp.amounts[el], x) for el, x in comp.fractions.items()]
    record_elements = pd.DataFrame(element_rows, columns=[c for c, _ in TABLES["record_elements"]])
    return columns, record_elements, invalid, repeated


# --------------------------------------------------------------- public


def normalize_raw(raw: pd.DataFrame, cfg: Mapping) -> NormalizedTables:
    """The four tables from the all-text raw frame of `read_raw`.

    Missing mapped columns, out-of-vocabulary categories and inconsistent sources stop with
    a NormalizeError listing every problem. Invalid compositions and non-numeric values are
    kept, flagged and reported; downstream tasks decide what they exclude.
    """
    data = cfg["data"]
    column_map: Mapping[str, str] = data["column_map"]
    raw = raw.reset_index(drop=True)

    # 1. column names
    missing = [name for name in column_map if name not in raw.columns]
    if missing:
        raise NormalizeError([f"raw CSV has no column {name!r} (data.column_map)" for name in missing])
    frame = raw[list(column_map)].rename(columns=dict(column_map))
    not_text = [c for c in frame.columns if any(not _missing(v) and not isinstance(v, str) for v in frame[c])]
    if not_text:
        raise TypeError(f"raw values must be text (use read_raw); non-text columns: {not_text}")

    # 2-3. exact duplicates, raw_row and record_id
    duplicated = frame.duplicated(keep="first")
    frame = frame.loc[~duplicated].copy()
    frame.insert(0, "raw_row", (frame.index + 1).astype("int64"))
    frame = frame.reset_index(drop=True)
    frame.insert(0, "record_id", [f"r{i:05d}" for i in range(1, len(frame) + 1)])

    # 7-8. vocabularies and sources (structural: stop with every problem)
    problems = _vocab_problems(frame, "processing", data["processing_vocab"], "data.processing_vocab")
    problems += _vocab_problems(frame, "test_type", data["test_type_vocab"], "data.test_type_vocab")
    sources, source_problems = _source_table(frame)
    problems += source_problems
    if problems:
        raise NormalizeError(problems)

    # 4-6. compositions; 9. numbers
    comp_columns, record_elements, comp_invalid, repeated = _compositions(frame)
    numbers, numeric_flags, numeric_invalid = _numeric_columns(frame)

    records = pd.DataFrame({
        "record_id": frame["record_id"], "raw_row": frame["raw_row"], "formula": frame["formula"],
        **comp_columns,
        **{col: frame[col] for col in ("doi", "processing", "test_type", "microstructure", "phase_class")},
        **numbers,
        "numeric_invalid": numeric_flags,
    })
    records = records[[c for c, _ in TABLES["records"]]]

    used = sorted(record_elements["element"].unique())
    elements = build_element_dict(used, cfg["elements"]["extra"])

    tables = {
        "source_references": sources, "records": records,
        "record_elements": record_elements, "elements": elements,
    }
    tables = {name: canonical_table(name, frame) for name, frame in tables.items()}
    report = {
        "raw_rows": int(len(raw)),
        "raw_columns": int(raw.shape[1]),
        "unmapped_columns": [str(c) for c in raw.columns if c not in column_map],
        "duplicate_rows_removed": int(duplicated.sum()),
        "records": int(len(records)),
        "sources": int(len(sources)),
        "composition_invalid": comp_invalid,
        "formulas_with_repeated_elements": repeated,
        "numeric_invalid": numeric_invalid,
        "elements": used,
        "extra_elements": sorted(set(cfg["elements"]["extra"]) - set(used)),
        "element_dict_missing": missing_attributes(tables["elements"]),
    }
    log.info(
        "normalized %d raw rows: %d duplicates removed, %d records, %d invalid compositions, "
        "%d non-numeric values, %d sources, %d elements",
        report["raw_rows"], report["duplicate_rows_removed"], report["records"],
        len(comp_invalid), len(numeric_invalid), report["sources"], len(used),
    )
    return NormalizedTables(**tables, report=report)


def normalize_file(path: str | os.PathLike[str], cfg: Mapping) -> NormalizedTables:
    """read_raw + normalize_raw."""
    return normalize_raw(read_raw(Path(path)), cfg)
