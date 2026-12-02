"""Element dictionary from pymatgen with rule-based categories and VEC.

pymatgen is imported lazily: `predict` reads the saved element_dict.csv and must not need it.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable
from importlib import metadata

import pandas as pd

# Periodic table in order of Z (index + 1); used to validate formula symbols without pymatgen.
ELEMENT_SYMBOLS = (
    "H", "He",
    "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr",
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe",
    "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn",
    "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr",
    "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)
_SYMBOL_SET = frozenset(ELEMENT_SYMBOLS)

CATEGORIES = ("tm_3d", "tm_4d5d", "sp_metal", "metalloid_nonmetal", "lanthanide")
METALLOID_NONMETAL = ("B", "C", "Si")

# Column name -> kind ("str", "int", "float"); the order is the CSV / DB column order.
ELEMENT_DICT_SCHEMA = (
    ("element", "str"),
    ("Z", "int"),
    ("group", "int"),
    ("row", "int"),
    ("category", "str"),
    ("atomic_radius", "float"),      # Å
    ("electronegativity", "float"),  # Pauling
    ("melting_point", "float"),      # K
    ("youngs_modulus", "float"),     # GPa
    ("vec", "int"),
    ("source", "str"),
)
ELEMENT_DICT_COLUMNS = tuple(name for name, _ in ELEMENT_DICT_SCHEMA)
ATTRIBUTE_COLUMNS = ("atomic_radius", "electronegativity", "melting_point", "youngs_modulus", "vec")

# pymatgen attribute and the unit it is converted to.
_QUANTITIES = {
    "atomic_radius": ("atomic_radius", "ang"),
    "melting_point": ("melting_point", "K"),
    "youngs_modulus": ("youngs_modulus", "GPa"),
}


def is_element_symbol(symbol: object) -> bool:
    return isinstance(symbol, str) and symbol in _SYMBOL_SET


def category_rule(symbol: str, group: int, row: int, lanthanoid: bool, metal: bool) -> str | None:
    """Category from the position in the periodic table; None when no rule applies."""
    if lanthanoid:
        return "lanthanide"
    if symbol in METALLOID_NONMETAL:
        return "metalloid_nonmetal"
    if 3 <= group <= 12 and row == 4:
        return "tm_3d"
    if 3 <= group <= 12 and row in (5, 6):
        return "tm_4d5d"
    if metal and (group <= 2 or 13 <= group <= 16):
        return "sp_metal"
    return None


def vec_rule(group: int, lanthanoid: bool) -> int | None:
    """Valence electron count: group (1-12), group - 10 (13-14), 3 (lanthanides), else None."""
    if lanthanoid:
        return 3
    if 1 <= group <= 12:
        return group
    if 13 <= group <= 14:
        return group - 10
    return None


def pymatgen_source() -> str:
    """Provenance string stored in the `source` column, e.g. 'pymatgen 2026.10.24'."""
    return f"pymatgen {metadata.version('pymatgen')}"


def _pmg_element(symbol: str):
    if not is_element_symbol(symbol):
        raise ValueError(f"unknown element symbol {symbol!r}")
    from pymatgen.core.periodic_table import Element

    return Element(symbol)


def element_category(symbol: str) -> str:
    """Rule-based category of one element; raises ValueError when no rule covers it."""
    el = _pmg_element(symbol)
    category = category_rule(symbol, el.group, el.row, el.is_lanthanoid, el.is_metal)
    if category is None:
        raise ValueError(f"no category rule covers element {symbol}")
    return category


def element_vec(symbol: str) -> int | None:
    """Rule-based VEC of one element; None when no rule covers its group."""
    el = _pmg_element(symbol)
    return vec_rule(el.group, el.is_lanthanoid)


def _quantity(value, unit: str) -> float:
    """pymatgen FloatWithUnit converted to `unit`; missing data stays NaN (never filled)."""
    if value is None:
        return math.nan
    if not hasattr(value, "to"):
        raise TypeError(f"expected a pymatgen quantity in {unit}, got {type(value).__name__}")
    return float(value.to(unit))


def _plain(value) -> float:
    return math.nan if value is None else float(value)


def _element_row(symbol: str, source: str) -> dict | None:
    """One element-dictionary row; None when no category rule covers the element."""
    el = _pmg_element(symbol)
    category = category_rule(symbol, el.group, el.row, el.is_lanthanoid, el.is_metal)
    if category is None:
        return None
    # pymatgen warns for every missing attribute; missing values are recorded explicitly instead.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        values = {col: _quantity(getattr(el, attr), unit) for col, (attr, unit) in _QUANTITIES.items()}
        values["electronegativity"] = _plain(el.X)
    return {
        "element": symbol,
        "Z": int(el.Z),
        "group": int(el.group),
        "row": int(el.row),
        "category": category,
        **values,
        "vec": vec_rule(el.group, el.is_lanthanoid),
        "source": source,
    }


def build_element_dict(elements: Iterable[str], extra: Iterable[str] = ()) -> pd.DataFrame:
    """Element dictionary for `elements` plus `extra`, sorted by symbol.

    Missing pymatgen attributes stay missing. Unknown symbols and elements without a
    category rule are listed together in one ValueError.
    """
    symbols = sorted(set(elements) | set(extra))
    unknown = [s for s in symbols if not is_element_symbol(s)]
    if unknown:
        raise ValueError(f"unknown element symbol(s): {', '.join(map(repr, unknown))}")
    source = pymatgen_source()
    rows, uncovered = [], []
    for symbol in symbols:
        row = _element_row(symbol, source)
        if row is None:
            uncovered.append(symbol)
        else:
            rows.append(row)
    if uncovered:
        raise ValueError(f"no category rule covers element(s): {', '.join(uncovered)}")
    frame = pd.DataFrame(rows, columns=list(ELEMENT_DICT_COLUMNS))
    for name, kind in ELEMENT_DICT_SCHEMA:
        if kind == "int":
            frame[name] = pd.array(frame[name].tolist(), dtype="Int64")
        elif kind == "float":
            frame[name] = frame[name].astype("float64")
    return frame


def missing_attributes(element_dict: pd.DataFrame) -> dict[str, list[str]]:
    """Elements with a missing value, per attribute column (empty lists included)."""
    out: dict[str, list[str]] = {}
    for col in ATTRIBUTE_COLUMNS:
        mask = element_dict[col].isna().to_numpy(dtype=bool)
        out[col] = sorted(element_dict.loc[mask, "element"].tolist())
    return out
