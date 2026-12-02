"""Element dictionary: rule-based categories and VEC, missing values kept."""

import math

import pytest

from mpeaml.elements import (
    ELEMENT_DICT_COLUMNS,
    ELEMENT_SYMBOLS,
    build_element_dict,
    category_rule,
    element_category,
    element_vec,
    is_element_symbol,
    missing_attributes,
    vec_rule,
)

# Examples from the category table.
CATEGORY_EXAMPLES = {
    "lanthanide": ["Nd", "La", "Lu"],
    "metalloid_nonmetal": ["B", "C", "Si"],
    "tm_3d": ["Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn"],
    "tm_4d5d": ["Y", "Zr", "Nb", "Mo", "Pd", "Ag", "Hf", "Ta", "W", "Re"],
    "sp_metal": ["Li", "Mg", "Ca", "Al", "Ga", "Sn"],
}
VEC_EXAMPLES = {
    "Li": 1, "Mg": 2, "Ca": 2, "Sc": 3, "Ti": 4, "V": 5, "Cr": 6, "Mo": 6, "W": 6, "Mn": 7,
    "Fe": 8, "Co": 9, "Ni": 10, "Pd": 10, "Cu": 11, "Ag": 11, "Zn": 12,
    "B": 3, "Al": 3, "Ga": 3, "C": 4, "Si": 4, "Sn": 4, "Nd": 3, "La": 3,
}


@pytest.fixture(scope="module")
def small_dict():
    return build_element_dict(["Ni", "B", "Fe", "C", "Ga", "Fe"], extra=["Nd", "W"])


@pytest.mark.parametrize("symbol, category", [(s, c) for c, symbols in CATEGORY_EXAMPLES.items() for s in symbols])
def test_known_categories(symbol, category):
    assert element_category(symbol) == category


@pytest.mark.parametrize("symbol, vec", VEC_EXAMPLES.items())
def test_known_vec(symbol, vec):
    assert element_vec(symbol) == vec


def test_rules_follow_the_periodic_table():
    # Lanthanides come first although pymatgen puts them in group 3.
    assert category_rule("La", group=3, row=6, lanthanoid=True, metal=True) == "lanthanide"
    assert category_rule("Hf", group=4, row=6, lanthanoid=False, metal=True) == "tm_4d5d"
    assert category_rule("Zn", group=12, row=4, lanthanoid=False, metal=True) == "tm_3d"
    assert category_rule("Bi", group=15, row=6, lanthanoid=False, metal=True) == "sp_metal"
    assert vec_rule(13, lanthanoid=False) == 3 and vec_rule(14, lanthanoid=False) == 4
    assert vec_rule(3, lanthanoid=True) == 3
    assert vec_rule(15, lanthanoid=False) is None  # no rule: missing, never guessed


@pytest.mark.parametrize("symbol", ["P", "Ge", "He", "H", "U"])
def test_elements_without_a_rule_are_rejected(symbol):
    with pytest.raises(ValueError, match="no category rule"):
        element_category(symbol)


def test_build_lists_every_uncovered_or_unknown_element():
    with pytest.raises(ValueError, match="no category rule.*Ge, P"):
        build_element_dict(["Fe", "P", "Ge"])
    with pytest.raises(ValueError, match="unknown element"):
        build_element_dict(["Fe", "Xx"])


def test_dictionary_layout(small_dict):
    assert tuple(small_dict.columns) == ELEMENT_DICT_COLUMNS
    assert small_dict["element"].tolist() == ["B", "C", "Fe", "Ga", "Nd", "Ni", "W"]
    assert small_dict["Z"].tolist() == [5, 6, 26, 31, 60, 28, 74]
    assert small_dict["source"].str.match(r"pymatgen \S+$").all()
    assert small_dict.set_index("element")["category"].to_dict() == {
        "B": "metalloid_nonmetal", "C": "metalloid_nonmetal", "Fe": "tm_3d", "Ga": "sp_metal",
        "Nd": "lanthanide", "Ni": "tm_3d", "W": "tm_4d5d",
    }


def test_youngs_modulus_of_b_c_ga_stays_missing(small_dict):
    by_el = small_dict.set_index("element")
    for symbol in ("B", "C", "Ga"):
        assert math.isnan(by_el.loc[symbol, "youngs_modulus"])
    for symbol in ("Fe", "Nd", "Ni", "W"):
        assert by_el.loc[symbol, "youngs_modulus"] > 0
    missing = missing_attributes(small_dict)
    assert missing["youngs_modulus"] == ["B", "C", "Ga"]
    assert missing["atomic_radius"] == missing["melting_point"] == missing["vec"] == []


def test_units(small_dict):
    by_el = small_dict.set_index("element")
    assert 0.5 < by_el.loc["Fe", "atomic_radius"] < 3.0          # angstrom, not pm
    assert 1700 < by_el.loc["Fe", "melting_point"] < 1900         # kelvin, not degC
    assert 300 < by_el.loc["W", "youngs_modulus"] < 500           # GPa, not Pa
    assert 1.0 < by_el.loc["Ni", "electronegativity"] < 2.5       # Pauling


def test_symbol_table_matches_pymatgen():
    from pymatgen.core.periodic_table import Element

    assert len(ELEMENT_SYMBOLS) == len(set(ELEMENT_SYMBOLS)) == 118
    assert all(Element(s).Z == z for z, s in enumerate(ELEMENT_SYMBOLS, start=1))
    assert is_element_symbol("Fe") and not is_element_symbol("Xx") and not is_element_symbol("fe")
