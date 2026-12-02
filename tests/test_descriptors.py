"""Physical descriptors against hand calculations; missing attributes give missing values."""

import math

import numpy as np
import pandas as pd
import pytest

from mpeaml.descriptors import compute_descriptors, e_rom_check, homologous_temperature
from mpeaml.elements import build_element_dict
from mpeaml.normalize import parse_composition

# Hand-made attributes so every descriptor can be computed by hand.
TOY_DICT = pd.DataFrame({
    "element": ["B", "Co", "Ni", "W"],
    "atomic_radius": [1.0, 1.0, 2.0, np.nan],
    "electronegativity": [2.0, 1.0, 2.0, 2.0],
    "melting_point": [2000.0, 1000.0, 2000.0, 3000.0],
    "youngs_modulus": [np.nan, 100.0, 200.0, 400.0],
    "vec": pd.array([3, 9, 10, 6], dtype="Int64"),
})


def record_elements(compositions):
    """record_elements rows (record_id, element, fraction) from {record_id: formula}."""
    rows = []
    for record_id, formula in compositions.items():
        rows += [(record_id, el, x) for el, x in parse_composition(formula).fractions.items()]
    return pd.DataFrame(rows, columns=["record_id", "element", "fraction"])


@pytest.fixture(scope="module")
def toy():
    rows = record_elements({
        "r00001": "Co1 Ni1",
        "r00002": "Co1 Ni3",
        "r00003": "Co1 B1",     # B has no Young's modulus
        "r00004": "Ni1",        # single element
        "r00005": "Co1 W1",     # W has no radius
    })
    return compute_descriptors(rows, TOY_DICT).set_index("record_id")


def test_equimolar_binary_by_hand(toy):
    r = toy.loc["r00001"]
    assert r["d_smix"] == pytest.approx(math.log(2), rel=1e-12)
    # r_bar = 1.5; sum x (1 - r / r_bar)^2 = 1/9
    assert r["d_delta"] == pytest.approx(100 / 3, rel=1e-12)
    assert r["d_vec"] == pytest.approx(9.5)
    # chi_bar = 1.5; sum x (chi - chi_bar)^2 = 0.25
    assert r["d_dchi"] == pytest.approx(0.5, rel=1e-12)
    assert r["d_tm"] == pytest.approx(1500.0)
    assert r["d_e_rom"] == pytest.approx(150.0)


def test_unequal_binary_by_hand(toy):
    r = toy.loc["r00002"]
    assert r["d_smix"] == pytest.approx(-(0.25 * math.log(0.25) + 0.75 * math.log(0.75)), rel=1e-12)
    r_bar = 0.25 * 1 + 0.75 * 2
    delta = 100 * math.sqrt(0.25 * (1 - 1 / r_bar) ** 2 + 0.75 * (1 - 2 / r_bar) ** 2)
    assert r["d_delta"] == pytest.approx(delta, rel=1e-12)
    assert r["d_vec"] == pytest.approx(9.75)
    assert r["d_dchi"] == pytest.approx(math.sqrt(0.25 * 0.75 ** 2 + 0.75 * 0.25 ** 2), rel=1e-12)
    assert r["d_tm"] == pytest.approx(1750.0)
    assert r["d_e_rom"] == pytest.approx(175.0)


def test_missing_attribute_gives_missing_descriptor_not_zero(toy):
    boron = toy.loc["r00003"]
    assert math.isnan(boron["d_e_rom"])
    assert boron[["d_smix", "d_delta", "d_vec", "d_dchi", "d_tm"]].notna().all()
    tungsten = toy.loc["r00005"]
    assert math.isnan(tungsten["d_delta"])
    assert tungsten[["d_smix", "d_vec", "d_dchi", "d_tm", "d_e_rom"]].notna().all()
    # Other records are unaffected.
    assert toy.drop(index=["r00003", "r00005"]).notna().all().all()


def test_single_element(toy):
    r = toy.loc["r00004"]
    assert r["d_smix"] == 0 and r["d_delta"] == 0 and r["d_dchi"] == 0
    assert r["d_vec"] == 10 and r["d_tm"] == 2000 and r["d_e_rom"] == 200


def test_equimolar_cocrfeni_with_pymatgen():
    rows = record_elements({"r00001": "Co1 Cr1 Fe1 Ni1", "r00002": "Co25 Cr25 Fe25 Ni25"})
    out = compute_descriptors(rows, build_element_dict(["Co", "Cr", "Fe", "Ni"])).set_index("record_id")
    assert out.loc["r00001", "d_smix"] == pytest.approx(math.log(4), rel=1e-12)
    assert out.loc["r00001", "d_vec"] == pytest.approx((9 + 6 + 8 + 10) / 4)
    assert out.notna().all().all()
    # Different notations of the same composition give the same descriptors.
    assert out.loc["r00001"].tolist() == pytest.approx(out.loc["r00002"].tolist(), rel=1e-12)


def test_selected_names_and_errors():
    rows = record_elements({"r00001": "Co1 Ni1"})
    out = compute_descriptors(rows, TOY_DICT, names=["d_tm", "d_smix"])
    assert list(out.columns) == ["record_id", "d_tm", "d_smix"]
    with pytest.raises(ValueError, match="unknown descriptor"):
        compute_descriptors(rows, TOY_DICT, names=["d_hmix"])
    with pytest.raises(ValueError, match="missing from the element dictionary: Fe"):
        compute_descriptors(record_elements({"r00001": "Fe1 Ni1"}), TOY_DICT)


def test_descriptors_do_not_depend_on_row_order():
    rows = record_elements({"r00001": "Co1 Ni3", "r00002": "Co1 B1", "r00003": "Ni1 W2"})
    shuffled = rows.sample(frac=1, random_state=0).reset_index(drop=True)
    a, b = compute_descriptors(rows, TOY_DICT), compute_descriptors(shuffled, TOY_DICT)
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-12)


def test_homologous_temperature():
    out = homologous_temperature([25.0, np.nan, 726.85], [1000.0, 1000.0, np.nan])
    assert out[0] == pytest.approx(298.15 / 1000)
    assert out[1:].isna().all()
    with pytest.raises(ValueError):
        homologous_temperature([1.0, 2.0], [1.0])


def test_e_rom_check():
    check = e_rom_check([100.0, 200.0, 300.0, np.nan, 150.0], [110.0, 190.0, 330.0, 50.0, np.nan])
    assert check["n_pairs"] == 3
    assert check["median_abs_diff_gpa"] == pytest.approx(10.0)
    assert check["pearson_r"] == pytest.approx(np.corrcoef([100, 200, 300], [110, 190, 330])[0, 1])
    assert e_rom_check([1.0], [2.0]) == {"n_pairs": 1, "pearson_r": None, "median_abs_diff_gpa": 1.0}
    assert e_rom_check([np.nan], [2.0])["median_abs_diff_gpa"] is None
