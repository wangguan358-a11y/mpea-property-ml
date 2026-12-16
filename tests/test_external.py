"""External validation EV1 (mpeaml.external, mpeaml.reporting.external) on synthetic data only.

Nothing here downloads, opens or reads the external file of the protocol: every "external" file is
written by the test, and the locked model is a small synthetic bundle made with the pipeline's own
functions (the element dictionary and features of prepare, the checks and predictions of predict).
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mpeaml import SPEC_VERSION, paths, report, run_all
from mpeaml import external as ex
from mpeaml.config import resolve_config
from mpeaml.fileio import (
    CODE_COMMIT_ENV, read_csv, read_json, sha256_file, software_versions, to_native, write_csv, write_joblib, write_json,
)
from mpeaml.normalize import parse_composition

GIT = shutil.which("git")
RUN_ID = "20260101T000000Z"
FINGERPRINT = "f" * 64
MODEL_ELEMENTS = ("Al", "Co", "Cr", "Fe", "Hf", "Mo", "Nb", "Ni", "Re", "Ta", "Ti", "W", "Zr")   # no Ru
REFRACTORY = ("Hf", "Mo", "Nb", "Ta", "Ti", "W", "Zr")
FAMILY = ("Hf", "Mo", "Nb", "Re", "Ru", "Ta", "Ti", "W", "Zr")
HARDNESS = "Hardness (GPa)"
HEADER = [*FAMILY, "Solidus (C)", HARDNESS, "Ductility"]
README = """# T

<!-- bo_finding:start -->
- **Finding 3:** old
<!-- bo_finding:end -->
<!-- external_finding:start -->
<!-- external_finding:end -->

## Limitations

- hand-written limitation
<!-- limitations:start -->
- generated limitation
<!-- limitations:end -->
<!-- external_limitation:start -->
<!-- external_limitation:end -->

end
"""
SUMMARY = "# Summary\n\n## Candidate-selection simulation (retrospective)\n\n- x\n\n## Next steps\n\n- y\n"


# ------------------------------------------------------------ synthetic data


def _hv(fractions) -> float:
    """The synthetic 'true' hardness of a composition (HV)."""
    f = fractions
    return (250 + 700 * f.get("Mo", 0) + 600 * f.get("W", 0) + 300 * f.get("Ta", 0) - 200 * f.get("Ti", 0)
            + 150 * f.get("Cr", 0) + 400 * f.get("Ru", 0) + 300 * f.get("Re", 0))


def _dev_records() -> pd.DataFrame:
    """Synthetic records of the locked task: refractory and 3d alloys, CAST or WROUGHT, dev and test."""
    rng = np.random.default_rng(7)
    rows = []
    for family, n in ((REFRACTORY, 60), (("Al", "Co", "Cr", "Fe", "Ni"), 30)):
        for _ in range(n):
            i = len(rows)
            k = int(rng.integers(3, 6))
            elements = sorted(rng.choice(family, size=k, replace=False).tolist())
            formula = " ".join(f"{e}{int(a)}" for e, a in zip(elements, rng.integers(1, 5, size=k), strict=True))
            comp = parse_composition(formula)
            rows.append({"record_id": f"r{i:05d}", "formula": formula, "comp_key": comp.comp_key,
                         "processing": "WROUGHT" if i % 4 == 0 else "CAST", "role": "test" if i % 6 == 0 else "dev",
                         "y": float(_hv(comp.fractions) + rng.normal(0, 25))})
    return pd.DataFrame(rows)


def _record_elements(frame: pd.DataFrame) -> pd.DataFrame:
    rows = [{"record_id": rid, "element": el, "amount_raw": amount, "fraction": comp.fractions[el]}
            for rid, formula in zip(frame["record_id"], frame["formula"], strict=True)
            for comp in [parse_composition(formula)] for el, amount in comp.amounts.items()]
    return pd.DataFrame(rows, columns=["record_id", "element", "amount_raw", "fraction"])


def _bundle(cfg, dataset: pd.DataFrame) -> dict:
    """A locked hv bundle with the keys predict reads: a ridge pipeline on the element, category and
    descriptor columns of the pipeline's own build_features."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline

    from mpeaml.elements import build_element_dict
    from mpeaml.features import build_features, feature_inputs, make_coverage_reference
    from mpeaml.normalize import canonical_table

    element_dict = canonical_table("elements", build_element_dict(MODEL_ELEMENTS))
    spec = feature_inputs(cfg["tasks"]["hv"], cfg, element_dict)
    dev = dataset.loc[dataset["role"].eq("dev")].reset_index(drop=True)
    elements = _record_elements(dev)
    rows = dev[["record_id", "processing"]].assign(test_type=None, test_temperature=25.0)
    features = build_features(rows, elements, element_dict, spec)
    columns = [c for c in features.columns if c.startswith(("x_", "xcat_", "d_"))]
    pipeline = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                         ("model", Ridge(alpha=1e-3))]).fit(features[columns], dev["y"].to_numpy(dtype=float))
    reference = make_coverage_reference(rows, elements, {"untestable": [], "unlearned": []}, spec["condition_inputs"])
    software = software_versions()
    return {
        "pipeline": pipeline,
        "scheme": {"model": "Ridge", "mode": "direct", "feature_version": "engineered", "columns": columns},
        "scheme_id": "Ridge|direct|engineered", "kept_columns": columns, "task_id": "hv", "target": "hv", "unit": "HV",
        "feature_spec": spec, "element_dict": to_native(element_dict.to_dict("records")), "base_rule": None,
        "coverage_reference": reference, "strong_min_flags": int(cfg["evaluation"]["strong_min_flags"]),
        "software": {"train": software, "evaluate": software}, "run_id": RUN_ID, "spec_version": SPEC_VERSION,
        "data_commit": cfg["data"]["commit"], "code_commit": None, "task_fingerprint": FINGERPRINT,
    }


@pytest.fixture(scope="module")
def synthetic():
    """The development records and the locked bundle (built once: pymatgen is slow to import)."""
    cfg = resolve_config()
    dataset = _dev_records()
    return {"dataset": dataset, "bundle": _bundle(cfg, dataset)}


def _predict(cfg, bundle, formulas) -> np.ndarray:
    alloys = pd.DataFrame({"alloy_ids": [f"a{i}" for i in range(len(formulas))], "formula": list(formulas)})
    return ex.predict_compositions(cfg, bundle, alloys)["predicted"].to_numpy(dtype=float)


def _write_locked(root, cfg, synthetic, bundle=None, run_id=RUN_ID, test_mae=69.1) -> None:
    """runs/ and models/ of a locked hv model, as evaluate leaves them."""
    dataset, bundle = synthetic["dataset"], bundle or synthetic["bundle"]
    run = root / "runs" / "hv"
    write_csv(dataset, run / "dataset.csv")
    write_json({"task_id": "hv", "task_fingerprint": FINGERPRINT, "dataset_file": "runs/hv/dataset.csv"},
               run / "task.json")
    write_json({"task_fingerprint": FINGERPRINT, "scheme_id": bundle["scheme_id"],
                "cv_metrics": {"mae_mean": 72.04, "mae_std": 14.0}}, run / "selection.json")
    write_csv(pd.DataFrame({"method": ["comp_key", "doi", "comp_key+doi"], "status": ["done"] * 3,
                            "mae": [70.2, 105.4, 106.7]}), run / "tables" / "split_sensitivity.csv")
    for role, name in (("test", "test_predictions"), ("dev", "final_oof")):
        part = dataset.loc[dataset["role"].eq(role)]
        predicted = _predict(cfg, bundle, part["formula"])
        write_csv(pd.DataFrame({"record_id": part["record_id"].to_numpy(), "actual": part["y"].to_numpy(),
                                "predicted": predicted, "abs_error": np.abs(part["y"].to_numpy() - predicted)}),
                  run / "tables" / f"{name}.csv")
    path = write_joblib(bundle, root / "models" / "hv" / "model_bundle.joblib")
    write_json({"run_id": run_id, "tasks": {"hv": {"usable": True, "status": "evaluated", "not_usable_reasons": [],
                                                   "test_mae": test_mae,
                                                   "files": {"bundle": {"sha256": sha256_file(path)}}}}},
               root / "runs" / "deliverables.json")


def _external_frame(dataset: pd.DataFrame) -> pd.DataFrame:
    """Synthetic 'external' rows: new refractory compositions (P), compositions with Ru (S), compositions
    of cast development records (K), two repeated compositions and three invalid rows."""
    rng = np.random.default_rng(11)
    rows = []

    def add(percent: dict, hardness):
        rows.append({**{el: 0.0 for el in FAMILY}, **percent, "Solidus (C)": 2500.0, HARDNESS: hardness,
                     "Ductility": 3})

    def gpa(percent: dict, offset: float = 40.0) -> float:
        total = sum(percent.values())
        hv = _hv({el: v / total for el, v in percent.items()}) + offset + rng.normal(0, 30)
        return round(hv * 9.80665 / 1000, 3)

    for _ in range(26):                                                       # P
        k = int(rng.integers(3, 6))
        elements = rng.choice(REFRACTORY, size=k, replace=False).tolist()
        weights = rng.uniform(0.5, 1.5, size=k)
        percent = dict(zip(elements, np.round(100 * weights / weights.sum(), 2).tolist(), strict=True))
        add(percent, gpa(percent))
    for ru in (5.0, 8.0, 10.0, 12.0, 15.0, 20.0):                            # S
        others = rng.choice(("Mo", "Nb", "Ta", "W"), size=3, replace=False).tolist()
        rest = round((100 - ru) / 3, 3)
        percent = {"Ru": ru, **{el: rest for el in others}}
        add(percent, gpa(percent))
    dev = dataset.loc[dataset["role"].eq("dev") & dataset["processing"].eq("CAST")
                      & dataset["formula"].str.contains("Hf|Nb|Ta")].drop_duplicates("comp_key")
    for formula in dev["formula"].head(4):                                    # K
        comp = parse_composition(formula)
        percent = {el: round(100 * x, 3) for el, x in comp.fractions.items()}
        add(percent, gpa(percent))
    for i in (0, 1):                                                          # repeats of P compositions
        add({el: rows[i][el] for el in FAMILY if rows[i][el] > 0}, round(rows[i][HARDNESS] * 1.05, 3))
    add({"Mo": 50.0, "Nb": 50.0}, None)                                       # target_invalid
    add({"Mo": 60.0, "Nb": -10.0, "Ta": 50.0}, 5.0)                           # composition_invalid (negative)
    add({}, 5.0)                                                              # composition_invalid (all zero)
    return pd.DataFrame(rows, columns=HEADER)


def _write_external(root, frame: pd.DataFrame, name: str = "synthetic.csv") -> tuple[str, str, str]:
    rel = f"data/external/{name}"
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n")
    return rel, ex.md5_file(path), sha256_file(path)


def _current(cfg: dict | None = None) -> dict:
    """The config with EV1 current (report.external_spec = SPEC_VERSION): these tests check the rules of the
    validation itself; the shipped config archives it (protocol 2.3, test_archived_* below)."""
    cfg = copy.deepcopy(cfg or resolve_config())
    cfg["report"]["external_spec"] = SPEC_VERSION
    return resolve_config(cfg)


def _config(rel: str, md5: str, sha256: str | None, **changes) -> dict:
    cfg = copy.deepcopy(_current())
    ext = cfg["external"]
    ext["source"].update(raw_file=rel, md5=md5, sha256=sha256)
    ext["columns"] = {"elements": {el: el for el in FAMILY}, "hardness": HARDNESS}
    ext["bootstrap"] = {"n": 200, "seed": 42, "level": 0.95}
    for key, value in changes.items():
        ext[key] = value
    return resolve_config(cfg)


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    monkeypatch.delenv(CODE_COMMIT_ENV, raising=False)
    monkeypatch.setattr(ex, "figshare_license", lambda doi: "empty (not stated) null")    # no network in tests
    return tmp_path


@pytest.fixture
def locked(root, synthetic):
    """A temporary ROOT with the locked model and a synthetic external file; returns the config with
    the file's hashes pinned."""
    frame = _external_frame(synthetic["dataset"])
    rel, md5, sha = _write_external(root, frame)
    cfg = _config(rel, md5, sha)
    _write_locked(root, cfg, synthetic)
    return SimpleNamespace(root=root, cfg=cfg, frame=frame, rel=rel, md5=md5, sha256=sha)


# ----------------------------------------------------------------- parsing


def _parse(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame([{**{el: "0" for el in FAMILY}, HARDNESS: "5", **row} for row in rows]).astype(object)
    ext = {"columns": {"elements": {el: el for el in FAMILY}, "hardness": HARDNESS}, "hardness_unit": "GPa"}
    return ex.parse_rows(frame.where(frame.notna(), None), ext)


def test_formula_never_uses_scientific_notation_and_drops_zero_elements():
    parsed = _parse([{"Hf": "25", "Nb": "25", "Ta": "25", "Ti": "24.99999", "Zr": "0.00001", "Mo": "0"}])
    row = parsed.iloc[0]
    assert row["formula"] == "Hf25 Nb25 Ta25 Ti24.99999 Zr0.00001"
    assert not re.search(r"\d[eE][+-]?\d", row["formula"]) and "Mo" not in row["formula"]
    assert row["comp_key"] == parse_composition(row["formula"]).comp_key
    assert ex.amount_text(1e-7) == "0.0000001" and ex.amount_text(20.0) == "20" and ex.amount_text(33.5) == "33.5"


def test_hardness_in_gpa_is_converted_to_hv():
    parsed = _parse([{"Mo": "50", "Nb": "50", HARDNESS: "4.5"}])
    assert parsed.loc[0, "hv"] == pytest.approx(4.5 * 1000 / 9.80665, rel=1e-15)
    assert ex.to_hv(400.0, "HV") == 400.0


def test_exclusion_reasons_are_recorded_per_row():
    parsed = _parse([
        {"Mo": "50", "Nb": "50", HARDNESS: None},                 # empty hardness
        {"Mo": "50", "Nb": "50", HARDNESS: "abc"},                # not a number
        {"Mo": "50", "Nb": "50", HARDNESS: "0"},                  # <= 0
        {"Mo": "50", "Nb": "50", HARDNESS: "inf"},                # not finite
        {"Mo": "60", "Nb": "-10", "Ta": "50"},                    # negative element
        {},                                                       # every element 0
        {"Mo": "x", "Nb": "50"},                                  # element not a number
        {"Mo": None, "Nb": "50"},                                 # empty element cell
        {"Mo": "-1", "Nb": "50", HARDNESS: None},                 # both reasons
        {"Mo": "49", "Nb": "49"},                                 # sum 98: listed, kept
    ])
    reasons = parsed["exclusion_reasons"].fillna("").tolist()
    assert all(r == "target_invalid" for r in reasons[:4])
    assert all(r.startswith("composition_invalid") for r in reasons[4:8])
    assert "negative" in reasons[4] and "all elements 0" in reasons[5] and "not a number" in reasons[6]
    assert reasons[8].startswith("composition_invalid") and reasons[8].endswith("target_invalid")
    assert parsed["excluded"].tolist() == [True] * 9 + [False]
    assert parsed["sum_off"].tolist()[-1] and not parsed["sum_off"].tolist()[0]
    assert parsed["alloy_id"].tolist()[:3] == ["ge001", "ge002", "ge003"]


def test_rows_of_one_composition_are_merged_by_their_median():
    parsed = _parse([{"Mo": "50", "Nb": "50", HARDNESS: "4"}, {"Mo": "25", "Nb": "75", HARDNESS: "6"},
                     {"Mo": "50.0", "Nb": "50.0", HARDNESS: "5"}, {"Nb": "50", "Mo": "50", HARDNESS: "9"},
                     {"Mo": "50", "Nb": "50", HARDNESS: None}])
    merged = ex.merge_compositions(parsed)
    assert merged["n_rows"].tolist() == [3, 1]
    first = merged.iloc[0]
    hv = np.array([4.0, 5.0, 9.0]) * 1000 / 9.80665
    assert first["alloy_ids"] == "ge001;ge003;ge004" and first["y_ext"] == pytest.approx(np.median(hv))
    assert first["y_sd"] == pytest.approx(np.std(hv, ddof=1)) and pd.isna(merged.iloc[1]["y_sd"])


# -------------------------------------------------------------------- sets


def test_sets_new_element_known_composition_and_new_composition():
    alloys = pd.DataFrame({"comp_key": [
        "Mo:0.3000;Nb:0.3000;Ru:0.1000;Ta:0.3000",                 # Ru: not in the dictionary
        "Hf:0.2530;Nb:0.2470;Ta:0.2500;Ti:0.2500",                 # 0.003 from a development composition
        "Hf:0.2560;Nb:0.2440;Ta:0.2500;Ti:0.2500",                 # 0.006 away
    ]})
    dev = ["Hf:0.2500;Nb:0.2500;Ta:0.2500;Ti:0.2500", "Mo:0.5000;W:0.5000"]
    assert ex.assign_sets(alloys, set(MODEL_ELEMENTS), dev, 0.005) == ["S", "K", "P"]
    assert ex.assign_sets(alloys, set(MODEL_ELEMENTS) | {"Ru"}, dev, 0.005)[0] == "P"


def test_main_set_is_p_unless_it_is_smaller_than_min_primary():
    assert ex.main_sets({"P": 20, "S": 3, "K": 1}, 20) == ["P"]
    assert ex.main_sets({"P": 19, "S": 3, "K": 1}, 20) == ["P", "S"]
    assert ex.main_sets({"S": 3}, 20) == ["P", "S"]


# ------------------------------------------------------ dictionary extension


def test_extension_stops_when_the_bundle_rows_are_not_reproduced(synthetic):
    bundle = copy.deepcopy({k: v for k, v in synthetic["bundle"].items() if k != "pipeline"})
    hf = next(row for row in bundle["element_dict"] if row["element"] == "Hf")
    hf["atomic_radius"] = (hf["atomic_radius"] or 1.0) + 0.01
    with pytest.raises(ex.ExternalError, match="Hf.atomic_radius"):
        ex.dictionary_extension(bundle, ["Ru"])
    assert ex.dictionary_extension(synthetic["bundle"], list(MODEL_ELEMENTS)) == []


def test_extended_copy_predicts_known_alloys_exactly_as_the_bundle(synthetic):
    from mpeaml.features import build_features
    from mpeaml.predict import element_frame, parse_inputs, predict_task, record_elements_of

    cfg = resolve_config()
    bundle = synthetic["bundle"]
    rows = ex.dictionary_extension(bundle, ["Ru", "Mo"])
    assert [r["element"] for r in rows] == ["Ru"] and rows[0]["category"]
    extended = ex.extended_bundle(bundle, rows)
    assert extended["pipeline"] is bundle["pipeline"] and extended["kept_columns"] == bundle["kept_columns"]
    assert len(bundle["element_dict"]) == len(MODEL_ELEMENTS)                 # the bundle itself is unchanged
    text = pd.DataFrame({"alloy_id": ["a1", "a2", "a3"], "formula": ["Hf20 Nb30 Ta25 Ti25", "Mo50 W50", "Ru10 Mo45 Nb45"],
                         "processing": "CAST", "test_type": None, "test_temperature": "25.0", "rt_ys": None})
    parsed = parse_inputs(text.astype(object).where(text.notna(), None), cfg)
    original, copied = predict_task("hv", bundle, parsed, cfg), predict_task("hv", extended, parsed, cfg)
    pd.testing.assert_frame_equal(original.iloc[:2], copied.iloc[:2])
    known = parsed.iloc[:2]
    frame = known[["record_id", "processing", "test_type", "test_temperature"]]
    pd.testing.assert_frame_equal(
        build_features(frame, record_elements_of(known), element_frame(bundle), bundle["feature_spec"]),
        build_features(frame, record_elements_of(known), element_frame(extended), bundle["feature_spec"]))
    assert pd.isna(original.loc[2, "predicted"]) and "element_not_in_dictionary" in original.loc[2, "reason"]
    assert np.isfinite(copied.loc[2, "predicted"]) and "unseen_element" in copied.loc[2, "coverage_flags"]


# ----------------------------------------------------------------- controls


def test_family_mean_uses_cast_records_made_of_family_elements_only():
    dev = pd.DataFrame({"record_id": ["a", "b", "c", "d"], "y": [100.0, 200.0, 300.0, 1000.0],
                        "processing": ["CAST", "CAST", "WROUGHT", "CAST"],
                        "comp_key": ["Mo:0.5000;Nb:0.5000", "Hf:0.5000;Ru:0.5000", "Mo:0.5000;Nb:0.5000",
                                     "Al:0.5000;Nb:0.5000"]})
    ext = {"family_elements": list(FAMILY), "assume": {"processing": "CAST"}}
    assert ex.family_records(dev, ext)["record_id"].tolist() == ["a", "b"]
    candidates = ex.nearest_candidates(dev, ext)
    assert candidates["comp_key"].tolist() == ["Al:0.5000;Nb:0.5000", "Hf:0.5000;Ru:0.5000", "Mo:0.5000;Nb:0.5000"]
    assert candidates["n_records"].tolist() == [1, 1, 1]


def test_nearest_alloy_uses_l1_distance_and_averages_ties():
    candidates = pd.DataFrame({"comp_key": ["Mo:0.5000;Nb:0.5000", "Mo:0.5000;Ta:0.5000", "W:1.0000"],
                               "y_median": [300.0, 500.0, 900.0]})
    value, distance = ex.nearest_alloy("Mo:0.5000;Nb:0.2500;Ta:0.2500", candidates)
    assert value == 400.0 and distance == pytest.approx(0.5)                   # tie: mean of 300 and 500
    value, distance = ex.nearest_alloy("Mo:0.5000;Nb:0.4000;Ta:0.1000", candidates)
    assert value == 300.0 and distance == pytest.approx(0.2)
    assert ex.nearest_alloy("W:1.0000", candidates.iloc[:0]) == (None, None)


def test_controls_and_references_come_from_the_development_side(locked, synthetic):
    dev = ex.development_side(locked.cfg)
    records = synthetic["dataset"].loc[synthetic["dataset"]["role"].eq("dev")]
    controls = ex.control_values(dev, locked.cfg["external"])
    assert controls["mean"]["value"] == pytest.approx(records["y"].mean())
    family = records.loc[records["processing"].eq("CAST") & records["formula"].map(
        lambda f: set(parse_composition(f).fractions) <= set(FAMILY))]
    assert controls["family_mean"]["value"] == pytest.approx(family["y"].mean())
    assert controls["family_mean"]["n_records"] == len(family)
    cast = records.loc[records["processing"].eq("CAST")]
    assert controls["nearest_alloy"]["n_candidates"] == cast["comp_key"].nunique()
    refs = ex.reference_values(dev, locked.cfg["external"])
    assert (refs["cv_mae"], refs["strict_mae"]) == (72.04, 106.7)
    test = dev.test_predictions
    assert refs["test_rho"] == pytest.approx(test["actual"].corr(test["predicted"], method="spearman"))


# --------------------------------------------------------------- statistics


def test_spearman_is_the_one_of_the_internal_reports():
    from mpeaml.reporting.evaluation import _spearman

    rng = np.random.default_rng(3)
    a, b = rng.integers(0, 5, 30).astype(float), rng.normal(size=30)          # ties included
    assert ex.spearman(a, b) == _spearman(pd.DataFrame({"actual": a, "predicted": b}))
    assert ex.spearman([1.0, 2.0], [2.0, 1.0]) is None
    rows = ex.spearman_rows(np.vstack([a, b]), np.vstack([b, a]))
    assert rows == pytest.approx([ex.spearman(a, b)] * 2, abs=1e-12)
    assert np.isnan(ex.spearman_rows(np.ones((1, 5)), np.arange(5.0)[None, :])[0])


@pytest.mark.parametrize(("low", "high", "expected"), [(80, 90, "larger"), (50, 60, "smaller"),
                                                        (60, 80, "indistinguishable"), (None, None, "not_evaluable")])
def test_h1(low, high, expected):
    assert ex.h1_verdict(low, high, 72.0) == expected


@pytest.mark.parametrize(("low", "high", "expected"), [(90, 120, "consistent"), (80, 100, "below"),
                                                        (110, 130, "above"), (None, None, "not_evaluable")])
def test_h2(low, high, expected):
    assert ex.h2_verdict(low, high, 106.7) == expected


@pytest.mark.parametrize(("gain", "ci", "expected"), [
    (25.0, (5.0, 30.0), ("usable", False)), (20.0, (-1.0, 9.0), ("usable", True)),
    (10.0, (-2.0, 8.0), ("indicative", True)), (0.0, (-5.0, 5.0), ("not_better", True)),
    (-5.0, (-9.0, -1.0), ("not_better", False)), (None, (None, None), ("not_evaluable", None))])
def test_h3(gain, ci, expected):
    assert ex.h3_verdict(gain, *ci, 20.0) == expected


@pytest.mark.parametrize(("ci", "test_rho", "expected"), [
    ((0.1, 0.6), 0.88, ("ranks", True)), ((0.2, 0.95), 0.88, ("ranks", False)),
    ((-0.1, 0.5), 0.88, ("does_not_rank", True)), ((0.1, 0.6), None, ("ranks", None)),
    ((None, None), 0.88, ("not_evaluable", None))])
def test_h4(ci, test_rho, expected):
    assert ex.h4_verdict(*ci, test_rho) == expected


@pytest.mark.parametrize(("low", "high", "expected"), [(5, 20, "tracks_error"), (-20, -5, "inverted"),
                                                        (-5, 5, "indistinguishable"), (None, None, "not_evaluable")])
def test_h5(low, high, expected):
    assert ex.h5_verdict(low, high) == expected


def _alloys(n_p: int, n_s: int = 0, n_k: int = 0, *, seed: int = 0, statuses=None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_p + n_s + n_k
    y = rng.uniform(300, 700, n)
    predicted = y + rng.normal(0, 30, n)
    frame = pd.DataFrame({
        "alloy_ids": [f"ge{i:03d}" for i in range(n)], "comp_key": [f"Mo:{i}" for i in range(n)],
        "set": ["P"] * n_p + ["S"] * n_s + ["K"] * n_k, "n_rows": 1, "y_ext": y, "y_sd": None,
        "predicted": predicted, "abs_error": np.abs(predicted - y), "pred_mean": 467.0,
        "pred_family_mean": 395.0, "pred_nearest_alloy": y + rng.normal(0, 80, n),
        "nearest_distance": rng.uniform(0, 1, n), "literature_cast_median": None,
        "coverage_status": statuses if statuses is not None else ["In-domain"] * n, "coverage_flags": None,
    })
    return frame


REGISTRATION = {"references": {"cv_mae": 72.0, "strict_mae": 106.7, "test_rho": 0.88, "family_oof_mae": 60.0,
                               "family_oof_n_records": 22}}
EXT = {"bootstrap": {"n": 300, "seed": 42, "level": 0.95}, "min_effect_pct": 20.0, "min_group": 10}


def test_bootstrap_is_reproducible_with_the_seed():
    alloys = _alloys(25, 5)
    first, rows = ex.analyse(alloys, REGISTRATION, EXT, ["P"])
    again, rows_again = ex.analyse(alloys, REGISTRATION, EXT, ["P"])
    assert json.dumps(to_native(first), sort_keys=True) == json.dumps(to_native(again), sort_keys=True)
    assert rows == rows_again
    other, _ = ex.analyse(alloys, REGISTRATION, {**EXT, "bootstrap": {**EXT["bootstrap"], "seed": 7}}, ["P"])
    assert other["main"]["mae"] == first["main"]["mae"] and other["main"]["mae_ci"] != first["main"]["mae_ci"]


def test_model_and_controls_share_the_resamples_and_the_strongest_control_is_chosen_on_the_main_set():
    result, rows = ex.analyse(_alloys(30), REGISTRATION, EXT, ["P"])
    main = result["main"]
    assert main["n"] == 30 and main["judged"] and result["hypotheses"]["H1"]["verdict"] != "not_evaluable"
    assert main["strongest_control"] == min(main["controls"], key=lambda c: main["controls"][c]["mae"])
    h3 = result["hypotheses"]["H3"]
    assert h3["strongest"] == main["strongest_control"] and h3["verdict"] == "usable"   # model ~N(0, 30), others worse
    nearest = main["controls"]["nearest_alloy"]
    assert nearest["difference"] == pytest.approx(nearest["mae"] - main["mae"])
    stats = {r["statistic"] for r in rows}
    assert {"mae_model", "spearman_rho", "mae_mean", "difference_nearest_alloy", "improvement_pct_family_mean"} <= stats


def test_fewer_than_ten_main_compositions_are_not_judged():
    result, _ = ex.analyse(_alloys(8, 1), REGISTRATION, EXT, ["P", "S"])
    hyp = result["hypotheses"]
    assert result["main"]["n"] == 9 and not result["main"]["judged"] and result["main"]["mae"] is not None
    assert [hyp[h]["verdict"] for h in ("H1", "H2", "H3", "H4", "H5")] == ["not_evaluable"] * 5


def test_h5_compares_in_domain_with_flagged_or_partial_with_strong():
    statuses = ["In-domain"] * 12 + ["Partial extrapolation"] * 10 + ["Strong extrapolation"] * 2
    alloys = _alloys(24, statuses=statuses)
    alloys.loc[12:, "abs_error"] += 200.0                                    # flagged predictions err more
    result, _ = ex.analyse(alloys, REGISTRATION, EXT, ["P"])
    h5 = result["hypotheses"]["H5"]
    assert (h5["comparison"], h5["n_low"], h5["n_high"], h5["verdict"]) == ("in_domain_vs_flagged", 12, 12,
                                                                            "tracks_error")
    statuses = ["In-domain"] * 5 + ["Partial extrapolation"] * 10 + ["Strong extrapolation"] * 10
    alloys = _alloys(25, statuses=statuses)
    alloys.loc[5:14, "abs_error"] += 300.0                                    # Partial errs more than Strong
    h5 = ex.analyse(alloys, REGISTRATION, EXT, ["P"])[0]["hypotheses"]["H5"]
    assert (h5["comparison"], h5["verdict"]) == ("partial_vs_strong", "inverted")
    statuses = ["In-domain"] * 5 + ["Partial extrapolation"] * 15 + ["Strong extrapolation"] * 5
    h5 = ex.analyse(_alloys(25, statuses=statuses), REGISTRATION, EXT, ["P"])[0]["hypotheses"]["H5"]
    assert h5["verdict"] == "not_evaluable" and h5["comparison"] is None


# ------------------------------------------------------------- no peeking


VALUES = ("31.4159", "27.1828", "41.4214", "6.0221", "2718.28", "1.6180")


def _distinctive_file(root, data_rows: bytes | None = None):
    header = ",".join(HEADER).encode("utf-8") + b"\n"
    if data_rows is None:
        values = ["31.4159", "27.1828", "41.4214", "0", "0", "0", "0", "0", "0", "2718.28", "6.0221", "1.6180"]
        data_rows = (",".join(values) + "\n").encode("utf-8") * 3
    path = root / "data" / "external" / "distinct.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + data_rows)
    return "data/external/distinct.csv", ex.md5_file(path), sha256_file(path)


def test_inspect_shows_hashes_size_lines_and_column_names_but_no_value(root, capsys, monkeypatch):
    rel, md5, sha = _distinctive_file(root)
    cfg = _config(rel, md5, None)
    monkeypatch.setattr(ex, "resolve_config", lambda source: cfg)
    assert ex.main(["--inspect"]) == 0
    out = capsys.readouterr().out
    assert sha in out and md5 in out and "matches external.source.md5" in out and "not pinned yet" in out
    assert "data lines: 3" in out and f"bytes: {(root / rel).stat().st_size}" in out
    assert all(json.dumps(name) in out for name in HEADER) and "license field: empty (not stated)" in out
    assert not any(value in out for value in VALUES)
    logs = "".join(p.read_text(encoding="utf-8") for p in (root / "runs" / "logs").glob("*.log"))
    assert not any(value in logs for value in VALUES)


def test_inspect_and_register_never_read_a_data_row(locked, monkeypatch):
    """Data rows that cannot be decoded: reading any of them would fail."""
    rel, md5, sha = _distinctive_file(locked.root, b"\xff\xfe\xfd," * 40 + b"\n" + b"\x80\x81\n")
    cfg = _config(rel, md5, sha)

    def forbidden(*args, **kwargs):
        raise AssertionError("a data row was read")

    for name in ("read_rows", "parse_rows", "merge_compositions"):
        monkeypatch.setattr(ex, name, forbidden)
    assert "data lines: 2" in ex.inspect(cfg)
    record = ex.register(cfg)
    assert record["source_file"]["header"] == HEADER and record["source_file"]["sha256"] == sha
    assert read_json(ex.registration_path()) == record
    with pytest.raises(ex.GuardError, match="already exists"):
        ex.register(cfg)


def test_register_records_the_references_controls_and_dictionary_extension(locked):
    record = ex.register(locked.cfg)
    assert record["protocol"] == "ev1" and record["spec_version"] == SPEC_VERSION
    assert record["external_config_sha256"] == ex.block_sha256(locked.cfg["external"], with_change_log=False)
    assert "change_log" not in record["external_config"]
    assert record["locked_model"]["bundle_run_id"] == RUN_ID and record["locked_model"]["test_mae"] == 69.1
    assert record["locked_model"]["bundle_sha256"] == sha256_file(paths.model_dir("hv") / "model_bundle.joblib")
    assert record["dictionary"]["extension_elements"] == ["Ru"]
    assert record["references"]["strict_mae"] == 106.7 and record["controls"]["nearest_alloy"]["table_sha256"]
    assert record["verdict_texts_sha256"] == ex.verdict_texts_sha256()


@pytest.mark.parametrize(("changes", "match"), [
    ({"enabled": False}, "enabled is false"),
    ({"change_log": [{"date": "2026-12-11", "change": "x", "reason": "y", "seen_results": False}]}, "change_log"),
])
def test_register_refuses_an_unready_config(locked, changes, match):
    cfg = _config(locked.rel, locked.md5, locked.sha256, **changes)
    with pytest.raises(ex.GuardError, match=match):
        ex.register(cfg)
    assert not ex.registration_path().exists()


def test_register_refuses_without_pinned_sha256_or_with_wrong_columns(locked):
    with pytest.raises(ex.GuardError, match="sha256 is null"):
        ex.register(_config(locked.rel, locked.md5, None))
    cfg = _config(locked.rel, locked.md5, locked.sha256)
    cfg["external"]["columns"]["hardness"] = "Hardness (HV)"
    with pytest.raises(ex.GuardError, match="not in the header"):
        ex.register(cfg)
    assert not ex.registration_path().exists()


def test_download_keeps_only_a_file_with_the_registered_md5(root, monkeypatch):
    payload = b"a,b\n1,2\n"
    good = hashlib.md5(payload, usedforsecurity=False).hexdigest()
    monkeypatch.setattr(ex, "download", lambda url, dest: dest.write_bytes(payload))
    cfg = _config("data/external/x.csv", "0" * 32, None)
    with pytest.raises(ex.ExternalError, match="discarded"):
        ex.ensure_file(cfg, require_sha256=False)
    assert not list((root / "data" / "external").iterdir())
    info = ex.ensure_file(_config("data/external/x.csv", good, None), require_sha256=False)
    assert info["md5"] == good and (root / "data" / "external" / "x.csv").read_bytes() == payload


def test_figshare_license_field_is_reported_empty_when_not_stated(monkeypatch):
    class Response:
        def __init__(self, record):
            self.body = json.dumps(record).encode("utf-8")

        def read(self):
            return self.body

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    for record, empty in (({"license": {"value": 0, "name": "", "url": ""}}, True), ({"license": None}, True),
                          ({"license": {"value": 1, "name": "CC BY 4.0"}}, False)):
        monkeypatch.setattr(ex.urllib.request, "urlopen", lambda request, timeout, r=record: Response(r))
        text = ex.figshare_license("10.6084/m9.figshare.17032760.v1")
        assert text.startswith("empty (not stated)") is empty
    assert ex.figshare_license("10.1016/j.dib.2022.108582") == "not a Figshare DOI"


# ------------------------------------------------------------------ guards


def test_evaluation_stops_without_a_registration(locked):
    with pytest.raises(ex.GuardError, match="not registered"):
        ex.evaluate(locked.cfg)
    assert not (paths.external_dir() / ex.RESULT_FILE).exists()


def test_evaluation_stops_without_a_pinned_or_matching_sha256(locked):
    ex.register(locked.cfg)
    with pytest.raises(ex.GuardError, match="sha256 is null"):
        ex.evaluate(_config(locked.rel, locked.md5, None))
    with pytest.raises(ex.GuardError, match="not the pinned"):
        ex.evaluate(_config(locked.rel, locked.md5, "0" * 64))


def test_evaluation_stops_when_the_config_changed_without_a_change_log_entry(locked):
    ex.register(locked.cfg)
    with pytest.raises(ex.GuardError, match="change_log"):
        ex.evaluate(_config(locked.rel, locked.md5, locked.sha256, min_effect_pct=25.0))
    early = [{"date": "2020-01-01", "change": "min_effect_pct 20 -> 25", "reason": "r", "seen_results": False}]
    with pytest.raises(ex.GuardError, match="change_log"):
        ex.evaluate(_config(locked.rel, locked.md5, locked.sha256, min_effect_pct=25.0, change_log=early))
    registered = read_json(ex.registration_path())["registered_at"][:10]
    logged = [{"date": registered, "change": "min_effect_pct 20 -> 25", "reason": "r", "seen_results": False}]
    record = ex.evaluate(_config(locked.rel, locked.md5, locked.sha256, min_effect_pct=25.0, change_log=logged))
    assert record["config_changed_after_registration"] and record["change_log"] == logged
    assert record["hypotheses"]["H3"]["min_effect_pct"] == 25.0


def test_evaluation_stops_when_the_locked_model_differs(locked, synthetic):
    ex.register(locked.cfg)
    other = {**synthetic["bundle"], "run_id": "20260202T000000Z"}               # the pipeline run again
    _write_locked(locked.root, locked.cfg, synthetic, bundle=other, run_id="20260202T000000Z")
    record = ex.evaluate(locked.cfg)
    assert record["locked_model"]["rerun"] and record["locked_model"]["registered_bundle_run_id"] == RUN_ID
    _write_locked(locked.root, locked.cfg, synthetic, bundle=other, run_id="20260202T000000Z", test_mae=70.0)
    with pytest.raises(ex.GuardError, match="test_mae"):
        ex.evaluate(locked.cfg)


def test_run_all_skips_the_external_step_unless_enabled_selected_and_registered(locked, monkeypatch):
    cfg = locked.cfg
    assert "not registered" in ex.skip_reason(cfg, ["hv"])
    assert "not among the selected" in ex.skip_reason(cfg, ["ys"])
    disabled = {**cfg, "external": {**cfg["external"], "enabled": False}, "config_name": "fast"}
    assert "enabled is false in config 'fast'" in ex.skip_reason(disabled, ["hv"])
    ex.register(cfg)
    assert ex.skip_reason(cfg, ["hv"]) is None
    steps = [s.name for s in run_all.plan("csv", None, None, "INFO", update_readme=False, run_notebooks=False,
                                          root=locked.root)]
    assert steps[steps.index("posthoc") + 1] == "joint" and steps[steps.index("joint") + 1] == "external"
    assert steps[steps.index("external") + 1] == "report"
    assert "external" not in [s.name for s in run_all.plan("csv", None, None, "INFO", update_readme=False,
                                                           run_notebooks=False, root=locked.root,
                                                           with_external=False)]
    planned = []
    monkeypatch.setattr(run_all, "run_steps", lambda steps, root: planned.append([s.name for s in steps]) or 0)
    monkeypatch.setattr(run_all, "resolve_config", lambda source: cfg)
    args = SimpleNamespace(config=None, tasks=None, log_level="INFO", source="csv", notebooks=False)
    assert run_all._main(args) == 0 and "external" in planned[-1]
    ex.registration_path().unlink()
    assert run_all._main(args) == 0 and "external" not in planned[-1]


def test_archived_validation_is_skipped_refused_and_left_as_committed(locked, monkeypatch):
    """Protocol 2.3: EV1 tested the model of spec 2.2 (report.external_spec). Under another spec_version it is
    archived: run_all skips it, every mode of the CLI and register / evaluate refuse, report --external-only
    refuses, and the README update neither checks it nor rewrites its two blocks."""
    from mpeaml.reporting import load_results, readme_blocks, readme_language, summary_external_section
    from mpeaml.reporting.external import external_state

    ex.register(locked.cfg)                               # registered while current, as EV1 was under 2.2
    archived = copy.deepcopy(locked.cfg)
    archived["report"]["external_spec"] = "2.2" if SPEC_VERSION != "2.2" else "2.1"
    archived = resolve_config(archived)
    assert ex.archived_reason(locked.cfg) is None and "archived" in ex.archived_reason(archived)
    assert ex.skip_reason(archived, ["hv"]).startswith("archived")
    with pytest.raises(ex.GuardError, match="archived"):
        ex.evaluate(archived)
    monkeypatch.setattr(ex, "resolve_config", lambda source: archived)
    for argv in ([], ["--inspect"], ["--register"]):
        assert ex.main(argv) == 1
    planned = []
    monkeypatch.setattr(run_all, "run_steps", lambda steps, root: planned.append([s.name for s in steps]) or 0)
    monkeypatch.setattr(run_all, "resolve_config", lambda source: archived)
    args = SimpleNamespace(config=None, tasks=None, log_level="INFO", source="csv", notebooks=False)
    assert run_all._main(args) == 0 and "external" not in planned[-1]
    with pytest.raises(report.ReadmeBlockError, match="archived"):
        report.run_external(archived, ["hv"], check_git=False)
    results = load_results(archived, ["hv"])
    assert external_state(results) == "archived" and report.external_update_problems(locked.root, results) == []
    import mpeaml.reporting.readme as readme
    for name in ("readme_block", "readme_bo_finding", "readme_figures_block", "readme_learned_block",
                 "readme_literature_block", "readme_limitations_block"):
        monkeypatch.setattr(readme, name, lambda *args, **kwargs: "stub")   # the toy model has no full selection
    with readme_language("en"):
        blocks = readme_blocks(results, {}, "2026-12-16T00:00:00+00:00", None)
    assert "external_finding" not in blocks and "external_limitation" not in blocks and "results" in blocks
    section = "\n".join(summary_external_section(results))
    assert "Archived: EV1 tested the locked `hv` model of spec_version 2.2" in section and "07_external.md" in section


def test_archived_figures_survive_the_figure_cleanup(tmp_path):
    out = report.FigureWriter(tmp_path)
    for rel in ("07_external/parity.png", "readme/fig4_external_validation.png", "readme/fig2_parity.png",
                "01_data/a1.png"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(b"x")
    assert out.clear(keep=out.external_files()) == 2
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.png")) == [
        "07_external/parity.png", "readme/fig4_external_validation.png"]


# ------------------------------------------------------------------ results


def test_evaluation_writes_the_records_of_every_composition(locked):
    ex.register(locked.cfg)
    record = ex.evaluate(locked.cfg)
    sets = record["sets"]
    assert (sets["S"], sets["K"]) == (6, 4) and sets["P"] >= 20 and sets["main"] == ["P"]
    assert sets["P"] + sets["S"] + sets["K"] == sets["n_compositions"] and sets["n_merged_rows"] == 2
    assert record["rows"]["n_rows"] == len(locked.frame) and record["rows"]["exclusions"] == {
        "target_invalid": 1, "composition_invalid": 2}
    assert record["registration_sha256"] == sha256_file(ex.registration_path())
    assert record["dictionary_extension"]["elements"] == ["Ru"]
    alloys = read_csv(paths.external_dir() / ex.ALLOYS_FILE)
    assert tuple(alloys.columns) == ex.ALLOY_COLUMNS and alloys["predicted"].notna().all()
    s = alloys.loc[alloys["set"].eq("S")]
    assert s["coverage_flags"].str.contains("unseen_element").all() and s["unseen_elements"].eq("Ru").all()
    assert alloys.loc[alloys["set"].eq("K"), "literature_cast_median"].notna().all()
    assert alloys.loc[alloys["set"].ne("K"), "literature_cast_median"].isna().all()
    known = alloys.loc[alloys["set"].ne("S")]
    original = _predict(locked.cfg, ex.development_side(locked.cfg).bundle, known["formula"])
    assert known["predicted"].to_numpy() == pytest.approx(original, rel=0, abs=0)
    boot = read_csv(paths.external_dir() / ex.BOOTSTRAP_FILE)
    assert tuple(boot.columns) == ex.BOOTSTRAP_COLUMNS and set(boot["n_boot"]) == {200}
    for hypothesis, verdicts in ex.VERDICTS.items():
        assert record["hypotheses"][hypothesis]["verdict"] in verdicts
    assert ex.evaluate(locked.cfg)["main"] == record["main"]                  # reproducible


# ------------------------------------------------------------------ report


ENGLISH = {
    ("H1", "larger"): "larger than the composition-grouped CV error, as Finding 1 predicts",
    ("H1", "smaller"): "smaller than the composition-grouped CV error: Finding 1's penalty did not appear for this "
                       "laboratory",
    ("H1", "indistinguishable"): "not distinguishable from the composition-grouped CV error",
    ("H2", "consistent"): "consistent with the error registered in advance from composition-and-publication grouping",
    ("H2", "below"): "below the error registered in advance from composition-and-publication grouping",
    ("H2", "above"): "above the error registered in advance from composition-and-publication grouping",
    ("H3", "usable"): "improves on the strongest trivial prediction by at least 20%: usable for this laboratory's "
                      "alloys",
    ("H3", "indicative"): "improves on the strongest trivial prediction by less than 20%: indicative only",
    ("H3", "not_better"): "does not beat the strongest trivial prediction",
    ("H4", "ranks"): "ranks alloys within this one family",
    ("H4", "does_not_rank"): "does not rank alloys within this one family",
    ("H5", "tracks_error"): "coverage flags marked the larger errors",
    ("H5", "inverted"): "flagged predictions were the more accurate ones",
    ("H5", "indistinguishable"): "flagged and unflagged predictions had similar errors",
}
# The Japanese column of the protocol, with "Finding 1" written "発見 1" as in README-日本語.md.
JAPANESE = {
    ("H1", "larger"): "組成でグループ化した CV の誤差より大きい（発見 1 の予想どおり）",
    ("H1", "smaller"): "組成でグループ化した CV の誤差より小さく、この研究室では発見 1 の上乗せは見られなかった",
    ("H1", "indistinguishable"): "組成でグループ化した CV の誤差と区別できない",
    ("H2", "consistent"): "組成と文献でグループ化した CV から事前に登録した値と矛盾しない",
    ("H2", "below"): "組成と文献でグループ化した CV から事前に登録した値より小さい",
    ("H2", "above"): "組成と文献でグループ化した CV から事前に登録した値より大きい",
    ("H3", "usable"): "最良の単純予測を 20% 以上改善：この研究室の合金にも使える",
    ("H3", "indicative"): "最良の単純予測からの改善が 20% 未満：参考程度",
    ("H3", "not_better"): "最良の単純予測に勝てない",
    ("H4", "ranks"): "同じ合金系の中でも順位を当てられる",
    ("H4", "does_not_rank"): "同じ合金系の中では順位を当てられない",
    ("H5", "tracks_error"): "カバレッジ警告は誤差の大きい予測を示していた",
    ("H5", "inverted"): "警告付きの予測の方が正確だった",
    ("H5", "indistinguishable"): "警告の有無で誤差は区別できなかった",
}


def test_verdict_sentences_are_the_registered_wording():
    from mpeaml.reporting import readme_language
    from mpeaml.reporting.external import VERDICT_TEXTS, verdict_text

    for lang, table in (("en", ENGLISH), ("ja", JAPANESE)):
        with readme_language(lang):
            for (hypothesis, verdict), text in table.items():
                assert verdict_text(hypothesis, verdict, 20.0) == text, (lang, hypothesis, verdict)
            assert verdict_text("H1", "not_evaluable") == ("件数が少なく判定できない" if lang == "ja" else
                                                            "too few alloys to judge")
    assert VERDICT_TEXTS["H3"]["zero"] == ("（差は 0 と区別できない）", "(the difference is not distinguishable from zero)")
    assert {h: set(v) for h, v in VERDICT_TEXTS.items() if h != "not_evaluable"} == {
        h: {v for v in verdicts if v != "not_evaluable"} | ({"zero"} if h == "H3" else set())
        for h, verdicts in ex.VERDICTS.items()}


def test_an_interval_with_a_negative_bound_is_not_written_with_a_dash():
    from mpeaml.reporting import readme_language
    from mpeaml.reporting.external import interval_text

    assert interval_text([40.3, 61.7]) == "40.3–61.7"
    assert interval_text([-25.4, 11.9]) == "-25.4 to 11.9"
    with readme_language("ja"):
        assert interval_text([-25.4, 11.9]) == "-25.4〜11.9"
        assert interval_text([0.90, 0.98], fmt=lambda x: f"{x:.2f}") == "0.90–0.98"


def test_compositions_are_shown_with_two_decimals_and_counts_agree_in_number():
    from mpeaml.reporting.external import descriptive_rows, short_formula

    assert short_formula("Mo33.33333333Ru33.33333333W33.33333333") == "Mo33.33Ru33.33W33.33"
    assert short_formula("Hf20.3 Ta24.87 Ti54.83") == "Hf20.3Ta24.87Ti54.83"
    assert short_formula("Re25Ru25Ta25W25") == "Re25Ru25Ta25W25"
    assert short_formula("Zr0.004Ti99.996") == "Zr0.004Ti100"                # a trace stays visible
    d1 = {"n_matched": 1, "n_k": 1, "lab_vs_literature_mae": 3.7, "model_mae_k": 9.1}
    d = {"D1": d1, "D2": {"n_replicated": 2, "median_sd": 24.8}, "D3": {"n_records": 22, "family_oof_mae": 50.7},
         "D4": {"n": 81, "rho": 0.44}}
    assert "(1 K composition)" in descriptive_rows({"descriptive": d}, "HV")[0]["item"]
    d["D1"] = {**d1, "n_matched": 4}
    assert "(4 K compositions)" in descriptive_rows({"descriptive": d}, "HV")[0]["item"]


def _write_readmes(root) -> None:
    for name in ("README.md", "README-日本語.md"):
        (root / name).write_text(README, encoding="utf-8", newline="\n")
    (root / "reports").mkdir(exist_ok=True)
    (root / "reports" / "summary.md").write_text(SUMMARY, encoding="utf-8", newline="\n")


def test_update_readme_is_refused_when_registered_without_a_current_result(locked):
    from mpeaml.reporting import ReadmeBlockError

    _write_readmes(locked.root)
    report.run_external(locked.cfg, ["hv"], update_readme=True, check_git=False)      # not registered: markers only
    assert (locked.root / "README.md").read_text(encoding="utf-8") == README
    ex.register(locked.cfg)
    with pytest.raises(ReadmeBlockError, match="no current result"):
        report.run_external(locked.cfg, ["hv"], update_readme=True, check_git=False)
    with pytest.raises(ReadmeBlockError, match="no current result"):
        report.run(locked.cfg, ["hv"], update_readme=True, check_git=False)
    ex.evaluate(locked.cfg)
    stale = _config(locked.rel, locked.md5, locked.sha256)
    stale["external"]["change_log"] = [{"date": "2999-01-01", "change": "c", "reason": "r", "seen_results": True}]
    with pytest.raises(ReadmeBlockError, match="another external block"):
        report.run_external(stale, ["hv"], update_readme=True, check_git=False)
    assert (locked.root / "README.md").read_text(encoding="utf-8") == README


def test_external_report_figures_summary_section_and_readme_blocks(locked):
    from mpeaml.reporting import README_FILES

    _write_readmes(locked.root)
    ex.register(locked.cfg)
    record = ex.evaluate(locked.cfg)
    out = report.run_external(locked.cfg, ["hv"], update_readme=True, check_git=False)
    assert out["readme_changed"]
    figures = locked.root / "figures"
    for rel in ("07_external/parity.png", "07_external/errors_by_coverage.png", "readme/fig4_external_validation.png"):
        assert (figures / rel).is_file(), rel
    text = (locked.root / "reports" / "07_external.md").read_text(encoding="utf-8")
    hyp = record["hypotheses"]
    assert "# External validation (EV1)" in text and "## Table 2 Main result" in text and "## Limitations" in text
    assert ENGLISH[("H1", hyp["H1"]["verdict"])] in text and "None." in text            # no change logged
    assert "ge0" not in text.split("## Table 5")[0]                                     # no per-alloy listing
    if hyp["H5"]["comparison"] == "in_domain_vs_flagged":                               # readable, not the key
        assert "MAE flagged − In-domain" in text and "in_domain_vs_flagged" not in text
    summary = (locked.root / "reports" / "summary.md").read_text(encoding="utf-8")
    assert summary.index("## External validation (EV1)") < summary.index("## Next steps")
    assert summary.index("## Candidate-selection simulation") < summary.index("## External validation (EV1)")
    english = (locked.root / README_FILES["en"]).read_text(encoding="utf-8")
    japanese = (locked.root / README_FILES["ja"]).read_text(encoding="utf-8")
    finding = english.split("<!-- external_finding:start -->")[1].split("<!-- external_finding:end -->")[0]
    assert "**Finding 4: An independent laboratory, with the rules committed before the data were read.**" in finding
    assert ENGLISH[("H1", hyp["H1"]["verdict"])] in finding and "figures/readme/fig4_external_validation.png" in finding
    assert "reports/07_external.md" in finding and len(finding.strip().split("\n")) == 3
    assert "**発見 4：" in japanese and JAPANESE[("H1", hyp["H1"]["verdict"])] in japanese
    limitation = english.split("<!-- external_limitation:start -->")[1].split("<!-- external_limitation:end -->")[0]
    assert "one laboratory" in limitation and "not redistributed" in limitation
    assert "- hand-written limitation\n" in english and "- generated limitation\n" in english    # untouched
    assert "- **Finding 3:** old" in english                                                     # other blocks too
    again = report.run_external(locked.cfg, ["hv"], update_readme=True, check_git=False)
    assert not again["readme_changed"]


def test_reports_say_when_the_external_validation_is_disabled_or_not_registered(root):
    from mpeaml.reporting import external_report, load_results, readme_external_finding, summary_external_section

    cfg = _current()
    results = load_results(cfg, ["hv"])
    assert "Not registered yet" in external_report(results, {}, "2026-12-11T00:00:00+00:00", None)
    assert readme_external_finding(results) == ""
    assert "Not registered yet" in "\n".join(summary_external_section(results))
    disabled = copy.deepcopy(cfg)
    disabled["external"]["enabled"] = False
    results = load_results(resolve_config(disabled), ["hv"])
    assert "disabled in this config" in external_report(results, {}, "2026-12-11T00:00:00+00:00", None)
    assert "Disabled in this config" in "\n".join(summary_external_section(results))


@pytest.mark.skipif(GIT is None, reason="git is not installed")
def test_readme_update_needs_a_result_made_after_the_registration_commit(locked):
    from mpeaml.reporting import load_results

    def git(*args):
        return subprocess.run([GIT, "-C", str(locked.root), "-c", "user.name=test", "-c",
                               "user.email=test@example.invalid", *args], check=True, capture_output=True,
                              encoding="utf-8").stdout.strip()

    git("init", "-q")
    (locked.root / ".gitignore").write_text("data/\nruns/\nmodels/\n", encoding="utf-8")
    _write_readmes(locked.root)
    git("add", "-A")
    git("commit", "-q", "-m", "init")
    before = git("rev-parse", "HEAD")
    ex.register(locked.cfg)
    record = ex.evaluate(locked.cfg)                                          # not committed yet
    results = load_results(locked.cfg, ["hv"])
    assert "is not committed" in report.external_update_problems(locked.root, results)[0]
    git("add", "docs/external_registration.json")
    git("commit", "-q", "-m", "register")
    registered = git("rev-parse", "HEAD")
    assert ex.registration_commit(locked.root) == registered
    assert record["code_commit"] == before                                    # made before the registration commit
    problems = report.external_update_problems(locked.root, load_results(locked.cfg, ["hv"]))
    assert len(problems) == 1 and "was not made after the registration commit" in problems[0]
    record = ex.evaluate(locked.cfg)
    assert record["code_commit"] == registered
    assert report.external_update_problems(locked.root, load_results(locked.cfg, ["hv"])) == []
    path = paths.external_dir() / ex.RESULT_FILE
    write_json({**read_json(path), "code_commit": f"{registered}-dirty"}, path)
    problems = report.external_update_problems(locked.root, load_results(locked.cfg, ["hv"]))
    assert len(problems) == 1 and "uncommitted code" in problems[0]
    assert ex.is_ancestor(before, registered, locked.root) and not ex.is_ancestor(registered, before, locked.root)
