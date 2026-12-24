"""Joint evaluation (descriptive): pairing, the two probability calculations, limits, intervals, order
violations, the README wording, staleness, `report --joint-only` and the contradiction warning of predict.
Synthetic data only; no result of the real data is fixed here."""

import json

import numpy as np
import pandas as pd
import pytest

from mpeaml import joint, paths, predict, report
from mpeaml.config import ConfigError, resolve_config
from mpeaml.export import DELIVERABLES_FILE
from mpeaml.fileio import write_csv, write_json
from mpeaml.reporting import (
    link_key, link_text, LINK_TEXTS, load_results, readme_joint_limitation, readme_language, README_FILES,
)

DEV, TEST = "development_oof", "test"


def _cfg(**joint_overrides):
    cfg = resolve_config()
    cfg["joint"] = {**cfg["joint"], **joint_overrides}
    return cfg


def _rows(task_id, ids, groups, actual, predicted, source):
    return pd.DataFrame({"task_id": task_id, "record_id": ids, "group_id": groups, "actual": actual,
                         "predicted": predicted, "prediction_source": source})


def _synthetic(n_groups=12, per_group=3, seed=0, n_test_groups=3):
    """Long prediction table of ys, elong_t and uts_t with linked errors, development OOF and test rows."""
    rng = np.random.default_rng(seed)
    parts = []
    record = 0
    for g in range(n_groups + n_test_groups):
        source = DEV if g < n_groups else TEST
        for _ in range(per_group):
            record += 1
            rid = f"r{record:04d}"
            ys = rng.normal(600, 150)
            e = rng.normal(0, 60)
            parts.append(_rows("ys", [rid], [g], [ys], [ys - e], source))
            el = max(0.0, 40 - 0.03 * (ys - 600) + rng.normal(0, 8))
            parts.append(_rows("elong_t", [rid], [g], [el], [el + 0.05 * e + rng.normal(0, 3)], source))
            uts = ys + abs(rng.normal(250, 80))
            parts.append(_rows("uts_t", [rid], [g], [uts], [uts - 0.8 * e + rng.normal(0, 30)], source))
    return pd.concat(parts, ignore_index=True)


def _write_inputs(root, predictions, tasks=("hv", "ys", "uts_t", "elong_t", "ys_ht", "e_exp"), run_id="20260101T000000Z"):
    write_json({"run_id": run_id, "requested_tasks": list(tasks),
                "tasks": {t: {"status": "evaluated"} for t in tasks}}, root / "runs" / DELIVERABLES_FILE)
    write_csv(predictions, root / "runs" / "all_targets" / "predictions.csv")


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    return tmp_path


# ------------------------------------------------------------------ config


def test_config_cross_checks_of_the_joint_block():
    cfg = resolve_config()
    raw = json.loads(json.dumps({k: v for k, v in cfg.items() if k != "config_name"}))
    raw["joint"]["pairs"]["bad"] = {"tasks": ["ys", "nope"], "ordered": False}
    raw["joint"]["pairs"]["units"] = {"tasks": ["ys", "elong_t"], "ordered": True}
    raw["joint"]["pairs"]["same"] = {"tasks": ["ys", "ys"], "ordered": False}
    with pytest.raises(ConfigError) as err:
        resolve_config(raw)
    text = str(err.value)
    assert "joint.pairs.bad.tasks" in text and "nope" in text
    assert "joint.pairs.units.ordered" in text and "different units" in text
    assert "joint.pairs.same.tasks" in text and "duplicate" in text


# ------------------------------------------------------------------ pairing and probabilities


def test_pairs_only_records_with_the_same_prediction_source():
    table = pd.concat([
        _rows("ys", ["a", "b", "c"], [1, 2, 3], [500, 600, 700], [510, 590, 650], [DEV, DEV, TEST]),
        _rows("elong_t", ["a", "b", "c", "d"], [1, 2, 3, 4], [30, 20, 10, 5], [28, 22, 12, 6], [DEV, TEST, TEST, DEV]),
    ])
    paired = joint.pair_records(table, "ys", "elong_t")
    assert paired["record_id"].tolist() == ["a", "c"]                   # b: dev in ys, test in elong_t; d: ys only
    assert paired["prediction_source"].tolist() == [DEV, TEST]
    assert paired.loc[0, "residual_a"] == -10 and paired.loc[0, "residual_b"] == 2


def test_probabilities_match_a_hand_calculation_and_leave_out_the_own_composition():
    pool = pd.DataFrame({"group_id": [1, 2, 2, 3], "residual_a": [10.0, -10.0, 0.0, 5.0],
                         "residual_b": [1.0, -1.0, 2.0, -3.0]})
    pairs = pd.DataFrame({"group_id": [2, 9], "predicted_a": [100.0, 100.0], "predicted_b": [10.0, 10.0]})
    p = joint.joint_probabilities(pairs, pool, (105.0, 10.0))
    # row 0 (group 2): pool rows of groups 1 and 3 only -> a hits [110, 105] both; b hits [11, 7] -> 1/2
    assert p.loc[0, "p_product"] == pytest.approx(1.0 * 0.5) and p.loc[0, "p_paired"] == pytest.approx(0.5)
    # row 1 (group 9, not in the pool): a hits [110, 90, 100, 105] -> 2/4; b hits [11, 9, 12, 7] -> 2/4; both: 1/4
    assert p.loc[1, "p_product"] == pytest.approx(0.25) and p.loc[1, "p_paired"] == pytest.approx(0.25)


def test_limits_come_from_the_development_side_only():
    cfg = _cfg(min_groups=2, bootstrap={"n": 100, "seed": 1, "level": 0.95})
    table = _synthetic(n_groups=6, per_group=2)
    test = table["prediction_source"].eq(TEST)
    shifted = table.copy()
    shifted.loc[test, "actual"] += 10_000                               # test values cannot move the limits
    a, _ = joint.evaluate_pair("yield_elongation", cfg["joint"]["pairs"]["yield_elongation"], table, cfg)
    b, rows = joint.evaluate_pair("yield_elongation", cfg["joint"]["pairs"]["yield_elongation"], shifted, cfg)
    assert a["limits"] == b["limits"]
    dev = table.loc[table["prediction_source"].eq(DEV)]
    assert a["limits"][0] == pytest.approx(np.median(dev.loc[dev["task_id"].eq("ys"), "actual"]))
    assert set(rows["side"]) == {"development", "test"} and list(rows.columns) == list(joint.PAIR_COLUMNS)


def test_a_side_with_few_compositions_gets_counts_only():
    cfg = _cfg()                                                        # min_groups 10, test side has 3
    record, _ = joint.evaluate_pair("yield_tensile", cfg["joint"]["pairs"]["yield_tensile"], _synthetic(), cfg)
    test = record["sides"]["test"]
    assert test["counts_only"] and set(test) == {"n_records", "n_groups", "counts_only", "reason"}
    assert test["n_groups"] == 3 and test["n_records"] == 9
    dev = record["sides"]["development"]
    assert not dev["counts_only"] and dev["n_groups"] == 12 and "rho_residual_ci" in dev


def test_same_seed_gives_the_same_intervals_and_order_violations_are_counted():
    cfg = _cfg(bootstrap={"n": 200, "seed": 7, "level": 0.95})
    table = _synthetic()
    pair = cfg["joint"]["pairs"]["yield_tensile"]
    a, _ = joint.evaluate_pair("yield_tensile", pair, table, cfg)
    b, _ = joint.evaluate_pair("yield_tensile", pair, table, cfg)
    assert a == b
    other, _ = joint.evaluate_pair("yield_tensile", pair, table, _cfg(bootstrap={"n": 200, "seed": 8, "level": 0.95}))
    assert other["sides"]["development"]["rho_residual_ci"] != a["sides"]["development"]["rho_residual_ci"]
    dev = table.loc[table["prediction_source"].eq(DEV)]
    ys = dev.loc[dev["task_id"].eq("ys")].set_index("record_id")
    uts = dev.loc[dev["task_id"].eq("uts_t")].set_index("record_id")
    m = a["sides"]["development"]
    assert m["n_order_violations"] == int((ys["predicted"] > uts["predicted"]).sum())
    assert m["n_order_violations_actual"] == 0                          # synthetic uts is always above ys
    unordered, _ = joint.evaluate_pair("yield_elongation", cfg["joint"]["pairs"]["yield_elongation"], table, cfg)
    assert "n_order_violations" not in unordered["sides"]["development"]


# ------------------------------------------------------------------ run and report


def test_run_writes_the_record_and_skips_pairs_without_an_evaluation(root):
    cfg = _cfg(bootstrap={"n": 100, "seed": 42, "level": 0.95})
    table = _synthetic()
    _write_inputs(root, table.loc[table["task_id"].ne("elong_t")], tasks=("ys", "uts_t"))
    record = joint.run(cfg)
    assert "elong_t" in record["pairs"]["yield_elongation"]["skipped"]
    assert record["pairs"]["yield_tensile"]["skipped"] is None
    assert record["evaluate_run_id"] == "20260101T000000Z" and record["evaluate_tasks"] == ["ys", "uts_t"]
    assert (root / "runs" / "joint" / joint.RESULT_FILE).is_file()
    rows = pd.read_csv(root / "runs" / "joint" / joint.PAIRS_FILE)
    assert set(rows["pair"]) == {"yield_tensile"}
    only = joint.run(cfg, ["ys"])
    assert "not selected" in only["pairs"]["yield_tensile"]["skipped"]


def test_report_reads_only_a_current_record(root):
    cfg = _cfg(bootstrap={"n": 100, "seed": 42, "level": 0.95})
    _write_inputs(root, _synthetic())
    joint.run(cfg)
    results = load_results(cfg)
    assert results.joint.current
    other = _cfg(min_groups=11, bootstrap={"n": 100, "seed": 42, "level": 0.95})
    assert any("another joint block" in s for s in load_results(other).joint.stale)
    _write_inputs(root, _synthetic(seed=1), run_id="20260102T000000Z")    # evaluate ran again
    stale = load_results(cfg).joint.stale
    assert any("predictions.csv" in s for s in stale) and any("evaluate run" in s for s in stale)


def test_link_wordings_in_english_and_japanese():
    assert link_key([-0.6, -0.3]) == "opposite" and link_key([0.1, 0.5]) == "together"
    assert link_key([-0.2, 0.3]) == "none" and link_key(None) is None
    for key, ci in (("opposite", [-0.6, -0.3]), ("together", [0.1, 0.5]), ("none", [-0.2, 0.3])):
        assert link_text(ci) == LINK_TEXTS[key][1]
        with readme_language("ja"):
            assert link_text(ci) == LINK_TEXTS[key][0]
    assert LINK_TEXTS["opposite"] == ("は逆向きに連動する", "move in opposite directions")
    assert LINK_TEXTS["together"] == ("は同じ向きに連動する", "move together")
    assert LINK_TEXTS["none"] == ("にはっきりした連動は見られない", "show no clear link")


README = """# T

- hand-written limitation
<!-- joint_limitation:start -->
- **One model per property:** original text
<!-- joint_limitation:end -->
<!-- external_limitation:start -->
old external
<!-- external_limitation:end -->
"""


def test_joint_only_writes_its_own_files_and_block(root):
    cfg = _cfg(bootstrap={"n": 100, "seed": 42, "level": 0.95})
    for name in README_FILES.values():
        (root / name).write_text(README, encoding="utf-8")
    summary = root / "reports" / "summary.md"
    summary.parent.mkdir(parents=True)
    summary.write_text("# Summary\n\n## External validation (EV1)\n\nkept\n\n## Next steps\n\n- x\n", encoding="utf-8")
    other = root / "reports" / "07_external.md"
    other.write_text("untouched\n", encoding="utf-8")

    out = report.run_joint(cfg, update_readme=True, check_git=False)     # no joint result yet: block kept
    assert out["readme_changed"] is False
    assert "original text" in (root / "README.md").read_text(encoding="utf-8")
    assert "No current result" in (root / "reports" / "08_joint.md").read_text(encoding="utf-8")

    _write_inputs(root, _synthetic())
    joint.run(cfg)
    out = report.run_joint(cfg, update_readme=True, check_git=False)
    assert out["readme_changed"] is True
    en = (root / "README.md").read_text(encoding="utf-8")
    ja = (root / "README-日本語.md").read_text(encoding="utf-8")
    assert "original text" not in en and "development compositions the errors of yield strength" in en
    assert "reports/08_joint.md" in en and "old external" in en and "- hand-written limitation" in en
    assert "耐力と伸びの予測誤差" in ja and "old external" in ja
    text = summary.read_text(encoding="utf-8")
    assert "## Joint evaluation (descriptive)" in text and "kept" in text
    assert text.index("## Joint evaluation") < text.index("## Next steps")
    assert other.read_text(encoding="utf-8") == "untouched\n"
    assert (root / "figures" / "08_joint" / "residual_pairs.png").is_file()
    assert not (root / "figures" / "07_external").exists()
    results = load_results(cfg)
    m = results.joint.pair("yield_tensile")["sides"]["development"]
    assert f"In {m['n_order_violations']} of {m['n_records']} pairs" in readme_joint_limitation(results)
    assert f"{m['n_records']} レコード中 {m['n_order_violations']} 件" in ja


# ------------------------------------------------------------------ predict


def test_contradiction_warning_on_both_rows_only_for_alloys_predicted_in_both():
    cfg = resolve_config()
    table = pd.DataFrame({
        "record_id": ["a1", "a1", "a2", "a2", "a3"],
        "task_id": ["ys", "uts_t", "ys", "uts_t", "ys"],
        "status": ["predicted", "predicted", "predicted", "predicted", "predicted"],
        "predicted": [912.0, 842.0, 500.0, 800.0, 1500.0],
        "warnings": [None, "unseen_element: Nd", None, None, None],
    })
    assert predict.add_contradictions(table, cfg) == 1
    text = ("contradiction: predicted yield strength 912 MPa is above predicted tensile strength 842 MPa; "
            "do not use the two together")
    assert table.loc[0, "warnings"] == text
    assert table.loc[1, "warnings"] == f"unseen_element: Nd; {text}"
    assert table.loc[2:, "warnings"].isna().all()


def test_no_contradiction_warning_for_a_compression_test():
    cfg = resolve_config()
    # test_type C: uts_t (tensile tests only) is not predicted, so nothing is compared
    table = pd.DataFrame({"record_id": ["c1", "c1"], "task_id": ["ys", "uts_t"], "test_type": ["C", "C"],
                          "status": ["predicted", "not_predicted"], "predicted": [1500.0, np.nan],
                          "warnings": [None, None]})
    assert predict.add_contradictions(table, cfg) == 0
    assert table["warnings"].isna().all()
