"""Post-hoc additions (2026-12-05): the Reading rule in its order, the scaled reference with the
ratio from the training folds only, and the split balance diagnostics; the README Verdict of protocol 2.3
(the lower of the development verdict and the Reading). Toy inputs only."""

import numpy as np
import pandas as pd
import pytest

from mpeaml.config import resolve_config
from mpeaml.posthoc import scaled_reference
from mpeaml.reporting import Results, TaskResult, readme_language, reading, task_status_rows
from mpeaml.reporting import test_balance as split_balance                    # not collected as a test
from mpeaml.reporting.posthoc import (MIN_CV_R2, cv_only_above, holdout_limitation, indicative_limitation,
                                      reading_text, verdict)


def _dataset(dev_groups, test_groups):
    """Records per group: dev_groups and test_groups are lists of group sizes."""
    rows, record = [], 0
    for role, sizes in (("dev", dev_groups), ("test", test_groups)):
        for size in sizes:
            group = len({r["group_id"] for r in rows}) + 1
            for _ in range(size):
                record += 1
                rows.append({"record_id": f"r{record:05d}", "role": role, "group_id": group, "system_key": f"S{group}"})
    return pd.DataFrame(rows)


def _dev(verdict="usable", gain=40.0, strongest="mean", holds_zero=False):
    """selection.json development_check (protocol 2.3) with the fields the reports read."""
    return {"verdict": verdict, "improvement_pct": gain, "strongest": strongest, "strongest_cv_mae": 100.0,
            "cv_mae": 100.0 * (1 - gain / 100), "difference_mean": gain, "difference_ci": [-1.0 if holds_zero else 1.0, 2.0],
            "indistinguishable_from_zero": holds_zero}


def _task(task_id, *, usable=True, test_groups=(2, 2, 2), test_mae=50.0, mean_mae=100.0, base_mae=None, cv_r2=0.8,
          rule=None, dev=None):
    data = _dataset([3, 3, 3, 3], list(test_groups))
    return TaskResult(
        task_id, task_id, "MPa",
        info={"base_rule": {"rule": rule} if rule else None, "evaluation_scope": "internal_holdout",
              "dataset_file": "unused"},
        selection={"floor_control": "Mean", "cv_metrics": {"mae_mean": 60.0, "mae_std": 5.0, "r2_mean": cv_r2},
                   "floor_mae": 100.0, "n_folds": 5, "n_reps": 5, "development_check": dev or _dev()},
        evaluation={"status": "evaluated", "usable": usable, "test": {"beats_floor": usable},
                    "layer1": {"test_mae": test_mae, "mean_mae_test": mean_mae, "base_mae_test": base_mae,
                               "floor_mae_test": mean_mae if base_mae is None else base_mae}},
        _tables={"__dataset": data},
    )


def _results(tasks, posthoc=None, cfg=None):
    return Results(cfg=cfg or resolve_config(), task_ids=list(tasks), tasks=tasks, quality=None, manifest=None,
                   sql_checks=None, deliverables=None, predictions=None, predictions_file=None, posthoc=posthoc)


def _per_task_cfg():
    cfg = resolve_config()
    cfg["split"]["holdout"] = "per_task"
    return resolve_config(cfg)


# ------------------------------------------------------------------ Reading


def test_reading_rule_order():
    threshold = resolve_config()["report"]["reference_only_below_pct"]
    assert threshold == 20 and cv_only_above(resolve_config()) == 0.40 and MIN_CV_R2 == 0.3
    tasks = {
        # 1: not passing the check wins over everything else
        "fail": _task("fail", usable=False, test_groups=(9, 1)),
        # 2: one group above 40% of the test records, even with a large improvement
        "dominant": _task("dominant", test_groups=(5, 2, 2), test_mae=10.0),
        "at_line": _task("at_line", test_groups=(4, 3, 3)),                     # exactly 40%: not above
        # 3: improvement on the strongest control below 20%, or CV R² below 0.3
        "weak": _task("weak", test_mae=81.0),                                   # 19% better than the mean
        "low_r2": _task("low_r2", cv_r2=0.29),
        "base_strongest": _task("base_strongest", test_mae=50.0, base_mae=55.0),  # 9% better than the base
        # 4: otherwise
        "usable": _task("usable", test_mae=79.0, cv_r2=0.3),                    # 21% better, R² at the line
    }
    results = _results(tasks)
    keys = {name: reading(results, t)["key"] for name, t in tasks.items()}
    assert keys == {"fail": "not_shown", "dominant": "cv_only", "at_line": "usable", "weak": "indicative",
                    "low_r2": "indicative", "base_strongest": "indicative", "usable": "usable"}
    r = reading(results, tasks["base_strongest"])
    assert r["strongest"] == "base" and r["improvement"] == pytest.approx(100 * (55 - 50) / 55)
    assert reading_text(results, tasks["dominant"]) == "CV only"
    assert all(t.evaluation["usable"] == (name != "fail") for name, t in tasks.items())   # the check is untouched


def test_reading_uses_the_scaled_reference_as_a_control():
    task = _task("ys_ht", test_mae=50.0, mean_mae=300.0, base_mae=200.0, rule="reference_rt")
    assert reading(_results({"ys_ht": task}), task)["key"] is None             # posthoc not run yet: no reading
    posthoc = {"scaled_reference": {"ys_ht": {"test_mae": 58.0}}}
    r = reading(_results({"ys_ht": task}, posthoc), task)
    assert r["strongest"] == "scaled" and r["key"] == "indicative"           # 13.8% better than 58
    posthoc = {"scaled_reference": {"ys_ht": {"test_mae": 90.0}}}
    assert reading(_results({"ys_ht": task}, posthoc), task)["key"] == "usable"


def test_indicative_limitation_names_both_reasons():
    results = _results({"both": _task("both", test_mae=81.0, cv_r2=0.29), "usable": _task("usable")})
    with readme_language("en"):
        (en,) = indicative_limitation(results)
    with readme_language("ja"):
        (ja,) = indicative_limitation(results)
    assert en == "- **`both` is indicative only:** a test gain of +19.0% over the best simple baseline (mean), CV R² 0.29."
    assert ja == "- **`both` は参考扱い：** 最良の単純予測（平均値）に対するテストでの改善が +19.0%、CV の R² が 0.29。"


def test_indicative_limitation_names_the_baseline_as_the_results_table_does():
    """The base control is named as in the README results table (the rule of mixtures for e_exp)."""
    rom = _task("rom", test_mae=50.0, base_mae=55.0, rule="physics_rom_e", dev=_dev("usable", 30.0, strongest="base"))
    results = _results({"rom": rom})
    with readme_language("en"):
        (en,) = indicative_limitation(results)
    with readme_language("ja"):
        (ja,) = indicative_limitation(results)
    assert en == "- **`rom` is indicative only:** a test gain of +9.1% over the best simple baseline (rule of mixtures)."
    assert ja == "- **`rom` は参考扱い：** 最良の単純予測（混合則）に対するテストでの改善が +9.1%。"


def test_indicative_limitation_of_several_tasks_spaces_latin_text():
    """Each task gets its own sentence; a sentence that starts with Latin text has a space after は."""
    results = _results({"weak": _task("weak", test_mae=81.0), "low_r2": _task("low_r2", cv_r2=0.29)})
    with readme_language("en"):
        (en,) = indicative_limitation(results)
    with readme_language("ja"):
        (ja,) = indicative_limitation(results)
    assert en == ("- **`weak` and `low_r2` are indicative only:** `weak`: a test gain of +19.0% over the best simple "
                  "baseline (mean); `low_r2`: CV R² 0.29.")
    assert ja == ("- **`weak`、`low_r2` は参考扱い：** `weak` は最良の単純予測（平均値）に対するテストでの改善が +19.0%。"
                  "`low_r2` は CV の R² が 0.29。")


def test_verdict_is_the_lower_of_development_and_test():
    """Protocol 2.3: the README Verdict is the lower of the development verdict and the Reading; with no test
    reading (CV only) the development verdict alone; not shown stays not shown."""
    tasks = {
        "both_usable": _task("both_usable", test_mae=79.0),
        "dev_lower": _task("dev_lower", test_mae=10.0, dev=_dev("indicative", 12.0)),
        "test_lower": _task("test_lower", test_mae=81.0, dev=_dev("usable", 35.0)),
        "not_better": _task("not_better", test_mae=10.0, dev=_dev("not_better", -3.0, holds_zero=True)),
        "cv_only": _task("cv_only", test_groups=(5, 2, 2), dev=_dev("indicative", 8.0)),
        "fail": _task("fail", usable=False, dev=_dev("usable", 50.0)),
    }
    results = _results(tasks)
    got = {name: verdict(results, t) for name, t in tasks.items()}
    assert {k: v["key"] for k, v in got.items()} == {
        "both_usable": "usable", "dev_lower": "indicative", "test_lower": "indicative", "not_better": "not_better",
        "cv_only": "indicative", "fail": "not_shown"}
    assert got["cv_only"]["cv_only"] and not got["dev_lower"]["cv_only"]
    assert got["not_better"]["indistinguishable"] and not got["both_usable"]["indistinguishable"]
    with readme_language("en"):
        lines = indicative_limitation(results)
    assert any(line.startswith("- **`not_better` is not better than a simple baseline:** a CV gain of -3.0%")
               and "not distinguishable from zero" in line for line in lines)
    no_dev = _task("no_dev")
    no_dev.selection.pop("development_check")
    assert verdict(_results({"no_dev": no_dev}), no_dev)["key"] is None        # trained before 2.3: no verdict


def test_holdout_limitation_describes_the_split_without_a_protocol_version():
    """Per-task hold-out (the rule of 2.2): the README limitation describes the split as drawn; the next protocol
    version is named in docs/audit.md, not in the README (presentation change of 2026-12-13)."""
    cfg = _per_task_cfg()
    results = _results({"dominant": _task("dominant", test_groups=(5, 2, 2)), "even": _task("even")}, cfg=cfg)
    with readme_language("en"):
        en = holdout_limitation(results)
        plain = holdout_limitation(_results({"even": _task("even")}, cfg=cfg))
    with readme_language("ja"):
        ja = holdout_limitation(results)
    assert en.startswith("- **Group hold-out:** a random fifth of the composition groups form the test set; in "
                         "`dominant` the hold-out drew one S5 group of 5 records")
    assert en.endswith("so `dominant` is read from CV only.") and "protocol" not in en
    assert plain == "- **Group hold-out:** a random fifth of the composition groups form the test set."
    assert ja.endswith("`dominant` は CV だけで読む。") and "2.3" not in ja


def test_shared_holdout_limitation_says_the_list_is_not_new_data():
    even = _task("even")
    even.info["split"] = {"test_groups_vs_per_task": {"n_test_groups": 3, "n_dev_under_per_task": 2}}
    results = _results({"even": even})
    with readme_language("en"):
        en = holdout_limitation(results)
    with readme_language("ja"):
        ja = holdout_limitation(results)
    assert en.startswith("- **Shared test list, drawn again:** every task uses one list of test composition groups")
    assert "more than 8% of a task's records" in en and "2 of its 3 test compositions" in en
    assert "but it is not a new independent test. The list separates compositions only" in en
    assert en.endswith("can still sit on both sides (Finding 1).")
    assert ja.startswith("- **共通のテストリスト：**") and "3 件）のうち 2 件" in ja and "新しい独立なテストではない。" in ja
    assert ja.endswith("両側に入ることは変わらない（発見 1）。")


def test_shared_holdout_limitation_counts_the_joint_pairs_on_the_test_side():
    tasks = {task_id: _task(task_id) for task_id in ("ys", "uts_t", "elong_t")}    # test groups 5, 6, 7 in each
    results = _results(tasks)
    with readme_language("en"):
        en = holdout_limitation(results)
    with readme_language("ja"):
        ja = holdout_limitation(results)
    assert "Only 3 (`yield_elongation`) and 3 (`yield_tensile`) compositions have both properties" in en
    assert "組成は 3 件（`yield_elongation`）と 3 件（`yield_tensile`）だけなので" in ja


# ---------------------------------------------------------- scaled reference


def test_scaled_reference_takes_the_ratio_from_the_training_folds_only():
    ratios = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    base = np.array([100.0, 200.0, 300.0, 400.0, 500.0, 600.0])
    dataset = pd.DataFrame({
        "record_id": [f"r{i}" for i in range(8)], "role": ["dev"] * 6 + ["test"] * 2,
        "base_y": [*base, 100.0, 1000.0], "y": [*(ratios * base), 70.0, 600.0],
    })
    folds = pd.DataFrame({"record_id": [f"r{i}" for i in range(6)] * 2, "rep": [0] * 6 + [1] * 6,
                          "fold": [0, 0, 1, 1, 2, 2, 0, 1, 2, 0, 1, 2]})
    out = scaled_reference(dataset, folds, n_reps=2)
    expected = []
    for rep in (0, 1):
        assign = folds.loc[folds["rep"].eq(rep), "fold"].to_numpy()
        for k in range(3):
            train, val = assign != k, assign == k
            ratio = ratios[train].mean()                                       # validation records never enter
            expected.append(np.mean(np.abs(ratios[val] * base[val] - ratio * base[val])))
    assert out["n_folds"] == 6 and out["n_reps"] == 2
    assert out["cv_mae_mean"] == pytest.approx(np.mean(expected))
    assert out["cv_mae_std"] == pytest.approx(np.std(expected, ddof=1))
    assert out["ratio_dev"] == pytest.approx(ratios.mean())                   # the test set uses all dev records
    assert out["test_mae"] == pytest.approx(np.mean([abs(70 - 75), abs(600 - 750)]))
    # a validation record's value moves that fold's error, never the ratio applied to it
    changed = dataset.copy()
    changed.loc[0, "y"] = 1000.0                                               # r0: fold 0 of partition 0
    first = scaled_reference(changed, folds, n_reps=1)
    fold0 = np.mean([abs(1000.0 - ratios[2:].mean() * 100.0), abs(0.6 * 200.0 - ratios[2:].mean() * 200.0)])
    changed_ratios = np.r_[10.0, ratios[1:]]                                   # r0 trains folds 1 and 2
    later = [np.mean(np.abs(ratios[v] * base[v] - changed_ratios[~v].mean() * base[v]))
             for v in (np.arange(6) // 2 == 1, np.arange(6) // 2 == 2)]
    assert first["n_folds"] == 3 and first["cv_mae_mean"] == pytest.approx(np.mean([fold0, *later]))


# ------------------------------------------------------- split diagnostics


def test_split_balance_diagnostics():
    task = _task("e_exp", test_groups=(6, 2, 1, 1))
    b = split_balance(task)
    assert (b["n_dev"], b["n_test"], b["largest"], b["system"]) == (12, 10, 6, "S5")
    assert b["test_share"] == pytest.approx(10 / 22) and b["largest_share"] == pytest.approx(0.6)
    task.info.update(eligibility_summary={"n_eligible": 22}, readiness_reason="ready", target="y",
                     split={"n_eligible_groups": 8, "n_dev_groups": 4, "n_test_groups": 4, "n_folds": 4,
                            "n_unique_partitions": 5})
    task.info["base_rule"] = {"rule": "none"}
    row = task_status_rows(_results({"e_exp": task}))[0]
    assert (row["test_share"], row["largest_share"]) == ("45.5%", "60.0%")
    no_test = _task("hv", test_groups=())
    assert split_balance(no_test)["largest_share"] is None
