"""Post-hoc additions (2026-12-05): the Reading rule in its order, the scaled reference with the
ratio from the training folds only, and the split balance diagnostics. Toy inputs only."""

import numpy as np
import pandas as pd
import pytest

from mpeaml.config import resolve_config
from mpeaml.posthoc import scaled_reference
from mpeaml.reporting import Results, TaskResult, readme_language, reading, task_status_rows
from mpeaml.reporting import test_balance as split_balance                    # not collected as a test
from mpeaml.reporting.posthoc import (CV_ONLY_ABOVE, MIN_CV_R2, holdout_limitation, indicative_limitation,
                                      reading_text)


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


def _task(task_id, *, usable=True, test_groups=(2, 2, 2), test_mae=50.0, mean_mae=100.0, base_mae=None, cv_r2=0.8,
          rule=None):
    data = _dataset([3, 3, 3, 3], list(test_groups))
    return TaskResult(
        task_id, task_id, "MPa",
        info={"base_rule": {"rule": rule} if rule else None, "evaluation_scope": "internal_holdout",
              "dataset_file": "unused"},
        selection={"floor_control": "Mean", "cv_metrics": {"mae_mean": 60.0, "mae_std": 5.0, "r2_mean": cv_r2},
                   "floor_mae": 100.0, "n_folds": 5, "n_reps": 5},
        evaluation={"status": "evaluated", "usable": usable, "test": {"beats_floor": usable},
                    "layer1": {"test_mae": test_mae, "mean_mae_test": mean_mae, "base_mae_test": base_mae,
                               "floor_mae_test": mean_mae if base_mae is None else base_mae}},
        _tables={"__dataset": data},
    )


def _results(tasks, posthoc=None):
    return Results(cfg=resolve_config(), task_ids=list(tasks), tasks=tasks, quality=None, manifest=None,
                   sql_checks=None, deliverables=None, predictions=None, predictions_file=None, posthoc=posthoc)


# ------------------------------------------------------------------ Reading


def test_reading_rule_order():
    threshold = resolve_config()["report"]["reference_only_below_pct"]
    assert threshold == 20 and CV_ONLY_ABOVE == 0.40 and MIN_CV_R2 == 0.3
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
    assert en == "- **`both` is indicative only:** only +19.0% better than the best simple baseline (mean), CV R² 0.29."
    assert ja == "- **`both` は参考扱い：** 最良のベースライン（平均値）に対する改善が +19.0% にとどまり、CV の R² も 0.29 と低い。"


def test_indicative_limitation_of_several_tasks_spaces_latin_text():
    """Each task gets its own sentence; a sentence that starts with Latin text has a space after は."""
    results = _results({"weak": _task("weak", test_mae=81.0), "low_r2": _task("low_r2", cv_r2=0.29)})
    with readme_language("en"):
        (en,) = indicative_limitation(results)
    with readme_language("ja"):
        (ja,) = indicative_limitation(results)
    assert en == ("- **`weak` and `low_r2` are indicative only:** `weak` only +19.0% better than the best simple "
                  "baseline (mean); `low_r2` CV R² 0.29.")
    assert ja == ("- **`weak`、`low_r2` は参考扱い：** `weak` は最良のベースライン（平均値）に対する改善が +19.0% にとどまる。"
                  "`low_r2` は CV の R² が 0.29 と低い。")


def test_indicative_limitation_shows_property_names():
    """The heading gives the property name with its task id, the reasons the name alone."""
    results = _results({"uts_t": _task("uts_t", test_mae=81.0, cv_r2=0.29), "elong_t": _task("elong_t", cv_r2=0.29)})
    with readme_language("en"):
        (en,) = indicative_limitation(results)
        (one,) = indicative_limitation(_results({"e_exp": _task("e_exp", cv_r2=0.29)}))
    with readme_language("ja"):
        (ja,) = indicative_limitation(results)
    assert en == ("- **Tensile strength (`uts_t`) and elongation (`elong_t`) are indicative only:** tensile strength only "
                  "+19.0% better than the best simple baseline (mean), CV R² 0.29; elongation CV R² 0.29.")
    assert ja == ("- **引張強さ（`uts_t`）と伸び（`elong_t`）は参考扱い：** 引張強さは最良のベースライン（平均値）に対する改善が "
                  "+19.0% にとどまり、CV の R² も 0.29 と低い。伸びは CV の R² が 0.29 と低い。")
    assert one == "- **Young's modulus (`e_exp`) is indicative only:** CV R² 0.29."


def test_holdout_limitation_describes_the_split_without_a_protocol_version():
    """The README limitation on the group hold-out describes the split as drawn; the next protocol version is
    named in docs/audit.md, not in the README (presentation change of 2026-12-13)."""
    results = _results({"dominant": _task("dominant", test_groups=(5, 2, 2)), "even": _task("even")})
    with readme_language("en"):
        en = holdout_limitation(results)
        plain = holdout_limitation(_results({"even": _task("even")}))
    with readme_language("ja"):
        ja = holdout_limitation(results)
    assert en.startswith("- **Group hold-out:** a random fifth of the composition groups form the test set; for "
                         "`dominant` the hold-out drew one S5 group of 5 records")
    assert en.endswith("so `dominant` is read from CV only.") and "protocol" not in en
    assert plain == "- **Group hold-out:** a random fifth of the composition groups form the test set."
    assert ja.endswith("`dominant` は CV の結果だけで評価する。") and "2.3" not in ja


def test_holdout_limitation_shows_the_property_name():
    """The property name stands with its task id at the first mention and alone after it."""
    results = _results({"e_exp": _task("e_exp", test_groups=(5, 2, 2))})
    with readme_language("en"):
        en = holdout_limitation(results)
    with readme_language("ja"):
        ja = holdout_limitation(results)
    assert "test set; for Young's modulus (`e_exp`) the hold-out drew one S5 group of 5 records" in en
    assert en.endswith("so Young's modulus is read from CV only.") and en.count("e_exp") == 1
    assert "テストセットにした。ヤング率（`e_exp`）では 5 件のレコードを持つ S5 の 1 グループが" in ja
    assert ja.endswith("件しか残らなかった。そこで、ヤング率は CV の結果だけで評価する。") and ja.count("e_exp") == 1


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
