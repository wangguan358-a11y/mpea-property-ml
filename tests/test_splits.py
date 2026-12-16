"""Validation groups, hold-out, repeated group folds and leakage checks."""

import json
import math

import numpy as np
import pandas as pd
import pytest

from mpeaml.fileio import check_manifest, read_csv, read_json, sha256_file, task_fingerprint
from mpeaml.splits import (
    LeakageError,
    assign_roles,
    balanced_group_folds,
    folds_table,
    holdout_split,
    leakage_checks,
    make_groups,
    partition_key,
    repeated_group_folds,
    same_role_check,
    shared_holdout,
    split_invariants,
)

SPLIT = {"test_size": 0.2, "random_state": 42, "date_col": None, "test_group_ids": [], "max_folds": 5}
SHARED = {**SPLIT, "holdout": "shared", "max_test_group_share": 0.4}


def ids(n):
    return [f"r{i:05d}" for i in range(1, n + 1)]


def grouped_records(sizes):
    """One row per record; group g has sizes[g] records."""
    groups = [g for g, size in enumerate(sizes) for _ in range(size)]
    return pd.DataFrame({"record_id": ids(len(groups)), "group_id": groups})


def split_cfg(**changes):
    return {**SPLIT, **changes}


# ---------------------------------------------------------------- groups


def test_make_groups_connected_components():
    frame = pd.DataFrame({
        "record_id": ids(6),
        "comp_key": ["A", "B", "B", "C", "D", "A"],
        "doi": ["d1", "d1", "d2", "d2", "d3", "d4"],
    })
    assert make_groups(frame, ["comp_key"]).tolist() == [0, 1, 1, 2, 3, 0]
    # A-d1-B-d2-C is one chain; D only shares nothing.
    assert make_groups(frame, ["comp_key", "doi"]).tolist() == [0, 0, 0, 0, 1, 0]


def test_group_numbers_follow_the_smallest_record_id():
    frame = pd.DataFrame({"record_id": ["r00004", "r00002", "r00003", "r00001"], "comp_key": ["X", "Y", "X", "Z"]},
                         index=[10, 11, 12, 13])
    groups = make_groups(frame, ["comp_key"])
    assert groups.index.tolist() == [10, 11, 12, 13]
    assert groups.tolist() == [2, 1, 2, 0]   # Z (r00001) -> 0, Y (r00002) -> 1, X (r00003) -> 2


def test_missing_key_values_link_nothing():
    frame = pd.DataFrame({"record_id": ids(3), "comp_key": ["A", "B", "C"], "doi": [None, None, "d1"]})
    assert make_groups(frame, ["comp_key", "doi"]).tolist() == [0, 1, 2]


# -------------------------------------------------------------- hold-out


def test_random_holdout_is_group_wise_and_reproducible():
    frame = grouped_records([1, 3, 2, 1, 4, 1, 2, 2, 1, 3, 1, 1, 2, 1, 1, 2, 3, 1, 1, 2])
    holdout = holdout_split(frame, split_cfg())
    assert (holdout.scope, holdout.method) == ("internal_holdout", "random")
    assert len(holdout.test_groups) == math.ceil(0.2 * 20)
    roles = assign_roles(frame["group_id"], holdout)
    assert set(frame.loc[roles == "test", "group_id"]) == set(holdout.test_groups)
    assert not set(frame.loc[roles == "dev", "group_id"]) & set(holdout.test_groups)
    assert holdout_split(frame.iloc[::-1], split_cfg()) == holdout   # row order does not matter
    others = {holdout_split(frame, split_cfg(random_state=s)).test_groups for s in range(5)}
    assert len(others) > 1


@pytest.mark.parametrize("n_groups, scope", [
    (0, "not_ready"), (1, "not_ready"), (2, "exploratory_cv"), (3, "exploratory_cv"), (4, "internal_holdout"),
])
def test_holdout_scope_depends_on_the_remaining_groups(n_groups, scope):
    holdout = holdout_split(grouped_records([2] * n_groups), split_cfg())
    assert holdout.scope == scope
    roles = assign_roles(grouped_records([2] * n_groups)["group_id"], holdout)
    if scope == "exploratory_cv":
        assert holdout.test_groups == () and (roles == "dev").all()
    if scope == "not_ready":
        assert roles.isna().all()


def test_time_holdout_takes_the_latest_first_years():
    frame = grouped_records([1, 2, 1, 1, 2, 1, 1, 1, 1, 1])
    first_year = {0: 2010, 1: 2019, 2: 2015, 3: 2019, 4: 2012, 5: 2018, 6: 2011, 7: 2013, 8: 2014, 9: 2016}
    frame["year"] = frame["group_id"].map(first_year)
    frame.loc[frame.index[1], "year"] = 2005   # a group's year is its smallest year
    holdout = holdout_split(frame, split_cfg(date_col="year"))
    assert (holdout.scope, holdout.method) == ("time_holdout", "time")
    # Group 1 starts in 2005 now; 2019 is group 3 only, then 2018 (group 5).
    assert holdout.test_groups == (3, 5)


def test_time_holdout_breaks_ties_by_group_id():
    frame = grouped_records([1] * 10).assign(year=2019)
    assert holdout_split(frame, split_cfg(date_col="year")).test_groups == (0, 1)


def test_manual_test_groups_are_checked_not_replaced():
    frame = grouped_records([1] * 6)
    ok = holdout_split(frame, split_cfg(test_group_ids=[4, 1]))
    assert (ok.scope, ok.method, ok.test_groups) == ("internal_holdout", "manual", (1, 4))
    unknown = holdout_split(frame, split_cfg(test_group_ids=[1, 99]))
    assert unknown.scope == "not_ready" and "99" in unknown.reason
    too_many = holdout_split(frame, split_cfg(test_group_ids=[0, 1, 2, 3]))
    assert too_many.scope == "not_ready" and too_many.test_groups == ()


# ----------------------------------------------------------------- folds


def test_fold_assignment_rule():
    groups = np.array([5, 5, 5, 7, 9, 9, 2, 2, 2, 2])
    seed = 3
    expected, load = {}, [0, 0, 0]
    for g in np.random.RandomState(seed).permutation(np.unique(groups)).tolist():
        k = min(range(3), key=lambda i: (load[i], i))   # fewest records, then lower fold number
        expected[g] = k
        load[k] += int((groups == g).sum())
    assert balanced_group_folds(groups, 3, seed).tolist() == [expected[g] for g in groups.tolist()]


def test_repeated_folds_keep_groups_together_and_fill_every_fold():
    sizes = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7]
    groups = grouped_records(sizes)["group_id"].to_numpy()
    folds = repeated_group_folds(groups, 5, 4, 42)
    for assignment in folds.assignments:
        per_group = pd.Series(assignment).groupby(groups).nunique()
        assert (per_group == 1).all()
        counts = np.bincount(assignment, minlength=5)
        assert (counts > 0).all() and counts.max() - counts.min() <= max(sizes)
    assert np.array_equal(folds.assignments[0], balanced_group_folds(groups, 5, 42))
    again = repeated_group_folds(groups, 5, 4, 42)
    assert all(np.array_equal(a, b) for a, b in zip(folds.assignments, again.assignments, strict=True))


def test_identical_partitions_are_dropped():
    groups = np.array([0, 0, 1, 2, 2, 2])
    one = repeated_group_folds(groups, 3, 5, 42)       # as many folds as groups: one partition only
    assert one.n_unique_partitions == 1 and one.source_reps == (0,)
    many = repeated_group_folds(groups, 2, 20, 42)     # 3 groups in 2 folds: at most 3 partitions
    keys = [partition_key(groups, a) for a in many.assignments]
    assert len(set(keys)) == len(keys) == many.n_unique_partitions <= 3
    assert many.source_reps[0] == 0 and list(many.source_reps) == sorted(many.source_reps)
    table = folds_table(ids(6), many)
    assert table["rep"].unique().tolist() == list(range(many.n_unique_partitions))


def test_partition_key_ignores_fold_numbers():
    groups = np.array([0, 1, 2, 3])
    assert partition_key(groups, np.array([0, 0, 1, 1])) == partition_key(groups, np.array([1, 1, 0, 0]))
    assert partition_key(groups, np.array([0, 1, 0, 1])) != partition_key(groups, np.array([0, 0, 1, 1]))


# --------------------------------------------------------------- leakage


@pytest.fixture
def split_data():
    """A small task: 12 groups, hold-out, 3 folds x 3 repeats."""
    sizes = [2, 1, 3, 1, 2, 2, 1, 1, 3, 2, 1, 2]
    frame = grouped_records(sizes)
    frame["comp_key"] = frame["group_id"].map(lambda g: f"C{g}")
    frame["doi"] = frame["group_id"].map(lambda g: f"d{g % 4}")
    frame["system_key"] = frame["group_id"].map(lambda g: f"S{g % 3}")
    holdout = holdout_split(frame, split_cfg())
    frame["role"] = assign_roles(frame["group_id"], holdout)
    dev = frame.loc[frame["role"] == "dev"]
    folds = repeated_group_folds(dev["group_id"].to_numpy(), 3, 3, 42)
    frame["cv_fold"] = pd.array([pd.NA] * len(frame), dtype="Int64")
    frame.loc[dev.index, "cv_fold"] = folds.assignments[0]
    return frame, folds_table(dev["record_id"], folds)


def test_leakage_checks_pass_and_report(split_data):
    dataset, folds = split_data
    rows = {r["check"]: r for r in leakage_checks(dataset, folds, ["comp_key"])}
    for check in ("dev_test_groups_disjoint", "train_val_groups_disjoint", "rep0_equals_cv_fold", "key_in_one_group"):
        assert rows[check]["status"] == "passed"
    dev, test = dataset[dataset["role"] == "dev"], dataset[dataset["role"] == "test"]
    shared = test["doi"].isin(set(dev["doi"]))
    assert rows["shared_doi_dev_test"]["detail"] == {
        "n_test_records": int(shared.sum()), "n_dois": int(test.loc[shared, "doi"].nunique()),
    }
    assert rows["shared_system_dev_test"]["detail"]["n_test_records"] == int(test["system_key"].isin(set(dev["system_key"])).sum())
    assert rows["reference_same_group"]["status"] == "not_applicable"
    json.dumps(list(rows.values()))   # JSON-native


def test_group_in_dev_and_test_stops(split_data):
    dataset, folds = split_data
    test_group = dataset.loc[dataset["role"] == "test", "group_id"].iloc[0]
    dev_row = dataset.index[dataset["role"] == "dev"][0]
    dataset.loc[dev_row, "group_id"] = test_group
    with pytest.raises(LeakageError, match="development and test"):
        split_invariants(dataset, folds)


def test_group_in_two_folds_stops(split_data):
    dataset, folds = split_data
    sizes = dataset.loc[dataset["role"] == "dev"].groupby("group_id").size()
    member = dataset.loc[dataset["group_id"] == sizes.index[sizes > 1][0], "record_id"].iloc[0]
    row = folds.index[(folds["rep"] == 1) & (folds["record_id"] == member)][0]
    folds.loc[row, "fold"] = (folds.loc[row, "fold"] + 1) % 3
    with pytest.raises(LeakageError, match="several folds"):
        split_invariants(dataset, folds)


def test_rep0_must_equal_cv_fold(split_data):
    dataset, folds = split_data
    group = dataset.loc[dataset["role"] == "dev", "group_id"].iloc[0]
    rows = dataset["group_id"] == group
    dataset.loc[rows, "cv_fold"] = (dataset.loc[rows, "cv_fold"] + 1) % 3
    with pytest.raises(LeakageError, match="rep 0"):
        split_invariants(dataset, folds)


def test_key_in_two_groups_stops(split_data):
    dataset, folds = split_data
    dataset.loc[dataset.index[0], "comp_key"] = dataset.loc[dataset["group_id"] != dataset["group_id"].iloc[0], "comp_key"].iloc[0]
    with pytest.raises(LeakageError, match="comp_key"):
        leakage_checks(dataset, folds, ["comp_key"])
    # The doi is checked only by the strict grouping, where it must not span groups either.
    with pytest.raises(LeakageError, match="doi"):
        leakage_checks(split_data[0].assign(comp_key=split_data[0]["record_id"]), folds, ["doi"])


def test_reference_pairs_must_share_a_group(split_data):
    dataset, folds = split_data
    groups = dataset.set_index("record_id")["group_id"]
    same = groups[groups == groups.iloc[0]].index[:2].tolist()
    pairs = pd.DataFrame({"target_record_id": [same[1]], "reference_record_id": [same[0]]})
    rows = {r["check"]: r for r in leakage_checks(dataset, folds, ["comp_key"], pairs, groups)}
    assert rows["reference_same_group"]["status"] == "passed"
    other = groups[groups != groups.iloc[0]].index[0]
    with pytest.raises(LeakageError, match="different groups"):
        leakage_checks(dataset, folds, ["comp_key"], pairs.assign(reference_record_id=other), groups)


# ------------------------------------------------------ shared hold-out (2.3)


def toy_counts(n_groups=40, seed=0):
    """Records per group (rows) and task (columns): three tasks of different sizes, counts only."""
    rng = np.random.default_rng(seed)
    counts = pd.DataFrame({
        "big": rng.integers(1, 6, n_groups),
        "mid": rng.integers(0, 4, n_groups) * (rng.random(n_groups) < 0.6),
        "rare": rng.integers(0, 3, n_groups) * (rng.random(n_groups) < 0.3),
    }, index=pd.Index(range(n_groups), name="group_id"))
    return counts


def test_shared_holdout_is_reproducible_and_ignores_row_order():
    counts = toy_counts()
    first = shared_holdout(counts, SHARED)
    assert shared_holdout(counts, SHARED).test_groups == first.test_groups
    assert shared_holdout(counts.sample(frac=1.0, random_state=3), SHARED).test_groups == first.test_groups
    assert shared_holdout(counts, {**SHARED, "random_state": 7}).test_groups != first.test_groups
    table = first.table
    assert list(table.columns) == ["group_id", "n_big", "n_mid", "n_rare", "role", "dev_only", "largest_share"]
    assert table["group_id"].tolist() == sorted(counts.index)
    assert set(table.loc[table["role"].eq("test"), "group_id"]) == first.test_groups


def test_shared_holdout_draws_at_most_one_group_per_run_of_five():
    counts = toy_counts(n_groups=53)
    out = shared_holdout(counts, SHARED)
    has = counts > 0
    rarest = has.sum().sort_values(kind="stable").index
    share = (counts / counts.sum()).max(axis=1)
    keys = (~has[rarest]).assign(share=-share, tie=counts.index)
    eligible = keys.loc[~counts.index.isin(out.dev_only)]
    order = eligible.sort_values(list(keys.columns), kind="stable").index.tolist()
    runs = [order[i:i + 5] for i in range(0, len(order), 5)]
    assert all(len(out.test_groups & set(run)) <= 1 for run in runs)
    assert sum(len(out.test_groups & set(run)) for run in runs[:-1]) == len(runs) - 1   # every full run gives one


def test_groups_above_the_share_limit_stay_in_development():
    counts = toy_counts()
    counts.loc[5, "rare"] = 40                      # one group holds most of the rare task: above 0.4 x 0.2 = 8%
    out = shared_holdout(counts, SHARED)
    assert 5 in out.dev_only and 5 not in out.test_groups
    limit = SHARED["max_test_group_share"] * SHARED["test_size"]
    share = (counts / counts.sum()).max(axis=1)
    assert out.dev_only == frozenset(int(g) for g in share.index[share > limit])
    assert out.table.set_index("group_id").loc[5, "role"] == "dev"


def test_every_group_has_the_same_chance():
    """3,000 seeds on a small example: each group's share of draws is 0.2 ± 0.03, also in the incomplete last run."""
    n = 53                                          # 10 full runs of five and an incomplete run of three
    counts = pd.DataFrame({"big": [1 + i % 3 for i in range(n)], "mid": [1 - i % 2 for i in range(n)],
                           "rare": [int(i % 4 == 0) for i in range(n)]}, index=pd.Index(range(n), name="group_id"))
    assert shared_holdout(counts, SHARED).dev_only == frozenset()             # no group above 8% of a task
    hits = pd.Series(0, index=counts.index)
    for seed in range(3000):
        hits[list(shared_holdout(counts, {**SHARED, "random_state": seed}).test_groups)] += 1
    assert ((hits / 3000 - 0.2).abs() <= 0.03).all()


def _shared_for(frame, test):
    groups = sorted(frame["group_id"].unique())
    counts = pd.DataFrame({"t": frame.groupby("group_id").size()}).reindex(groups, fill_value=0)
    table = counts.add_prefix("n_").assign(role=["test" if g in test else "dev" for g in groups]).reset_index()
    from mpeaml.splits import SharedHoldout
    return SharedHoldout(frozenset(test), frozenset(), table)


def test_shared_task_holdout_takes_the_listed_groups():
    frame = grouped_records([2] * 10)
    out = holdout_split(frame, SHARED, _shared_for(frame, {1, 4, 7, 99}))  # 99: on the list, not in this task
    assert (out.scope, out.method, out.test_groups) == ("internal_holdout", "shared", (1, 4, 7))
    with pytest.raises(ValueError, match="shared"):
        holdout_split(frame, SHARED)                                          # the list must be passed


@pytest.mark.parametrize("sizes, test, why", [
    ([2, 2, 2, 2], set(), "no group of the shared test list"),                  # no test group
    ([2, 2, 2, 2], {0, 1}, "leaves 2 development group(s)"),                   # fewer than 3 development groups
    ([1, 1, 1, 6, 1], {3}, "more than the 4 development records"),              # test records outnumber development
    ([3, 3, 3, 3, 5, 2, 2], {4, 5, 6}, "one group holds 5 of the 9 test records"),   # one group above 40%
])
def test_shared_task_holdout_falls_back_to_exploratory_cv(sizes, test, why):
    frame = grouped_records(sizes)
    out = holdout_split(frame, SHARED, _shared_for(frame, test))
    assert out.scope == "exploratory_cv" and out.test_groups == () and why in out.reason


def test_same_role_check_compares_every_group_with_the_list():
    dataset = pd.DataFrame({"group_id": [0, 0, 1, 2], "role": ["dev", "dev", "test", "dev"]})
    roles = pd.Series({0: "dev", 1: "test", 2: "dev", 3: "test"})
    assert same_role_check(dataset, roles)["status"] == "passed"
    assert same_role_check(dataset, None)["status"] == "not_applicable"
    assert same_role_check(dataset.assign(role="dev"), roles)["status"] == "not_applicable"    # no test set
    with pytest.raises(LeakageError, match="holdout.csv"):
        same_role_check(dataset.assign(role=["dev", "dev", "dev", "test"]), roles)


# ------------------------------------------------------------- real data


def test_real_data_split_invariants(prepared):
    root, cfg = prepared["root"], prepared["cfg"]
    processed = root / "data/processed"
    assert check_manifest(processed / "data_manifest.json") == []
    groups = read_csv(processed / "groups.csv")
    for key, column in (("comp_key", "group_id"), ("doi", "group_id_strict"), ("comp_key", "group_id_strict")):
        assert (groups.groupby(key)[column].nunique() == 1).all()

    for task_id, info in prepared["tasks"].items():
        assert read_json(root / f"runs/{task_id}/task.json") == info   # JSON round trip
        dataset = read_csv(root / info["dataset_file"])
        folds = read_csv(root / info["folds_file"])
        split = info["split"]
        assert info["task_fingerprint"] == task_fingerprint(
            sha256_file(root / info["dataset_file"]), sha256_file(root / info["folds_file"]),
            info["feature_groups"], split,
        )
        assert info["data_manifest"]["sha256"] == sha256_file(processed / "data_manifest.json")
        if not info["modeling_ready"]:
            assert folds.empty and dataset["role"].isna().all()
            continue
        split_invariants(dataset, folds)
        assert sorted(dataset.loc[dataset["role"] == "test", "group_id"].unique()) == split["test_groups"]
        assert sorted(dataset.loc[dataset["role"] == "dev", "group_id"].unique()) == split["dev_groups"]
        assert split["n_folds"] == min(cfg["split"]["max_folds"], split["n_dev_groups"]) >= 2
        assert 1 <= split["n_unique_partitions"] == folds["rep"].nunique() <= cfg["split"]["cv_repeats"]
        keys = [partition_key(part["record_id"].map(dataset.set_index("record_id")["group_id"]).to_numpy(),
                              part["fold"].to_numpy()) for _, part in folds.groupby("rep")]
        assert len(set(keys)) == len(keys)
        assert all(r["status"] != "failed" for r in info["leakage_checks"])
        if cfg["tasks"][task_id]["base"] == "reference_rt":
            check = {r["check"]: r for r in info["leakage_checks"]}["reference_same_group"]
            assert check["status"] == "passed"
