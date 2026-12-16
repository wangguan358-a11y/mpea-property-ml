"""Validation groups, test hold-out, repeated group folds and leakage checks.

Every split works on whole groups. Fold assignment is implemented here (not sklearn's
GroupKFold) so that the shuffling is controlled and does not change with the sklearn version.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .tasks import record_number

STRICT_GROUP_KEYS = ("comp_key", "doi")
SCOPES = ("internal_holdout", "time_holdout", "exploratory_cv", "not_ready")
READY_SCOPES = SCOPES[:3]
MIN_GROUPS = 2        # fewer eligible groups: not_ready
MIN_DEV_GROUPS = 3    # fewer development groups after a hold-out: exploratory_cv
FOLD_COLUMNS = ("record_id", "rep", "fold")


class LeakageError(AssertionError):
    """A split invariant does not hold (a program error)."""


# ------------------------------------------------------------ groups


def _missing(value: object) -> bool:
    return value is None or value is pd.NA or (isinstance(value, float) and math.isnan(value))


def make_groups(frame: pd.DataFrame, group_keys: Sequence[str]) -> pd.Series:
    """Group id per row: rows sharing any one key value are in one group, transitively
    (connected components). A missing key value links nothing.

    Groups are numbered 0, 1, ... in the order of their smallest record_id.
    """
    n = len(frame)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = np.argsort(record_number(frame["record_id"]), kind="stable")
    for key in group_keys:
        values = frame[key].tolist()
        first: dict = {}
        for pos in order:
            value = values[pos]
            if _missing(value):
                continue
            if value in first:
                a, b = find(pos), find(first[value])
                if a != b:
                    parent[max(a, b)] = min(a, b)
            else:
                first[value] = pos
    labels: dict[int, int] = {}
    ids = np.empty(n, dtype=np.int64)
    for pos in order:
        ids[pos] = labels.setdefault(find(pos), len(labels))
    return pd.Series(ids, index=frame.index, name="group_id")


def group_summary(group_ids: pd.Series) -> dict:
    """Number of groups and the size and record share of the largest one."""
    sizes = group_ids.value_counts()
    n = int(len(group_ids))
    largest = int(sizes.max()) if n else 0
    return {
        "n_groups": int(len(sizes)),
        "largest_group_records": largest,
        "largest_group_share": largest / n if n else None,
    }


# ----------------------------------------------------------- hold-out


@dataclass(frozen=True)
class Holdout:
    scope: str                     # one of SCOPES
    method: str | None             # random / time / manual / shared; None without a test set
    test_groups: tuple[int, ...]
    reason: str


@dataclass(frozen=True)
class SharedHoldout:
    test_groups: frozenset[int]
    dev_only: frozenset[int]       # groups that could dominate a task's test set
    table: pd.DataFrame            # holdout.csv: one row per group


def shared_holdout(counts: pd.DataFrame, split_cfg: Mapping) -> SharedHoldout:
    """One list of test groups for every task, from the record counts alone (protocol 2.3).

    `counts`: eligible records per group (index: group_id) and task (columns, config order).
    1. A group with more than max_test_group_share * test_size of some task's records stays in development.
    2. The other groups are sorted by the tasks they have (rarest task first), then by their largest share of
       any task's records (descending), then by group_id.
    3. Every run of 1 / test_size consecutive groups gives one test group. In an incomplete last run the draw
       may fall outside the run, so every group has the same chance.
    """
    counts = counts.sort_index()
    counts.index = counts.index.astype("int64").rename("group_id")
    size = round(1 / split_cfg["test_size"])
    share = (counts / counts.sum()).max(axis=1)
    dev_only = share > split_cfg["max_test_group_share"] * split_cfg["test_size"]
    has = counts > 0
    rarest_first = has.sum().sort_values(kind="stable").index
    keys = (~has[rarest_first]).assign(share=-share, tie=counts.index)
    order = keys.loc[~dev_only].sort_values(list(keys.columns), kind="stable").index.to_numpy()
    draws = np.random.default_rng(split_cfg["random_state"]).integers(size, size=math.ceil(len(order) / size))
    test = {int(order[i * size + d]) for i, d in enumerate(draws) if i * size + d < len(order)}
    role = pd.Series("dev", index=counts.index).mask(counts.index.isin(test), "test")
    table = counts.add_prefix("n_").assign(role=role, dev_only=dev_only, largest_share=share)
    return SharedHoldout(frozenset(test), frozenset(int(g) for g in counts.index[dev_only]), table.reset_index())


def _n_test(test_size: float, n_groups: int) -> int:
    """Test groups for a float test_size, as in sklearn: ceil(test_size * n_groups)."""
    return math.ceil(test_size * n_groups)


def _shared_task_holdout(frame: pd.DataFrame, groups: list[int], shared: SharedHoldout, split_cfg: Mapping) -> Holdout:
    """The task's part of the shared list (its eligible groups on the list), or exploratory CV when there is
    no test group, fewer than MIN_DEV_GROUPS development groups remain, the test records outnumber the
    development records or one group holds more than split.max_test_group_share of the test records."""
    test = sorted(set(groups) & shared.test_groups)
    n_dev = len(groups) - len(test)
    fallback = "; group CV on all groups"
    if not test:
        return Holdout("exploratory_cv", None, (), "no group of the shared test list is eligible in this task" + fallback)
    if n_dev < MIN_DEV_GROUPS:
        return Holdout("exploratory_cv", None, (),
                       f"the shared test list leaves {n_dev} development group(s) (< {MIN_DEV_GROUPS})" + fallback)
    in_test = frame["group_id"].isin(test)
    n_test, n_dev_records = int(in_test.sum()), int((~in_test).sum())
    if n_test > n_dev_records:
        return Holdout("exploratory_cv", None, (),
                       f"the shared test list gives {n_test} test records, more than the {n_dev_records} development "
                       "records" + fallback)
    largest = int(frame.loc[in_test].groupby("group_id").size().max())
    limit = split_cfg["max_test_group_share"]
    if largest / n_test > limit:
        return Holdout("exploratory_cv", None, (),
                       f"one group holds {largest} of the {n_test} test records (more than {limit:.0%})" + fallback)
    return Holdout("internal_holdout", "shared", tuple(test), "shared test list")


def holdout_split(frame: pd.DataFrame, split_cfg: Mapping, shared: SharedHoldout | None = None) -> Holdout:
    """Test groups of one task.

    `frame` holds the task's eligible records with record_id and group_id (plus
    split.date_col for a time hold-out). With split.holdout "shared" the test groups are the task's
    groups on the shared list (`shared`, from shared_holdout over every configured task); otherwise
    ("per_task", the rule of protocol 2.2) one draw per task. Manual test_group_ids are checked and
    never replaced by another choice.
    """
    groups = sorted(int(g) for g in frame["group_id"].unique())
    n = len(groups)
    if n < MIN_GROUPS:
        return Holdout("not_ready", None, (), f"{n} eligible group(s); at least {MIN_GROUPS} are needed")

    if split_cfg.get("holdout", "per_task") == "shared":
        if shared is None:
            raise ValueError("split.holdout is 'shared': pass the shared hold-out of every configured task")
        return _shared_task_holdout(frame, groups, shared, split_cfg)

    manual = [int(g) for g in split_cfg["test_group_ids"]]
    if manual:
        absent = sorted(set(manual) - set(groups))
        if absent:
            return Holdout("not_ready", "manual", (), f"split.test_group_ids not eligible in this task: {absent}")
        n_dev = n - len(set(manual))
        if n_dev < MIN_DEV_GROUPS:
            return Holdout(
                "not_ready", "manual", (),
                f"split.test_group_ids leave {n_dev} development group(s); at least {MIN_DEV_GROUPS} are needed",
            )
        return Holdout("internal_holdout", "manual", tuple(sorted(set(manual))), "manual test groups")

    n_test = _n_test(split_cfg["test_size"], n)
    if n - n_test < MIN_DEV_GROUPS:
        return Holdout(
            "exploratory_cv", None, (),
            f"a hold-out would leave {n - n_test} development group(s) (< {MIN_DEV_GROUPS}); group CV on all groups",
        )

    date_col = split_cfg["date_col"]
    if date_col is None:
        ordered = frame.iloc[np.argsort(record_number(frame["record_id"]), kind="stable")]
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=split_cfg["test_size"], random_state=split_cfg["random_state"]
        )
        _, test_idx = next(splitter.split(ordered, groups=ordered["group_id"].to_numpy()))
        test = sorted(int(g) for g in ordered["group_id"].iloc[test_idx].unique())
        if len(test) != n_test:
            raise RuntimeError(f"GroupShuffleSplit gave {len(test)} test groups, expected {n_test}")
        return Holdout("internal_holdout", "random", tuple(test), "random group hold-out")

    year = pd.to_numeric(frame[date_col], errors="raise").groupby(frame["group_id"]).min()
    ranked = pd.DataFrame({"group_id": year.index.astype(int), "year": year.to_numpy(dtype=float)})
    ranked = ranked.sort_values(["year", "group_id"], ascending=[False, True], na_position="last", kind="mergesort")
    test = ranked.head(n_test)
    if test["year"].isna().any():
        return Holdout("not_ready", "time", (), f"{date_col} is missing for groups needed in the test set")
    return Holdout("time_holdout", "time", tuple(sorted(test["group_id"].tolist())), f"latest {date_col} hold-out")


def assign_roles(group_ids: pd.Series, holdout: Holdout) -> pd.Series:
    """'test' for hold-out groups, 'dev' for the rest, missing when the task is not ready."""
    if holdout.scope not in READY_SCOPES:
        return pd.Series(None, index=group_ids.index, dtype=object, name="role")
    test = group_ids.isin(holdout.test_groups)
    return pd.Series(np.where(test, "test", "dev"), index=group_ids.index, dtype=object, name="role")


# -------------------------------------------------------------- folds


def n_folds_for(n_dev_groups: int, max_folds: int) -> int:
    """K = min(max_folds, development groups)."""
    return min(max_folds, n_dev_groups)


def _assign_balanced(order: Sequence, size: Mapping, n_folds: int) -> dict:
    """Group -> fold: groups in `order`, each into the fold with the fewest records so far
    (ties: the lower fold number)."""
    load = np.zeros(n_folds, dtype=np.int64)
    fold_of: dict = {}
    for group in order:
        k = int(np.argmin(load))
        fold_of[group] = k
        load[k] += size[group]
    return fold_of


def balanced_group_folds(groups: Sequence[int] | np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Fold per record: groups in a RandomState(seed) shuffled order, each into the fold that
    has the fewest records so far (ties: the lower fold number)."""
    groups = np.asarray(groups)
    unique, counts = np.unique(groups, return_counts=True)
    if not 1 <= n_folds <= len(unique):
        raise ValueError(f"n_folds must be between 1 and the number of groups ({len(unique)}), got {n_folds}")
    size = dict(zip(unique.tolist(), counts.tolist(), strict=True))
    fold_of = _assign_balanced(np.random.RandomState(seed).permutation(unique).tolist(), size, n_folds)
    return np.array([fold_of[g] for g in groups.tolist()], dtype=np.int64)


def inner_group_folds(groups: Sequence[int] | np.ndarray, max_folds: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Inner (train, validation) folds inside an outer training part.

    Positions are relative to `groups` (the outer training rows). 3+ groups: min(max_folds,
    n_groups) balanced group folds, groups taken by decreasing size (ties: smaller group id),
    each into the fold with the fewest records; 2 groups: leave one group out; fewer than 2:
    [] (that outer fold is not tuned).
    """
    groups = np.asarray(groups)
    unique, counts = np.unique(groups, return_counts=True)
    if len(unique) < 2:
        return []
    n_folds = 2 if len(unique) == 2 else min(max_folds, len(unique))
    order = [g for _, g in sorted(zip((-counts).tolist(), unique.tolist(), strict=True))]
    fold_of = _assign_balanced(order, dict(zip(unique.tolist(), counts.tolist(), strict=True)), n_folds)
    assignment = np.array([fold_of[g] for g in groups.tolist()], dtype=np.int64)
    return [(np.flatnonzero(assignment != k), np.flatnonzero(assignment == k)) for k in range(n_folds)]


def fold_indices(record_ids: Sequence[str], folds: pd.DataFrame, rep: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """(train, validation) positions into `record_ids` for each fold of partition `rep` of
    folds.csv, in fold order. Every record must have exactly one fold in that partition."""
    part = folds.loc[folds["rep"].eq(rep)]
    if part.empty:
        raise ValueError(f"folds.csv has no partition {rep}")
    if part["record_id"].duplicated().any():
        raise ValueError(f"partition {rep}: a record appears more than once")
    fold_of = part.set_index("record_id")["fold"]
    assignment = pd.Series(list(record_ids), dtype=object).map(fold_of)
    if assignment.isna().any() or len(part) != len(assignment):
        raise ValueError(f"partition {rep} does not cover exactly the given records")
    assignment = assignment.to_numpy(dtype=np.int64)
    n_folds = int(assignment.max()) + 1
    if sorted(set(assignment.tolist())) != list(range(n_folds)):
        raise ValueError(f"partition {rep}: fold numbers must be 0..{n_folds - 1} without gaps")
    return [(np.flatnonzero(assignment != k), np.flatnonzero(assignment == k)) for k in range(n_folds)]


def partition_key(groups: np.ndarray, folds: np.ndarray) -> frozenset:
    """A partition as a set of group sets, independent of fold numbers."""
    by_fold: dict[int, set] = {}
    for g, k in zip(groups.tolist(), folds.tolist(), strict=True):
        by_fold.setdefault(k, set()).add(g)
    return frozenset(frozenset(s) for s in by_fold.values())


@dataclass(frozen=True)
class RepeatedFolds:
    assignments: tuple[np.ndarray, ...]   # fold per record for each distinct partition; [0] = main folds
    source_reps: tuple[int, ...]          # r of the seed random_state + r that produced each one
    n_requested: int

    @property
    def n_unique_partitions(self) -> int:
        return len(self.assignments)


def repeated_group_folds(
    groups: Sequence[int] | np.ndarray, n_folds: int, cv_repeats: int, random_state: int
) -> RepeatedFolds:
    """`cv_repeats` balanced group partitions (seed random_state + r for the r-th); later
    partitions equal to an earlier one (same group sets, any fold numbers) are dropped and the
    rest move up. Partition 0 is always kept."""
    groups = np.asarray(groups)
    kept, sources, seen = [], [], set()
    for r in range(cv_repeats):
        folds = balanced_group_folds(groups, n_folds, random_state + r)
        key = partition_key(groups, folds)
        if key in seen:
            continue
        seen.add(key)
        kept.append(folds)
        sources.append(r)
    return RepeatedFolds(tuple(kept), tuple(sources), cv_repeats)


def folds_table(record_ids: Sequence[str], folds: RepeatedFolds) -> pd.DataFrame:
    """folds.csv: record_id, rep, fold for every kept partition (rep-major, record order)."""
    record_ids = list(record_ids)
    parts = [
        pd.DataFrame({"record_id": record_ids, "rep": rep, "fold": assignment})
        for rep, assignment in enumerate(folds.assignments)
    ]
    if not parts:
        return pd.DataFrame({c: pd.Series(dtype="int64" if c != "record_id" else object) for c in FOLD_COLUMNS})
    return pd.concat(parts, ignore_index=True)[list(FOLD_COLUMNS)]


# ---------------------------------------------------------- leakage


def _fail(message: str) -> None:
    raise LeakageError(message)


def split_invariants(dataset: pd.DataFrame, folds: pd.DataFrame) -> dict:
    """The first three checks (re-run by train and evaluate). Raises LeakageError.

    `dataset` needs record_id, group_id, role and cv_fold; `folds` is folds.csv.
    """
    dev = dataset.loc[dataset["role"].eq("dev")]
    test = dataset.loc[dataset["role"].eq("test")]
    shared = sorted(set(dev["group_id"]) & set(test["group_id"]))
    if shared:
        _fail(f"groups in both development and test sets: {shared[:10]}")

    dev_ids = set(dev["record_id"])
    if not set(folds["record_id"]) <= dev_ids:
        _fail("folds.csv contains records that are not development records")
    group_of = dev.set_index("record_id")["group_id"]
    n_reps = int(folds["rep"].nunique())
    for rep, part in folds.groupby("rep", sort=True):
        if part["record_id"].duplicated().any() or set(part["record_id"]) != dev_ids:
            _fail(f"rep {rep}: every development record must appear exactly once")
        folds_per_group = part.assign(group_id=part["record_id"].map(group_of)).groupby("group_id")["fold"].nunique()
        split_groups = folds_per_group.index[folds_per_group > 1].tolist()
        if split_groups:
            _fail(f"rep {rep}: groups in several folds (training and validation overlap): {split_groups[:10]}")

    if n_reps:
        main = folds.loc[folds["rep"].eq(0)].set_index("record_id")["fold"]
        cv_fold = dev.set_index("record_id")["cv_fold"]
        if cv_fold.isna().any() or not (main.reindex(cv_fold.index).astype("int64") == cv_fold.astype("int64")).all():
            _fail("rep 0 of folds.csv differs from cv_fold in dataset.csv")
    elif dataset["cv_fold"].notna().any():
        _fail("cv_fold is set but folds.csv is empty")
    if test["cv_fold"].notna().any():
        _fail("test records must not have a cv_fold")
    return {"n_reps": n_reps, "n_folds": int(folds["fold"].nunique()) if n_reps else 0}


def _row(check: str, method: str, status: str, detail: dict | None = None) -> dict:
    return {"check": check, "method": method, "status": status, "detail": detail}


def same_role_check(dataset: pd.DataFrame, shared_roles: pd.Series | None) -> dict:
    """same_role_in_every_task: with a shared hold-out, a task that has a test set gives each of its groups
    the role of holdout.csv, so a group has one role in every task with a test set. Raises LeakageError."""
    check = "same_role_in_every_task"
    if shared_roles is None:
        return _row(check, "assert", "not_applicable", {"reason": "split.holdout is not shared"})
    if not dataset["role"].eq("test").any():
        return _row(check, "assert", "not_applicable", {"reason": "no test set in this task"})
    roles = dataset[["group_id", "role"]].drop_duplicates()
    if roles["group_id"].duplicated().any():
        _fail("a group has records with different roles in one task")
    listed = roles["group_id"].map(shared_roles)
    differ = roles.loc[listed.isna() | listed.ne(roles["role"]), "group_id"].tolist()
    if differ:
        _fail(f"groups whose role differs from holdout.csv: {differ[:10]}")
    return _row(check, "assert", "passed", {"n_groups": int(len(roles)),
                                             "n_test_groups": int(roles["role"].eq("test").sum())})


def leakage_checks(
    dataset: pd.DataFrame,
    folds: pd.DataFrame,
    group_keys: Sequence[str],
    reference_pairs: pd.DataFrame | None = None,
    record_groups: pd.Series | None = None,
    shared_roles: pd.Series | None = None,
) -> list[dict]:
    """Leakage check table. Asserted rows raise LeakageError; the others report.

    `dataset` needs record_id, group_id, role, cv_fold, doi, system_key and the group keys.
    `reference_pairs` (ys_ht) is checked with `record_groups` (record_id -> group_id of all records).
    `shared_roles` (group_id -> 'dev' / 'test', the role column of holdout.csv) is given with a shared
    hold-out: a task with a test set must give every group the role of the list.
    """
    ready = dataset["role"].notna().any()
    rows = []
    if ready:
        info = split_invariants(dataset, folds)
        rows += [
            _row("dev_test_groups_disjoint", "assert", "passed"),
            _row("train_val_groups_disjoint", "assert", "passed", info),
            _row("rep0_equals_cv_fold", "assert", "passed"),
        ]
    else:
        rows += [_row(c, "assert", "not_applicable") for c in
                 ("dev_test_groups_disjoint", "train_val_groups_disjoint", "rep0_equals_cv_fold")]

    for key in group_keys:
        values = dataset.loc[dataset[key].notna()]
        spread = values.groupby(key)["group_id"].nunique()
        if (spread > 1).any():
            _fail(f"{key} values in several groups: {spread.index[spread > 1].tolist()[:5]}")
    rows.append(_row("key_in_one_group", "assert", "passed", {"group_keys": list(group_keys)}))

    if reference_pairs is None:
        rows.append(_row("reference_same_group", "assert", "not_applicable"))
    else:
        target = reference_pairs["target_record_id"].map(record_groups)
        reference = reference_pairs["reference_record_id"].map(record_groups)
        if target.isna().any() or reference.isna().any() or (target != reference).any():
            _fail("a ys_ht target and its reference record are in different groups")
        rows.append(_row("reference_same_group", "assert", "passed", {"n_pairs": int(len(reference_pairs))}))

    rows.append(same_role_check(dataset, shared_roles))

    dev = dataset.loc[dataset["role"].eq("dev")]
    test = dataset.loc[dataset["role"].eq("test")]
    has_test = len(test) > 0
    doi_shared = test["doi"].isin(set(dev["doi"]))
    system_shared = test["system_key"].isin(set(dev["system_key"]))
    rows.append(_row(
        "shared_doi_dev_test", "report", "reported" if has_test else "not_applicable",
        {"n_test_records": int(doi_shared.sum()), "n_dois": int(test.loc[doi_shared, "doi"].nunique())} if has_test else None,
    ))
    rows.append(_row(
        "shared_system_dev_test", "report", "reported" if has_test else "not_applicable",
        {"n_test_records": int(system_shared.sum())} if has_test else None,
    ))
    rows.append(_row("eda_part_b_dev_only", "plots accept role == 'dev' only", "deferred"))
    return rows
