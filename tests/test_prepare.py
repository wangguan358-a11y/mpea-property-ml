"""prepare with the shared test list (protocol 2.3) on the fetched data: one list for every task, whatever
--tasks selects, the same role for a group in every task, and the counts checked against the specification
(appendix F.1 of the merged specification). Counts only: no composition of the list is printed or compared."""

import shutil

import pytest

from mpeaml import paths, prepare
from mpeaml.fetch import raw_path
from mpeaml.fileio import read_csv, read_json, sha256_file

# Appendix F.1: test groups / test records and development groups / records per task under 2.3.
F1 = {"hv": (56, 67, 230, 298), "ys": (75, 192, 313, 842), "uts_t": (19, 47, 79, 241),
      "elong_t": (15, 47, 68, 237), "ys_ht": (17, 64, 66, 221), "e_exp": (10, 14, 40, 95)}


def test_holdout_csv_lists_every_group_once_and_is_in_the_manifest(prepared):
    processed = prepared["root"] / "data/processed"
    table = read_csv(processed / prepare.HOLDOUT_FILE)
    tasks = list(prepared["cfg"]["tasks"])
    assert list(table.columns) == ["group_id", *(f"n_{t}" for t in tasks), "role", "dev_only", "largest_share",
                                   "comp_key"]
    assert table["group_id"].is_unique and table["comp_key"].notna().all()
    assert (table[[f"n_{t}" for t in tasks]].sum(axis=1) > 0).all()
    manifest = read_json(processed / "data_manifest.json")
    assert manifest["files"][prepare.HOLDOUT_FILE]["sha256"] == sha256_file(
        processed / prepare.HOLDOUT_FILE)
    assert (len(table), int(table["role"].eq("test").sum()), int(table["dev_only"].sum())) == (512, 102, 2)
    assert not table.loc[table["dev_only"], "role"].eq("test").any()


def test_counts_match_the_specification(prepared):
    for task_id, info in prepared["tasks"].items():
        split = info["split"]
        assert split["holdout"] == "shared" and split["method"] == "shared"
        got = (split["n_test_groups"], split["n_test_records"], split["n_dev_groups"], split["n_dev_records"])
        assert got == F1[task_id], task_id


def test_a_group_has_one_role_in_every_task(prepared):
    root = prepared["root"]
    listed = read_csv(root / "data/processed" / prepare.HOLDOUT_FILE).set_index("group_id")["role"]
    for task_id, info in prepared["tasks"].items():
        dataset = read_csv(root / info["dataset_file"])
        roles = dataset.groupby("group_id")["role"].agg(set)
        assert (roles.map(len) == 1).all()
        assert (roles.map(lambda r: next(iter(r))) == listed.reindex(roles.index)).all(), task_id
        check = {r["check"]: r for r in info["leakage_checks"]}["same_role_in_every_task"]
        assert check["status"] == "passed"


def test_one_task_gets_the_same_list_as_a_full_run(prepared, tmp_path, monkeypatch):
    cfg = prepared["cfg"]
    target = tmp_path / cfg["data"]["raw_file"]
    target.parent.mkdir(parents=True)
    shutil.copyfile(raw_path(cfg), target)
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    only = prepare.run(cfg, "csv", ["hv"])
    full_table = prepared["root"] / "data/processed" / prepare.HOLDOUT_FILE
    assert sha256_file(tmp_path / "data/processed" / prepare.HOLDOUT_FILE) == sha256_file(full_table)
    assert only["hv"]["split"]["test_groups"] == prepared["tasks"]["hv"]["split"]["test_groups"]
    assert only["hv"]["task_fingerprint"] == prepared["tasks"]["hv"]["task_fingerprint"]


def test_per_task_holdout_writes_no_list(prepared, tmp_path, monkeypatch):
    cfg = {**prepared["cfg"], "split": {**prepared["cfg"]["split"], "holdout": "per_task"}}
    target = tmp_path / cfg["data"]["raw_file"]
    target.parent.mkdir(parents=True)
    shutil.copyfile(raw_path(cfg), target)
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    tasks = prepare.run(cfg, "csv", ["e_exp"])
    assert not (tmp_path / "data/processed" / prepare.HOLDOUT_FILE).exists()
    split = tasks["e_exp"]["split"]
    assert split["method"] == "random" and split["test_groups_vs_per_task"] is None
    check = {r["check"]: r for r in tasks["e_exp"]["leakage_checks"]}["same_role_in_every_task"]
    assert check["status"] == "not_applicable"
    assert (split["n_test_groups"], split["n_test_records"]) == (10, 64)          # the 2.2 split of e_exp


@pytest.mark.parametrize("task_id", ["hv", "e_exp"])
def test_test_groups_of_the_per_task_rule_are_counted(prepared, task_id):
    """F.1, last column: test groups of 2.3 that the 2.2 rule had in development (hv 50, e_exp 7)."""
    counted = prepared["tasks"][task_id]["split"]["test_groups_vs_per_task"]
    assert counted == {"n_test_groups": F1[task_id][0], "n_dev_under_per_task": {"hv": 50, "e_exp": 7}[task_id]}
