"""Task selection, duplicate merging, same-input records, base values and eligibility
on small hand-made tables."""

import copy
import math
import shutil
import statistics

import numpy as np
import pandas as pd
import pytest

from mpeaml import paths, prepare
from mpeaml.config import resolve_config
from mpeaml.fetch import raw_path
from mpeaml.fileio import read_csv, sha256_file
from mpeaml.tasks import (
    EXCLUSION_REASONS,
    REFERENCE_PAIR_COLUMNS,
    build_task_records,
    merge_duplicates,
    reference_candidates,
    select_task_records,
)

NAN = math.nan
COLUMNS = (
    "record_id", "comp_key", "composition_valid", "doi", "processing", "test_type", "test_temperature",
    "hv", "ys", "uts", "elongation", "e_exp", "numeric_invalid", "d_e_rom",
)
DEFAULT = {
    "comp_key": "A", "composition_valid": True, "doi": "d1", "processing": "CAST", "test_type": "C",
    "test_temperature": 25.0, "hv": NAN, "ys": NAN, "uts": NAN, "elongation": NAN, "e_exp": NAN,
    "numeric_invalid": None, "d_e_rom": 200.0,
}


@pytest.fixture(scope="module")
def cfg():
    return resolve_config()


def records(*rows):
    """Records r00001, r00002, ... ; each row overrides DEFAULT."""
    return pd.DataFrame(
        [{"record_id": f"r{i:05d}", **DEFAULT, **row} for i, row in enumerate(rows, start=1)],
        columns=list(COLUMNS),
    )


def edited(cfg, **changes):
    """Re-validated copy of cfg with top-level sections replaced or updated."""
    raw = copy.deepcopy(cfg)
    for key, value in changes.items():
        raw[key] = {**raw[key], **value} if isinstance(raw[key], dict) else value
    return resolve_config(raw)


def reasons_of(tr):
    return tr.eligibility.set_index("record_id")["exclusion_reasons"].to_dict()


# ---------------------------------------------------------------- select


def test_select_test_type(cfg):
    recs = records(
        {"test_type": "T", "uts": 500.0}, {"test_type": "C", "uts": 1500.0}, {"test_type": None, "uts": 400.0},
    )
    out = select_task_records(recs, cfg["tasks"]["uts_t"], cfg)
    assert out["selected"].tolist() == [True, False, False]
    assert out["condition_not_selected"].tolist() == [False, True, False]
    assert out["condition_missing"].tolist() == [False, False, True]


def test_room_temperature_is_a_closed_interval(cfg):
    temps = [14.9, 15.0, 25.0, 30.0, 30.1, NAN]
    recs = records(*({"test_temperature": t, "hv": 300.0, "ys": 500.0} for t in temps))
    rt = select_task_records(recs, cfg["tasks"]["hv"], cfg)
    assert rt["selected"].tolist() == [False, True, True, True, False, False]
    assert rt["condition_not_selected"].tolist() == [True, False, False, False, True, False]
    assert rt["condition_missing"].tolist() == [False] * 5 + [True]
    non_rt = select_task_records(recs, cfg["tasks"]["ys_ht"], cfg)
    assert non_rt["selected"].tolist() == [True, False, False, False, True, False]
    assert non_rt["condition_missing"].tolist() == [False] * 5 + [True]


def test_missing_temperature_as_rt_changes_the_selection_only(cfg):
    recs = records({"test_temperature": NAN, "hv": 300.0, "ys": 500.0})
    hv = select_task_records(recs, cfg["tasks"]["hv"], cfg, missing_as_rt=True)
    assert hv["selected"].all() and not hv["condition_missing"].any()
    non_rt = select_task_records(recs, cfg["tasks"]["ys_ht"], cfg, missing_as_rt=True)
    assert non_rt["condition_not_selected"].all() and not non_rt["selected"].any()
    # A temperature input must still be present.
    assert non_rt["condition_missing"].all()
    ys = select_task_records(recs, cfg["tasks"]["ys"], cfg, missing_as_rt=True)
    assert ys["condition_missing"].all() and ys["selected"].all()

    assert reasons_of(build_task_records(recs, "hv", cfg)) == {"r00001": "condition_missing"}
    as_rt = edited(cfg, missing_temperature_as_rt={"hv": True})
    assert build_task_records(recs, "hv", as_rt).summary["n_eligible"] == 1


def test_missing_condition_inputs(cfg):
    recs = records({"ys": 500.0, "test_type": None}, {"ys": 500.0, "test_temperature": NAN}, {"ys": 500.0})
    out = select_task_records(recs, cfg["tasks"]["ys"], cfg)
    assert out["condition_missing"].tolist() == [True, True, False]
    assert out["selected"].all()  # ys selects everything


def test_target_missing_and_invalid(cfg):
    recs = records({"ys": NAN}, {"ys": NAN, "numeric_invalid": "hv;ys"}, {"ys": 0.0}, {"ys": -5.0}, {"ys": 300.0})
    out = select_task_records(recs, cfg["tasks"]["ys"], cfg)
    assert out["target_missing"].tolist() == [True, False, False, False, False]
    assert out["target_invalid"].tolist() == [False, True, True, True, False]


def test_elongation_allows_zero_but_not_negative(cfg):
    recs = records(*({"test_type": "T", "elongation": v} for v in (0.0, -1.0, 12.5)))
    out = select_task_records(recs, cfg["tasks"]["elong_t"], cfg)
    assert out["target_invalid"].tolist() == [False, True, False]


def test_missing_processing_is_excluded_not_other(cfg):
    recs = records({"hv": 300.0, "processing": None}, {"hv": 310.0, "processing": "OTHER"})
    tr = build_task_records(recs, "hv", cfg)
    assert reasons_of(tr) == {"r00001": "processing_missing", "r00002": None}
    assert tr.eligible["processing"].tolist() == ["OTHER"]


def test_every_reason_is_listed_and_counts_overlap(cfg):
    recs = records(
        {"comp_key": None, "composition_valid": False, "processing": None, "test_type": None, "test_temperature": NAN},
        {"ys": 400.0},
    )
    tr = build_task_records(recs, "ys", cfg)
    assert reasons_of(tr)["r00001"] == "target_missing;condition_missing;processing_missing;composition_invalid"
    counts = tr.summary["reasons"]
    assert list(counts) == list(EXCLUSION_REASONS)
    assert sum(counts.values()) == 4 and tr.summary["n_eligible"] == 1


# ----------------------------------------------------------------- merge


def test_merge_rule_and_same_input_multi(cfg):
    recs = records(
        {"doi": "d1", "hv": 300.0},                          # kept
        {"doi": "d1", "hv": 300.0, "test_temperature": 20.0},  # same doi, input key and value: merged
        {"doi": "d2", "hv": 300.0},                          # other reference: kept
        {"doi": "d1", "hv": 320.0},                          # other value: kept
        {"doi": "d1", "hv": 300.0, "processing": "ANNEAL"},  # other input key: kept
    )
    tr = build_task_records(recs, "hv", cfg)
    table = tr.eligibility.set_index("record_id")
    assert tr.summary["n_merged"] == 1
    assert table.loc["r00002", "merged_into"] == "r00001"
    assert not table.loc["r00002", "eligible"] and pd.isna(table.loc["r00002", "exclusion_reasons"])

    eligible = tr.eligible.set_index("record_id")
    assert eligible.index.tolist() == ["r00001", "r00003", "r00004", "r00005"]
    assert eligible["same_input_multi"].tolist() == [True, True, True, False]
    sd = statistics.stdev([300.0, 300.0, 320.0])
    assert eligible.loc[["r00001", "r00003", "r00004"], "ref_within_key_sd"].tolist() == pytest.approx([sd] * 3)
    assert math.isnan(eligible.loc["r00005", "ref_within_key_sd"])


def test_merge_keeps_the_smallest_record_id(cfg):
    recs = records({"hv": 300.0}, {"hv": 300.0}, {"hv": 300.0}).iloc[[2, 0, 1]]
    frame = recs.assign(y=recs["hv"])
    kept, merged_into = merge_duplicates(frame, cfg["tasks"]["hv"])
    assert kept["record_id"].tolist() == ["r00001"]
    assert merged_into.to_dict() == {"r00003": "r00001", "r00002": "r00001"}


def test_condition_inputs_are_part_of_the_merge_key(cfg):
    recs = records({"ys": 500.0, "test_temperature": 25.0}, {"ys": 500.0, "test_temperature": 600.0},
                   {"ys": 500.0, "test_type": "T"})
    tr = build_task_records(recs, "ys", cfg)
    assert tr.summary["n_merged"] == 0
    assert not tr.eligible["same_input_multi"].any()
    assert tr.eligible["ref_within_key_sd"].isna().all()


# ------------------------------------------------------------ base values


REFERENCE_ROWS = (
    {"comp_key": "A", "test_temperature": 25.0, "ys": 1000.0},                      # r1  RT
    {"comp_key": "A", "test_temperature": 20.0, "ys": 1000.0},                      # r2  RT, same value
    {"comp_key": "A", "test_temperature": 600.0, "ys": 700.0},                      # r3  confirmed
    {"comp_key": "B", "test_temperature": 25.0, "ys": 900.0},                       # r4  RT
    {"comp_key": "B", "test_temperature": 25.0, "ys": 950.0},                       # r5  RT, other value
    {"comp_key": "B", "test_temperature": 800.0, "ys": 500.0},                      # r6  pending
    {"comp_key": "C", "doi": "d2", "test_temperature": 25.0, "ys": 800.0},          # r7  other reference
    {"comp_key": "C", "processing": "ANNEAL", "test_temperature": 25.0, "ys": 800.0},  # r8 other processing
    {"comp_key": "C", "test_type": "T", "test_temperature": 25.0, "ys": 800.0},     # r9  other test type
    {"comp_key": "C", "test_temperature": 600.0, "ys": 400.0},                      # r10 missing
    {"comp_key": "D", "test_temperature": 25.0, "ys": 0.0},                         # r11 RT, invalid ys
    {"comp_key": "D", "test_temperature": 30.5, "ys": 600.0},                       # r12 missing (30.5 is not RT)
)


def test_reference_states(cfg):
    tr = build_task_records(records(*REFERENCE_ROWS), "ys_ht", cfg)
    status = tr.eligibility.set_index("record_id")["base_status"].dropna().to_dict()
    assert status == {
        "r00003": "confirmed", "r00006": "reference_pending", "r00010": "reference_missing",
        "r00012": "reference_missing",
    }
    reasons = reasons_of(tr)
    assert reasons["r00006"] == "reference_pending" and reasons["r00010"] == "reference_missing"
    assert reasons["r00001"] == "condition_not_selected"   # RT rows are never ys_ht targets
    assert reasons["r00011"] == "target_invalid;condition_not_selected"

    (row,) = tr.eligible.to_dict("records")
    assert row["record_id"] == "r00003" and row["y"] == 700.0
    assert row["base_y"] == 1000.0 and row["base_source"] == "reference_rt"
    assert row["reference_record_id"] == "r00001" and row["n_reference_candidates"] == 2
    assert tr.base_info["status_counts"]["confirmed"] == 1
    assert tr.base_info["status_counts"]["reference_missing"] == 2


def test_reference_pairs_table(cfg):
    tr = build_task_records(records(*REFERENCE_ROWS), "ys_ht", cfg)
    pairs = tr.reference_pairs
    assert list(pairs.columns) == list(REFERENCE_PAIR_COLUMNS)
    assert pairs[["target_record_id", "reference_record_id"]].values.tolist() == [
        ["r00003", "r00001"], ["r00003", "r00002"], ["r00006", "r00004"], ["r00006", "r00005"],
    ]
    first = pairs.iloc[0]
    assert (first["task_id"], first["target_temperature"], first["reference_temperature"]) == ("ys_ht", 600.0, 25.0)
    assert (first["target_y"], first["reference_y"]) == (700.0, 1000.0)


def test_missing_reference_keys_never_match(cfg):
    recs = records({"processing": None, "test_temperature": 25.0, "ys": 900.0},
                   {"processing": None, "test_temperature": 600.0, "ys": 500.0})
    assert reference_candidates(recs, cfg).empty


def test_by_record_only_picks_from_the_candidate_table(cfg):
    chosen = edited(cfg, reference={"by_record": {
        "r00006": "r00005",   # a candidate of r00006: applied
        "r00003": "r00007",   # not a candidate of r00003: ignored
        "r00001": "r00002",   # r00001 is not a ys_ht record: ignored
    }})
    tr = build_task_records(records(*REFERENCE_ROWS), "ys_ht", chosen)
    eligible = tr.eligible.set_index("record_id")
    assert eligible.loc["r00006", ["base_y", "base_source", "reference_record_id"]].tolist() == [950.0, "by_record", "r00005"]
    assert eligible.loc["r00003", ["base_y", "base_source", "reference_record_id"]].tolist() == [1000.0, "reference_rt", "r00001"]
    by_record = tr.base_info["by_record"]
    assert [e["target_record_id"] for e in by_record["applied"]] == ["r00006"]
    assert sorted(e["target_record_id"] for e in by_record["ignored"]) == ["r00001", "r00003"]
    assert all(e["reason"] for e in by_record["ignored"])


def test_physics_rom_e_base(cfg):
    recs = records(
        {"e_exp": 200.0, "d_e_rom": 210.0},
        {"comp_key": "B", "e_exp": 150.0, "d_e_rom": NAN},
        {"comp_key": "C", "e_exp": NAN, "d_e_rom": NAN},
    )
    tr = build_task_records(recs, "e_exp", cfg)
    assert reasons_of(tr) == {"r00001": None, "r00002": "base_missing", "r00003": "target_missing"}
    (row,) = tr.eligible.to_dict("records")
    assert (row["base_y"], row["base_status"], row["base_source"]) == (210.0, "computed", "physics_rom_e")


def test_tasks_without_base_have_no_base_columns(cfg):
    tr = build_task_records(records({"hv": 300.0}), "hv", cfg)
    assert tr.base_info is None and tr.reference_pairs is None
    assert "base_y" not in tr.eligible.columns and "base_status" not in tr.eligibility.columns


# ------------------------------------------------------------- real data


def _independent_candidates(records, cfg):
    """Reference-value rules (1)-(3), read independently of mpeaml.tasks."""
    low, high = cfg["data"]["rt_range"]
    keys = cfg["reference"]["keys"]
    valid = records["composition_valid"] & (records["ys"] > 0)
    temperature = records["test_temperature"]
    room = temperature.between(low, high)
    targets = records[valid & temperature.notna() & ~room].dropna(subset=keys)
    references = records[valid & room].dropna(subset=keys)
    pairs = targets.merge(references, on=keys, suffixes=("_t", "_c"))
    return set(zip(pairs["record_id_t"], pairs["record_id_c"], strict=True))


def test_real_data_task_invariants(prepared):
    root, cfg = prepared["root"], prepared["cfg"]
    records = read_csv(root / "data/processed/records.csv")
    pairs = read_csv(root / "data/processed/reference_pairs.csv")
    assert set(zip(pairs["target_record_id"], pairs["reference_record_id"], strict=True)) == \
        _independent_candidates(records, cfg)

    by_id = records.set_index("record_id")
    for task_id, info in prepared["tasks"].items():
        task = cfg["tasks"][task_id]
        dataset = read_csv(root / info["dataset_file"])
        table = read_csv(root / info["eligibility_file"])
        assert len(table) == len(records)
        assert set(table.loc[table["eligible"], "record_id"]) == set(dataset["record_id"])
        assert info["eligibility_summary"]["n_eligible"] == len(dataset)
        # Not eligible: either merged into a kept record or at least one reason.
        excluded = table.loc[~table["eligible"]]
        assert (excluded["merged_into"].notna() ^ excluded["exclusion_reasons"].notna()).all()
        kept = set(table.loc[table["merged_into"].isna(), "record_id"])
        assert set(excluded["merged_into"].dropna()) <= kept
        # y is the measured target; nothing is imputed.
        assert np.array_equal(dataset["y"].to_numpy(), by_id.loc[dataset["record_id"], task["target"]].to_numpy())
        assert dataset["y"].notna().all()
        if task["base"] == "reference_rt":
            assert (dataset["base_status"] == "confirmed").all()
            refs = by_id.loc[dataset["reference_record_id"]]
            assert refs["test_temperature"].between(*cfg["data"]["rt_range"]).all()
            assert (refs["comp_key"].to_numpy() == dataset["comp_key"].to_numpy()).all()
        elif task["base"] == "physics_rom_e":
            assert np.array_equal(dataset["base_y"].to_numpy(), by_id.loc[dataset["record_id"], "d_e_rom"].to_numpy())
        else:
            assert "base_y" not in dataset.columns


def test_prepare_cli_task_selection(prepared, tmp_path, monkeypatch):
    cfg = prepared["cfg"]
    (tmp_path / cfg["data"]["raw_file"]).parent.mkdir(parents=True)
    shutil.copyfile(raw_path(cfg), tmp_path / cfg["data"]["raw_file"])
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    monkeypatch.setattr("mpeaml.cli.log_dir", lambda: tmp_path / "logs")
    monkeypatch.delenv("DATABASE_URL", raising=False)

    assert prepare.main(["--tasks", "e_exp"]) == 0
    assert (tmp_path / "runs/e_exp/task.json").is_file() and not (tmp_path / "runs/ys_ht").exists()
    # data/processed/ covers every configured task whatever --tasks selects.
    full = prepared["root"]
    for path in sorted((full / "data/processed").iterdir()):
        if path.name != "data_manifest.json":
            assert sha256_file(tmp_path / "data/processed" / path.name) == sha256_file(path), path.name
    assert sha256_file(tmp_path / "runs/e_exp/dataset.csv") == sha256_file(full / "runs/e_exp/dataset.csv")

    assert prepare.main(["--tasks", "no_such_task"]) == 2
    assert prepare.main(["--source", "postgres", "--tasks", "e_exp"]) == 1   # DATABASE_URL is not set
