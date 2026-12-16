"""Config loading, `extends` merging and validation."""

import copy
import json
from pathlib import Path

import pytest
import yaml

from mpeaml.config import ConfigError, deep_merge, load_config, resolve_config, select_tasks

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
DEFAULT = CONFIGS / "default.yaml"
FAST = CONFIGS / "fast.yaml"
DELETE = object()


@pytest.fixture(scope="module")
def default_cfg():
    return resolve_config(DEFAULT)


def problems(source):
    with pytest.raises(ConfigError) as info:
        resolve_config(source)
    return info.value.errors


def edited(cfg, changes):
    """Deep copy of `cfg` with dotted-path changes applied (DELETE removes a key)."""
    out = copy.deepcopy(cfg)
    for dotted, value in changes.items():
        *parents, last = dotted.split(".")
        node = out
        for key in parents:
            node = node[key]
        if value is DELETE:
            del node[last]
        else:
            node[last] = value
    return out


def write_yaml(path, data):
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def leaves(tree, prefix=""):
    out = {}
    for key, value in tree.items():
        if isinstance(value, dict) and value:
            out.update(leaves(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = value
    return out


# --------------------------------------------------------- shipped configs


def test_default_config_resolves(default_cfg):
    assert default_cfg["config_name"] == "default"
    assert default_cfg["spec_version"] == "2.3"
    assert default_cfg["split"]["holdout"] == "shared" and default_cfg["split"]["max_test_group_share"] == 0.4
    assert default_cfg["report"]["external_spec"] == "2.2"           # EV1 tested the 2.2 model: archived under 2.3
    assert list(default_cfg["tasks"]) == ["hv", "ys", "uts_t", "elong_t", "ys_ht", "e_exp"]
    assert default_cfg["tasks"]["ys_ht"]["base"] == "reference_rt"
    assert default_cfg["tasks"]["e_exp"]["base"] == "physics_rom_e"


def test_resolved_config_is_json_native_and_idempotent(default_cfg):
    assert json.loads(json.dumps(default_cfg, ensure_ascii=False, allow_nan=False)) == default_cfg
    assert resolve_config(default_cfg) == default_cfg


def test_numbers_are_normalized_to_float(default_cfg):
    assert all(type(v) is float for v in default_cfg["data"]["rt_range"])
    cfg = resolve_config(edited(default_cfg, {"modeling.simple_tie_pct": 2}))
    assert type(cfg["modeling"]["simple_tie_pct"]) is float


def test_fast_overrides_only_its_own_leaves(default_cfg):
    fast = resolve_config(FAST)
    assert fast["config_name"] == "fast"
    assert "extends" not in fast
    assert fast["modeling"]["optuna"]["trials"] == 5
    # Siblings of overridden keys come from default.yaml (recursive merge).
    assert fast["modeling"]["optuna"]["seed"] == default_cfg["modeling"]["optuna"]["seed"]
    assert fast["modeling"]["learning_curve"]["repeats"] == default_cfg["modeling"]["learning_curve"]["repeats"]
    assert fast["split"]["test_size"] == default_cfg["split"]["test_size"]

    new, old = leaves(fast), leaves(default_cfg)
    changed = {k for k in new.keys() | old.keys() if new.get(k, DELETE) != old.get(k, DELETE)}
    assert changed == {
        "config_name",
        "split.cv_repeats",
        "modeling.repeats",
        "modeling.optuna.trials",
        "modeling.learning_curve.enabled",
        "modeling.rf_params.n_estimators",
        "modeling.et_params.n_estimators",
        "bo.n_seeds",
        "bo.budget",
        "external.enabled",
    }


# ------------------------------------------------------------- extends


def test_deep_merge_rules():
    base = {"a": {"x": 1, "y": [1, 2]}, "b": 1, "c": {"z": 1}}
    override = {"a": {"y": [3]}, "b": {"new": 1}, "d": 4}
    merged = deep_merge(base, override)
    assert merged == {"a": {"x": 1, "y": [3]}, "b": {"new": 1}, "c": {"z": 1}, "d": 4}
    merged["c"]["z"] = 99
    assert base == {"a": {"x": 1, "y": [1, 2]}, "b": 1, "c": {"z": 1}}


def test_extends_chain_and_list_replacement(tmp_path, default_cfg):
    write_yaml(tmp_path / "base.yaml", {
        "extends": DEFAULT.as_posix(),
        "split": {"max_folds": 4},
        "descriptors": ["d_smix", "d_vec"],
    })
    (tmp_path / "nested").mkdir()
    child = write_yaml(tmp_path / "nested" / "child.yaml", {
        "extends": "../base.yaml",  # relative to the extending file
        "split": {"random_state": 7},
        "descriptors": ["d_tm"],
    })
    cfg = resolve_config(child)
    assert cfg["config_name"] == "child"
    assert cfg["split"]["max_folds"] == 4
    assert cfg["split"]["random_state"] == 7
    assert cfg["split"]["test_size"] == default_cfg["split"]["test_size"]
    assert cfg["descriptors"] == ["d_tm"]  # lists are replaced, not concatenated
    assert "extends" not in load_config(child)


def test_extends_cycle_is_reported(tmp_path):
    write_yaml(tmp_path / "a.yaml", {"extends": "b.yaml"})
    write_yaml(tmp_path / "b.yaml", {"extends": "a.yaml"})
    assert "extends cycle" in problems(tmp_path / "a.yaml")[0]


def test_missing_parent_is_reported(tmp_path):
    child = write_yaml(tmp_path / "child.yaml", {"extends": "absent.yaml"})
    assert "not found" in problems(child)[0]


def test_duplicate_yaml_key_is_rejected(tmp_path):
    path = tmp_path / "dup.yaml"
    path.write_text(
        f"extends: '{DEFAULT.as_posix()}'\nsplit: {{max_folds: 3}}\nsplit: {{max_folds: 4}}\n",
        encoding="utf-8",
    )
    assert "duplicate key" in problems(path)[0]


def test_relative_config_path_falls_back_to_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert resolve_config("configs/fast.yaml")["config_name"] == "fast"
    assert resolve_config()["config_name"] == "default"


# ----------------------------------------------------------- validation


def test_unknown_keys_are_listed_together(tmp_path):
    child = write_yaml(tmp_path / "typo.yaml", {
        "extends": DEFAULT.as_posix(),
        "splits": {"max_folds": 3},
        "modeling": {"optuna": {"trails": 5}},
        "tasks": {"hv": {"taget": "hv"}},
    })
    errors = problems(child)
    assert len(errors) == 3, errors
    assert any(e.startswith("splits: unknown key") and "'split'" in e for e in errors)
    assert any(e.startswith("modeling.optuna.trails: unknown key") and "'trials'" in e for e in errors)
    assert any(e.startswith("tasks.hv.taget: unknown key") for e in errors)


def test_missing_keys_are_reported(default_cfg):
    errors = problems(edited(default_cfg, {"report": DELETE, "modeling.optuna": {"trials": 5}}))
    assert "report: missing key" in errors
    assert "modeling.optuna.seed: missing key" in errors


def test_per_task_holdout_keeps_the_rules_of_2_2(default_cfg):
    """split.holdout: per_task allows a time hold-out, manual test groups and any test_size, as in 2.2."""
    cfg = resolve_config(edited(default_cfg, {"split.holdout": "per_task", "split.date_col": "year",
                                              "split.test_size": 0.3}))
    assert cfg["split"]["date_col"] == "year"
    resolve_config(edited(default_cfg, {"split.holdout": "per_task", "split.test_group_ids": [1, 2]}))


@pytest.mark.parametrize("size", [0.2, 0.25, 0.1, 1 / 3])
def test_shared_holdout_accepts_whole_reciprocals_with_a_float_tolerance(default_cfg, size):
    assert resolve_config(edited(default_cfg, {"split.test_size": size}))["split"]["test_size"] == size


def test_every_problem_is_reported_at_once(default_cfg):
    cfg = edited(default_cfg, {
        "split.test_size": 2.0,
        "split.date_col": "month",
        "tasks.ys_ht.base": "nope",
    })
    with pytest.raises(ConfigError) as info:
        resolve_config(cfg)
    assert len(info.value.errors) == 3
    for where in ("split.test_size", "split.date_col", "tasks.ys_ht.base"):
        assert where in str(info.value)


@pytest.mark.parametrize("changes, where", [
    # vocabularies
    ({"tasks.uts_t.select": {"test_type": "X"}}, "tasks.uts_t.select.test_type"),
    ({"tasks.hv.select": {"test_temperature": "warm"}}, "tasks.hv.select.test_temperature"),
    ({"tasks.hv.select": {"pressure": "high"}}, "tasks.hv.select.pressure"),
    ({"tasks.ys.condition_inputs": ["test_type", "pressure"]}, "tasks.ys.condition_inputs[1]"),
    ({"tasks.hv.target": "microstructure"}, "tasks.hv.target"),
    ({"tasks.ys_ht.base": "reference_room"}, "tasks.ys_ht.base"),
    ({"modeling.modes_with_base": ["direct", "log"]}, "modeling.modes_with_base[1]"),
    ({"modeling.modes_no_base": ["direct", "delta"]}, "modeling.modes_no_base[1]"),
    ({"descriptors": ["d_smix", "d_hmix"]}, "descriptors[1]"),
    ({"elements.categories": ["tm_3d", "tm_4d5d", "sp_metal", "metalloid_nonmetal"]}, "elements.categories"),
    ({"elements.extra": ["nb"]}, "elements.extra[0]"),
    ({"split.group_keys": ["doi"]}, "split.group_keys"),
    ({"split.date_col": "month"}, "split.date_col"),
    ({"reference.keys": ["doi", "processing"]}, "reference.keys"),
    ({"reference.by_record": {"r00123": "123"}}, "reference.by_record.r00123"),
    ({"positive_targets": ["hv", "density_exp"]}, "positive_targets[1]"),
    ({"missing_temperature_as_rt": {"hardness": True}}, "missing_temperature_as_rt.hardness"),
    ({"modeling.monotone_rules.ys": {"processing": -1}}, "modeling.monotone_rules.ys.processing"),
    ({"modeling.monotone_confirmed.hardness": True}, "modeling.monotone_confirmed.hardness"),
    ({"data.column_map.FORMULA": "composition"}, "data.column_map.FORMULA"),
    ({"spec_version": "1.0"}, "spec_version"),
    # base rules
    ({"tasks.hv.base": "reference_rt"}, "tasks.hv.base"),
    ({"tasks.ys.base": "reference_rt"}, "tasks.ys.base"),
    ({"tasks.ys.base": "physics_rom_e"}, "tasks.ys.base"),
    # ranges
    ({"split.test_size": 1.5}, "split.test_size"),
    # shared hold-out (protocol 2.3)
    ({"split.holdout": "per_alloy"}, "split.holdout"),
    ({"split.max_test_group_share": 0}, "split.max_test_group_share"),
    ({"split.max_test_group_share": 1.5}, "split.max_test_group_share"),
    ({"split.date_col": "year"}, "split.date_col"),                       # per_task only
    ({"split.test_group_ids": [1, 2]}, "split.test_group_ids"),           # per_task only
    ({"split.test_size": 0.3}, "split.test_size"),                        # 1 / test_size must be whole
    ({"report.external_spec": "2"}, "report.external_spec"),
    ({"modeling.dev_check.min_effect_pct": 0}, "modeling.dev_check.min_effect_pct"),
    ({"modeling.dev_check.bootstrap": {"n": 10, "seed": 42, "level": 0.95}}, "modeling.dev_check.bootstrap.n"),
    ({"split.test_size": 0}, "split.test_size"),
    ({"split.max_folds": 1}, "split.max_folds"),
    ({"split.cv_repeats": 0}, "split.cv_repeats"),
    ({"split.test_group_ids": [3, 3]}, "split.test_group_ids"),
    ({"split.cv_repeats": 2, "modeling.repeats": 3}, "modeling.repeats"),
    ({"modeling.optuna.trials": 0}, "modeling.optuna.trials"),
    ({"data.rt_range": [30.0, 15.0]}, "data.rt_range"),
    ({"modeling.gp.noise_init": 100.0}, "modeling.gp.noise_init"),
    ({"modeling.gp.bounds.noise": [0.0, 10.0]}, "modeling.gp.bounds.noise[0]"),
    ({"modeling.ridge_alphas.log10_max": -5}, "modeling.ridge_alphas"),
    ({"evaluation.strong_min_flags": 5}, "evaluation.strong_min_flags"),
    ({"modeling.monotone_rules.ys.test_temperature": 2}, "modeling.monotone_rules.ys.test_temperature"),
    ({"modeling.lgbm_fixed.n_jobs": 4}, "modeling.lgbm_fixed.n_jobs"),
    ({"modeling.lgbm_fixed.deterministic": False}, "modeling.lgbm_fixed.deterministic"),
    ({"modeling.rf_params.n_jobs": -1}, "modeling.rf_params.n_jobs"),
    ({"modeling.lgbm_untuned.deterministic": False}, "modeling.lgbm_untuned.deterministic"),
    ({"data.raw_file": "C:/data/MPEA_dataset.csv"}, "data.raw_file"),
    ({"data.raw_file": "../MPEA_dataset.csv"}, "data.raw_file"),
    # types
    ({"spec_version": 2.0}, "spec_version"),
    ({"split.cv_repeats": True}, "split.cv_repeats"),  # bool is not an integer
    ({"split.test_size": "0.2"}, "split.test_size"),
    ({"modeling.optuna.one_se_rule": "yes"}, "modeling.optuna.one_se_rule"),
    ({"tasks": {}}, "tasks"),
    # bo block
    ({"bo.task": "hardness"}, "bo.task"),
    ({"bo.task": "e_exp"}, "bo.task"),                     # has a base rule
    ({"bo.task": "ys"}, "bo.task"),                        # numeric condition input test_temperature
    ({"bo.task": "ys_ht"}, "bo.task"),
    ({"bo.fixed": {}}, "bo.fixed.processing"),
    ({"bo.fixed": {"processing": "MELT"}}, "bo.fixed.processing"),
    ({"bo.fixed": {"processing": "CAST", "test_type": "T"}}, "bo.fixed.test_type"),   # hv has no test_type
    ({"bo.fixed": {"processing": "CAST", "phase_class": "BCC"}}, "bo.fixed.phase_class"),
    ({"bo.feature_version": "all"}, "bo.feature_version"),
    ({"bo.aggregate": "mean"}, "bo.aggregate"),
    ({"bo.top_pct": 0}, "bo.top_pct"),
    ({"bo.top_pct": 100}, "bo.top_pct"),
    ({"bo.n_init": 50}, "bo.n_init"),                      # n_init < budget
    ({"bo.budget": 1}, "bo.budget"),
    ({"bo.n_seeds": 0}, "bo.n_seeds"),
    ({"bo.strategies": ["gp_mean", "gp_qlognei"]}, "bo.strategies"),     # the random baseline is required
    ({"bo.strategies": ["random", "gp_ucb"]}, "bo.strategies[1]"),
    ({"bo.strategies": ["random", "random"]}, "bo.strategies"),
    ({"bo.report_at": [0]}, "bo.report_at[0]"),
    ({"bo.change_log": [{"date": "2026-13-01", "change": "x", "reason": "y", "seen_results": False}]},
     "bo.change_log[0].date"),
    ({"bo.change_log": [{"date": "2026-12-05", "change": "x", "reason": "y"}]}, "bo.change_log[0].seen_results"),
    # external block
    ({"external.protocol": "ev2"}, "external.protocol"),
    ({"external.task": "hardness"}, "external.task"),
    ({"external.task": "ys"}, "external.task"),                # condition inputs, no room-temperature selection
    ({"external.task": "e_exp"}, "external.task"),             # base rule
    ({"external.source.md5": "2A829AE7"}, "external.source.md5"),
    ({"external.source.sha256": "abc"}, "external.source.sha256"),
    ({"external.source.url": "http://ndownloader.figshare.com/files/31504751"}, "external.source.url"),
    ({"external.source.raw_file": "/data/external/x.csv"}, "external.source.raw_file"),
    ({"external.hardness_unit": "MPa"}, "external.hardness_unit"),
    ({"external.assume.processing": "MELT"}, "external.assume.processing"),
    ({"external.assume.test_temperature": 400.0}, "external.assume.test_temperature"),
    ({"external.family_elements": ["Hf", "Xx"]}, "external.family_elements[1]"),
    ({"external.family_elements": []}, "external.family_elements"),
    ({"external.columns.elements": {"Hf": "Hf"}}, "external.columns.elements"),   # not the family_elements
    ({"external.columns.hardness": "Hf", "external.columns.elements": {
        el: el for el in ("Hf", "Mo", "Nb", "Re", "Ru", "Ta", "Ti", "W", "Zr")}}, "external.columns"),
    ({"external.match_tol": 1.5}, "external.match_tol"),
    ({"external.min_group": 1}, "external.min_group"),
    ({"external.min_effect_pct": 120.0}, "external.min_effect_pct"),
    ({"external.bootstrap": {"n": 10, "seed": 42, "level": 0.95}}, "external.bootstrap.n"),
    ({"external.bootstrap": {"n": 2000, "seed": 42, "level": 1.0}}, "external.bootstrap.level"),
    ({"external.change_log": [{"date": "2026-12-32", "change": "x", "reason": "y", "seen_results": False}]},
     "external.change_log[0].date"),
])
def test_invalid_values_are_reported(default_cfg, changes, where):
    errors = problems(edited(default_cfg, changes))
    assert any(e.startswith(f"{where}:") for e in errors), errors


def test_undotted_exponent_gets_a_hint(tmp_path):
    child = tmp_path / "exp.yaml"
    child.write_text(f"extends: '{DEFAULT.as_posix()}'\nmodeling: {{gp: {{noise_init: 1e-3}}}}\n", encoding="utf-8")
    (error,) = problems(child)
    assert error.startswith("modeling.gp.noise_init:") and "1.0e-3" in error


def test_config_name_is_reserved_in_files(tmp_path):
    child = write_yaml(tmp_path / "named.yaml", {"extends": DEFAULT.as_posix(), "config_name": "x"})
    assert problems(child) == ["config_name: reserved (taken from the file name)"]


# -------------------------------------------------------------- tasks


def test_select_tasks(default_cfg):
    assert select_tasks(default_cfg) == list(default_cfg["tasks"])
    assert select_tasks(default_cfg, ["e_exp", "hv"]) == ["hv", "e_exp"]  # config order
    assert select_tasks(default_cfg, ["e_exp,hv"]) == ["hv", "e_exp"]
    with pytest.raises(ConfigError, match="unknown task 'hardness'"):
        select_tasks(default_cfg, ["hardness"])


# ------------------------------------------------------------------ bo


def test_bo_block_of_the_shipped_configs(default_cfg):
    bo = default_cfg["bo"]
    assert bo["task"] == "hv" and bo["fixed"] == {"processing": "CAST"} and bo["strategies"][0] == "random"
    assert bo["strategies"] == ["random", "gp_mean", "gp_qlognei", "rule_al", "rule_low_vec", "et_mean"]
    assert bo["n_init"] < bo["budget"]
    # the logged changes: the post-hoc domain-rule strategies, then the Extra Trees surrogate, both added with the
    # results already seen
    assert [(c["date"], c["seen_results"]) for c in bo["change_log"]] == [("2026-12-05", True)] * 2
    assert "rule_al" in bo["change_log"][0]["change"] and "rule_low_vec" in bo["change_log"][0]["change"]
    assert "et_mean" in bo["change_log"][1]["change"]
    fast = resolve_config(FAST)["bo"]
    assert (fast["n_seeds"], fast["budget"]) == (3, 20) and fast["report_at"] == bo["report_at"]


def test_external_block_of_the_shipped_configs(default_cfg):
    ext = default_cfg["external"]
    assert ext["enabled"] and ext["protocol"] == "ev1" and ext["task"] == "hv"
    assert ext["source"]["md5"] == "2a829ae75f620735b874b73fe69bf4d5" and ext["source"]["raw_file"].startswith("data/")
    assert ext["assume"] == {"processing": "CAST", "test_temperature": 25.0} and ext["hardness_unit"] == "GPa"
    assert ext["family_elements"] == ["Hf", "Mo", "Nb", "Re", "Ru", "Ta", "Ti", "W", "Zr"]
    assert (ext["match_tol"], ext["min_primary"], ext["min_group"], ext["min_effect_pct"]) == (0.005, 20, 10, 20.0)
    assert ext["min_effect_pct"] == default_cfg["report"]["reference_only_below_pct"]
    assert ext["bootstrap"] == {"n": 2000, "seed": 42, "level": 0.95}
    assert not resolve_config(FAST)["external"]["enabled"]


def test_bo_change_log_dates_are_normalized(tmp_path, default_cfg):
    child = tmp_path / "logged.yaml"
    child.write_text(
        f"extends: '{DEFAULT.as_posix()}'\n"
        "bo: {change_log: [{date: 2026-12-05, change: 'n_seeds 30->20', reason: 'time', seen_results: false}]}\n",
        encoding="utf-8",
    )
    cfg = resolve_config(child)
    assert cfg["bo"]["change_log"] == [{"date": "2026-12-05", "change": "n_seeds 30->20", "reason": "time",
                                        "seen_results": False}]
    assert resolve_config(cfg) == cfg                     # JSON-native and idempotent
