"""Retrospective BO simulation: the candidate pool, shared initial designs and no
repeated picks, the random baseline against its analytic expectation, no peeking at values that
were not revealed, deterministic GP, domain-rule and Extra Trees strategies, and the publication
counts. Toy pools only, except the end-to-end run (marked bo and slow), which checks files and
invariants; no value of the real data is fixed."""

import inspect
import math
import shutil

import numpy as np
import pandas as pd
import pytest

from mpeaml import bo_sim
from mpeaml.bo_sim import (
    Oracle,
    analytic_random,
    build_bo_pool,
    init_hit_seeds,
    initial_designs,
    publication_counts,
    publication_summary,
    RULE_STRATEGIES,
    run_simulation,
    summarize_bo,
    top_set,
    trajectory_table,
)

FEATURES = ["f1", "f2", "f3"]
DATASET_COLUMNS = ["record_id", "comp_key", "system_key", "doi", "processing", "role", "y", *FEATURES]


def toy_dataset() -> pd.DataFrame:
    """Eligible records: two processing routes, a repeated composition, a missing feature, a tie."""
    rows = [
        ("r00001", "A:0.5;B:0.5", "A-B", "d1", "CAST", "dev", 100.0, 0.1, 1.0, 5.0),
        ("r00002", "A:0.5;B:0.5", "A-B", "d2", "CAST", "test", 120.0, 0.1, 1.0, 5.0),
        ("r00003", "A:0.5;B:0.5", "A-B", "d2", "CAST", "dev", 200.0, 0.1, 1.0, 5.0),
        ("r00004", "A:0.5;B:0.5", "A-B", "d3", "ANNEAL", "dev", 999.0, 0.1, 1.0, 5.0),   # other route
        ("r00005", "A:0.2;C:0.8", "A-C", "d1", "CAST", "dev", 300.0, 0.4, 2.0, 5.0),
        ("r00006", "B:0.3;C:0.7", "B-C", "d4", "CAST", "test", 300.0, 0.9, 3.0, 5.0),     # tie at the top
        ("r00007", "B:0.9;D:0.1", "B-D", "d4", "CAST", "dev", 50.0, 0.3, np.nan, 5.0),    # feature missing
        ("r00008", "C:0.6;D:0.4", "C-D", "d5", "CAST", "dev", 80.0, 0.6, 4.0, 5.0),
        ("r00009", "A:0.1;D:0.9", "A-D", "d5", "CAST", "dev", 90.0, 0.2, 5.0, 5.0),
    ]
    return pd.DataFrame(rows, columns=DATASET_COLUMNS)


def toy_pool(n: int = 60, d: int = 3, top_pct: float = 10.0, seed: int = 0):
    """Scaled features and a smooth target with a few high values; returns (X, pool table)."""
    rng = np.random.default_rng(seed)
    X = rng.random((n, d))
    y = 300 + 200 * np.sin(3 * X[:, 0]) + 150 * X[:, 1] ** 2 - 80 * X[:, 2] + rng.normal(0, 5, n)
    is_top, _ = top_set(y, top_pct)
    table = pd.DataFrame({"candidate_id": [f"c{i:04d}" for i in range(1, n + 1)], "y_oracle": y, "is_top": is_top})
    return X, table


def simulate(X, y, strategies, **overrides):
    settings = {"n_init": 4, "budget": 9, "n_seeds": 2, "seed": 7, "acq_mc_samples": 32}
    settings.update(overrides)
    oracle = Oracle(y)
    sim = run_simulation(X, oracle, strategies=strategies, features=[f"f{i}" for i in range(X.shape[1])], **settings)
    return sim, oracle


# ------------------------------------------------------------------ pool


def test_pool_merges_filters_excludes_and_orders():
    pool = build_bo_pool(toy_dataset(), FEATURES, {"processing": "CAST"}, top_pct=20.0)
    table = pool.table.set_index("comp_key")
    assert list(pool.table["comp_key"]) == sorted(pool.table["comp_key"])                 # candidate order
    assert list(pool.table["candidate_id"]) == ["c0001", "c0002", "c0003", "c0004", "c0005"]
    assert table.loc["A:0.5;B:0.5", "y_oracle"] == 120.0                                  # median, CAST only
    assert table.loc["A:0.5;B:0.5", "n_records"] == 3
    assert table.loc["A:0.5;B:0.5", "y_sd"] == pytest.approx(np.std([100, 120, 200], ddof=1))
    assert table.loc["A:0.5;B:0.5", "record_ids"] == "r00001;r00002;r00003"
    assert table.loc["A:0.5;B:0.5", "dois"] == "d1;d2"
    assert np.isnan(table.loc["A:0.1;D:0.9", "y_sd"])                                      # one record
    assert pool.n_records == 8 and pool.records_by_role == {"dev": 6, "test": 2}          # test records are used
    assert pool.excluded[["comp_key", "reason", "missing_columns"]].values.tolist() == [
        ["B:0.9;D:0.1", "feature_missing", "f2"]]
    assert pool.features == ["f1", "f2"] and pool.dropped_constant == ["f3"]
    assert pool.X.min(axis=0).tolist() == [0.0, 0.0] and pool.X.max(axis=0).tolist() == [1.0, 1.0]
    assert pool.scaling == {"f1": [0.1, 0.9], "f2": [1.0, 5.0]}
    # K = ceil(20% of 5) = 1, but two candidates tie at the threshold
    assert (pool.top["K"], pool.top["K_actual"], pool.top["threshold"]) == (1, 2, 300.0)
    assert set(pool.table.loc[pool.table["is_top"], "comp_key"]) == {"A:0.2;C:0.8", "B:0.3;C:0.7"}


def test_pool_features_must_agree_within_a_composition():
    data = toy_dataset()
    data.loc[data["record_id"].eq("r00002"), "f1"] = 0.15
    with pytest.raises(AssertionError, match="f1"):
        build_bo_pool(data, FEATURES, {"processing": "CAST"}, top_pct=20.0)


def test_pool_rejects_categorical_features():
    with pytest.raises(TypeError, match="processing"):
        build_bo_pool(toy_dataset(), [*FEATURES, "processing"], {}, top_pct=20.0)


def test_top_set_is_exact_and_keeps_ties():
    is_top, info = top_set(np.arange(200, dtype=float), 5.0)
    assert info["K"] == 10 and is_top.sum() == 10                     # 5% of 200 is 10, not 11
    is_top, info = top_set([1.0, 2.0, 3.0, 3.0, 3.0], 20.0)
    assert (info["K"], info["K_actual"], info["threshold"]) == (1, 3, 3.0)


# ----------------------------------------------------- shared initial designs


def test_no_repeats_and_shared_initial_designs(monkeypatch):
    """Without torch: the random baseline plus two deterministic test strategies."""
    monkeypatch.setitem(bo_sim.SELECTORS, "first", lambda X, chosen, y_obs, remaining, **_: (int(remaining[0]), None))
    monkeypatch.setitem(bo_sim.SELECTORS, "last", lambda X, chosen, y_obs, remaining, **_: (int(remaining[-1]), None))
    X, table = toy_pool(n=25)
    sim, oracle = simulate(X, table["y_oracle"], ["random", "first", "last"], n_init=5, budget=15, n_seeds=4)
    raw = sim.raw
    designs = initial_designs(25, 5, 4, 7)
    for s in range(4):
        runs = raw.loc[raw["seed"].eq(s)]
        for name, run in runs.groupby("strategy"):
            assert run["candidate"].is_unique and len(run) == 15
            assert run["candidate"].iloc[:5].tolist() == designs[s].tolist()
            assert run["phase"].tolist() == ["init"] * 5 + ["search"] * 10
    assert oracle.log == raw["candidate"].tolist()                    # every reveal is a chosen candidate
    assert sim.n_fits == 0


# ------------------------------------------------------ random vs analytic


def test_analytic_random_by_hand():
    a = analytic_random(4, 1, 2)
    assert a == {"n_top_found": 0.5, "found_any": 0.5}
    assert analytic_random(10, 2, 0)["found_any"] == 0.0


def test_random_selection_matches_the_analytic_expectation():
    X, table = toy_pool(n=60, top_pct=10.0)
    assert table["is_top"].sum() == 6
    sim, _ = simulate(X, table["y_oracle"], ["random"], n_init=5, budget=20, n_seeds=3000, seed=11)
    trajectories = trajectory_table(sim.raw, table)
    summary = summarize_bo(trajectories, n_candidates=60, n_top=6, budget=20, report_at=[5, 10], strategies=["random"])
    s = summary["summary"]
    assert s["n"].tolist() == [5, 10, 20]
    assert np.max(np.abs(s["found_any_rate"] - s["random_analytic_found_any"])) <= 0.02
    assert np.max(np.abs(s["n_top_found_mean"] - s["random_analytic_n_top_found"])) <= 0.05


def test_summary_metrics_by_hand():
    y = np.array([1, 2, 3, 4, 5, 6, 7, 8, 100, 90], dtype=float)
    table = pd.DataFrame({"candidate_id": [f"c{i:04d}" for i in range(1, 11)], "y_oracle": y, "is_top": y >= 90})
    picks = {("random", 0): [0, 1, 2, 3], ("random", 1): [9, 8, 1, 2], ("x", 0): [0, 1, 8, 9], ("x", 1): [9, 0, 1, 2]}
    trajectories = trajectory_table(raw_picks(picks, y), table)
    assert trajectories.loc[trajectories["strategy"].eq("x") & trajectories["seed"].eq(0), "n_top_found"].tolist() == [0, 0, 1, 2]
    assert trajectories.loc[trajectories["strategy"].eq("x") & trajectories["seed"].eq(1), "best_so_far"].tolist() == [90] * 4
    out = summarize_bo(trajectories, n_candidates=10, n_top=2, budget=4, report_at=[2, 9], strategies=["random", "x"])
    assert out["points"] == [2, 4]                                     # values above the budget are dropped
    x = next(s for s in out["strategies"] if s["strategy"] == "x")
    r = next(s for s in out["strategies"] if s["strategy"] == "random")
    # target = K * budget / N = 0.8; mean curve of x: 0.5, 0.5, 1.0, 1.5 -> reached at n = 3
    assert x["n_to_match_random"] == 3 and x["saving_pct"] == pytest.approx(25.0)
    assert (x["d_pos"], x["d_zero"], x["d_neg"], x["d_mean"]) == (1, 0, 1, 0.5)
    assert r["d_pos"] is None and x["vs_gp_qlognei"]["d_pos"] is None       # no gp_qlognei among the strategies
    assert out["paired"]["d"].tolist() == [2, -1] and set(out["paired"]["reference"]) == {"random"}
    assert out["init_hit_seeds"] == 1                                        # seed 1 starts on a target


def raw_picks(picks, y):
    """bo_trajectories input from {(strategy, seed): candidates}; the first pick is the initial design."""
    return pd.DataFrame([{"strategy": k[0], "seed": k[1], "step": i + 1, "phase": "init" if i < 1 else "search",
                          "candidate": c, "y": y[c]} for k, cs in picks.items() for i, c in enumerate(cs)])


def test_paired_against_gp_qlognei_by_hand():
    y = np.array([1, 2, 3, 4, 5, 6, 7, 8, 100, 90], dtype=float)
    table = pd.DataFrame({"candidate_id": [f"c{i:04d}" for i in range(1, 11)], "y_oracle": y, "is_top": y >= 90})
    picks = {("random", 0): [0, 1, 2], ("gp_qlognei", 0): [0, 8, 9], ("rule_al", 0): [0, 9, 1],
             ("random", 1): [3, 8, 1], ("gp_qlognei", 1): [3, 1, 2], ("rule_al", 1): [3, 8, 9]}
    out = summarize_bo(trajectory_table(raw_picks(picks, y), table), n_candidates=10, n_top=2, budget=3,
                       report_at=[3], strategies=["random", "gp_qlognei", "rule_al"])
    paired = out["paired"].set_index(["reference", "strategy", "seed"])["d"]
    assert paired[("random", "rule_al", 0)] == 1 and paired[("random", "rule_al", 1)] == 1
    assert paired[("gp_qlognei", "rule_al", 0)] == -1 and paired[("gp_qlognei", "rule_al", 1)] == 2
    assert paired[("gp_qlognei", "random", 1)] == 1 and ("gp_qlognei", "gp_qlognei", 0) not in paired.index
    rule = next(s for s in out["strategies"] if s["strategy"] == "rule_al")
    q = next(s for s in out["strategies"] if s["strategy"] == "gp_qlognei")
    assert rule["vs_gp_qlognei"] == {"d_mean": 0.5, "d_median": 0.5, "d_pos": 1, "d_zero": 0, "d_neg": 1}
    assert q["vs_gp_qlognei"] is None and out["init_hit_seeds"] == 0


def test_init_hit_seeds_needs_shared_initial_designs():
    y = np.array([1, 2, 3, 100], dtype=float)
    table = pd.DataFrame({"candidate_id": [f"c{i:04d}" for i in range(1, 5)], "y_oracle": y, "is_top": y >= 100})
    trajectories = trajectory_table(raw_picks({("random", 0): [3, 0], ("x", 0): [0, 3]}, y), table)
    with pytest.raises(AssertionError, match="share the initial design"):
        init_hit_seeds(trajectories)


# ------------------------------------------------------ domain-rule strategies


def test_rule_strategies_follow_the_rule_and_share_initial_designs():
    """Without torch: after the shared initial design, each rule takes the remaining candidates in
    the order of its key (ties to the smaller index), the same on every run."""
    X, table = toy_pool(n=20)
    x_al = np.array([0.1, 0.3, 0.3, 0.0, 0.2] * 4)                     # ties everywhere
    vec = np.linspace(8.0, 4.0, 20)
    keys = {name: sign * values for (name, (_, sign)), values in zip(RULE_STRATEGIES.items(), (x_al, vec))}
    run = lambda: simulate(X, table["y_oracle"], ["random", *RULE_STRATEGIES], n_init=4, budget=12, n_seeds=3,
                           rule_keys=keys)
    (sim, _), (again, _) = run(), run()
    pd.testing.assert_frame_equal(sim.raw, again.raw)
    designs = initial_designs(20, 4, 3, 7)
    for s in range(3):
        for name in RULE_STRATEGIES:
            picks = sim.raw.loc[sim.raw["seed"].eq(s) & sim.raw["strategy"].eq(name), "candidate"].tolist()
            assert picks[:4] == designs[s].tolist()
            rest = [i for i in range(20) if i not in picks[:4]]
            expected = sorted(rest, key=lambda i: (-keys[name][i], i))[:8]       # largest key first, then index
            assert picks[4:] == expected
    assert sim.n_fits == 0
    with pytest.raises(ValueError, match="no rule key"):
        simulate(X, table["y_oracle"], ["rule_al"])


# ------------------------------------------------------ Extra Trees strategy


def test_et_strategy_refits_extra_trees_and_leaves_the_others_unchanged():
    """Without torch: after the shared initial design, et_mean picks the highest prediction of an Extra
    Trees refitted at each step with random_state = the GP fit seed of the step; adding it changes no
    other strategy."""
    from sklearn.ensemble import ExtraTreesRegressor

    X, table = toy_pool(n=30)
    y = table["y_oracle"].to_numpy()
    params = {"n_estimators": 20, "n_jobs": 1}
    run = lambda: simulate(X, y, ["random", "rule_al", "et_mean"], rule_keys={"rule_al": X[:, 0]}, et_params=params)
    (sim, _), (again, _) = run(), run()
    pd.testing.assert_frame_equal(sim.raw, again.raw)
    alone, _ = simulate(X, y, ["random", "rule_al"], rule_keys={"rule_al": X[:, 0]})
    pd.testing.assert_frame_equal(sim.raw.loc[~sim.raw["strategy"].eq("et_mean")].reset_index(drop=True), alone.raw)
    for s in range(2):
        picks = sim.raw.loc[sim.raw["seed"].eq(s) & sim.raw["strategy"].eq("et_mean"), "candidate"].tolist()
        assert picks[:4] == initial_designs(30, 4, 2, 7)[s].tolist() and len(set(picks)) == 9
        for step in range(4, 9):                                         # replay each pick by hand
            chosen, remaining = picks[:step], np.setdiff1d(np.arange(30), picks[:step])
            model = ExtraTreesRegressor(**params, random_state=7 + 1000 * s + step).fit(X[chosen], y[chosen])
            assert picks[step] == remaining[np.argmax(model.predict(X[remaining]))]
    assert sim.n_fits == 0
    with pytest.raises(ValueError, match="no et_params"):
        simulate(X, y, ["et_mean"])


def test_surrogate_comparison_by_hand():
    y = np.array([1, 2, 3, 4, 5, 6, 7, 8, 100, 90], dtype=float)
    table = pd.DataFrame({"candidate_id": [f"c{i:04d}" for i in range(1, 11)], "y_oracle": y, "is_top": y >= 90})
    picks = {("random", 0): [0, 1, 2], ("gp_mean", 0): [0, 8, 9], ("et_mean", 0): [0, 8, 1],
             ("random", 1): [3, 1, 2], ("gp_mean", 1): [3, 1, 2], ("et_mean", 1): [3, 9, 2],
             ("random", 2): [4, 1, 2], ("gp_mean", 2): [4, 8, 2], ("et_mean", 2): [4, 9, 1]}
    out = summarize_bo(trajectory_table(raw_picks(picks, y), table), n_candidates=10, n_top=2, budget=3,
                       report_at=[3], strategies=["random", "gp_mean", "et_mean"])
    assert out["surrogate_comparison"] == {"mean_diff": 0.0, "et_more": 1, "equal": 1, "gp_mean_more": 1}
    assert summarize_bo(trajectory_table(raw_picks({k: v for k, v in picks.items() if k[0] != "et_mean"}, y), table),
                        n_candidates=10, n_top=2, budget=3, report_at=[3],
                        strategies=["random", "gp_mean"])["surrogate_comparison"] is None


def test_publication_counts_by_hand():
    """Targets c0005-c0008: c0005 and c0006 from publication p1, c0007 from p1 and p2, c0008 from p3."""
    y = np.array([1, 2, 3, 4, 90, 91, 92, 93], dtype=float)
    table = pd.DataFrame({"candidate_id": [f"c{i:04d}" for i in range(1, 9)], "y_oracle": y, "is_top": y >= 90,
                          "dois": ["p1", "p4", np.nan, "p2", "p1", "p1", "p1;p2", "p3"]})
    picks = {("random", 0): [0, 1, 7, 2], ("gp_qlognei", 0): [0, 4, 5, 6],     # p1, then two follow-ups
             ("random", 1): [4, 1, 2, 3], ("gp_qlognei", 1): [4, 7, 6, 1]}     # initial target; p3 then p1;p2
    counts = publication_counts(trajectory_table(raw_picks(picks, y), table), table)
    got = counts.set_index(["strategy", "seed"])[["n_top_found", "publications_found", "followups"]]
    assert got.loc[("random", 0)].tolist() == [1, 1, 0] and got.loc[("gp_qlognei", 0)].tolist() == [3, 2, 2]
    assert got.loc[("random", 1)].tolist() == [1, 1, 0] and got.loc[("gp_qlognei", 1)].tolist() == [3, 3, 1]
    summary = publication_summary(counts, table, ["random", "gp_qlognei"])
    assert (summary["n_target_publications"], summary["n_targets"]) == (3, 4)
    q = summary["strategies"][1]
    assert q["publications_found_mean"] == 2.5 and q["followups_mean"] == 1.5 and q["n_top_found_mean"] == 3.0
    assert q["vs_random"] == {"d_mean": 1.5, "d_pos": 2, "d_zero": 0, "d_neg": 0}
    assert summary["strategies"][0]["vs_random"] is None


# ------------------------------------------------- GP strategies (torch)


@pytest.fixture(scope="module")
def gp_reference():
    X, table = toy_pool(n=30, d=3, seed=3)
    sim, oracle = simulate(X, table["y_oracle"].to_numpy(), ["random", "gp_mean", "gp_qlognei"])
    return {"X": X, "y": table["y_oracle"].to_numpy(), "sim": sim, "oracle": oracle}


@pytest.mark.bo
def test_strategies_never_receive_the_pool_values():
    allowed = {"X", "chosen", "y_obs", "remaining", "rng", "fit_seed", "acq_mc_samples", "rule_key", "et_params", "_"}
    for name, selector in bo_sim.SELECTORS.items():
        params = set(inspect.signature(selector).parameters)
        assert params <= allowed, (name, params - allowed)


@pytest.mark.bo
def test_gp_strategies_do_not_peek(gp_reference):
    """Values of candidates that no run revealed become NaN; only the oracle keeps the rest."""
    ref = gp_reference["sim"].raw
    masked = np.full_like(gp_reference["y"], np.nan)
    revealed = ref["candidate"].unique()
    masked[revealed] = gp_reference["y"][revealed]
    sim, oracle = simulate(gp_reference["X"], masked, ["random", "gp_mean", "gp_qlognei"])
    pd.testing.assert_frame_equal(sim.raw, ref)
    assert oracle.log == ref["candidate"].tolist()
    shared = ref.loc[ref["phase"].eq("init")].groupby("seed")
    for _, part in shared:
        firsts = part.groupby("strategy")["candidate"].apply(list)
        assert all(v == firsts.iloc[0] for v in firsts)
    assert ref.groupby(["strategy", "seed"])["candidate"].apply(lambda c: c.is_unique).all()


@pytest.mark.bo
def test_gp_strategies_are_deterministic(gp_reference):
    sim, _ = simulate(gp_reference["X"], gp_reference["y"], ["random", "gp_mean", "gp_qlognei"])
    pd.testing.assert_frame_equal(sim.raw, gp_reference["sim"].raw)
    pd.testing.assert_frame_equal(sim.hyperparameters, gp_reference["sim"].hyperparameters)
    assert sim.n_fits == gp_reference["sim"].n_fits == 2 * 2 * (9 - 4)


# ------------------------------------------------------------ end to end


@pytest.mark.bo
@pytest.mark.slow
def test_bo_step_end_to_end(tmp_path):
    """prepare hv -> bo -> report in a temporary ROOT with a small bo block: status-only output
    before prepare, then the files, the 05_bo reports, figure 4 and the notebook check."""
    from mpeaml import bo, paths, prepare, report
    from mpeaml import reporting as rp
    from mpeaml.config import resolve_config
    from mpeaml.fetch import raw_path
    from mpeaml.fileio import json_problems, read_csv, read_json

    source = raw_path(resolve_config())
    if not source.is_file():
        pytest.skip("raw data not fetched (python -m mpeaml.fetch)")
    configs = tmp_path / "configs"                       # the notebook check reads the config by name
    configs.mkdir()
    shutil.copyfile(paths.ROOT / "configs" / "default.yaml", configs / "default.yaml")
    fast = (paths.ROOT / "configs" / "fast.yaml").read_text(encoding="utf-8")
    assert "bo: {n_seeds: 3, budget: 20}" in fast
    (configs / "fast.yaml").write_text(fast.replace(
        "bo: {n_seeds: 3, budget: 20}", "bo: {n_seeds: 2, budget: 13, report_at: [12, 30], acq_mc_samples: 32}"),
        encoding="utf-8")
    cfg = resolve_config(configs / "fast.yaml")
    target = tmp_path / cfg["data"]["raw_file"]
    target.parent.mkdir(parents=True)
    shutil.copyfile(source, target)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(paths, "ROOT", tmp_path)
        folder = paths.bo_dir("hv")
        folder.mkdir(parents=True)
        (folder / "bo_pool.csv").write_text("stale\n", encoding="utf-8")
        early = bo.run(cfg, ["hv"])
        assert early["status"] == "not_ready" and sorted(p.name for p in folder.iterdir()) == ["bo.json"]
        assert bo.run(cfg, ["e_exp"])["status"] == "skipped"

        prepare.run(cfg, "csv", ["hv"])
        record = bo.run(cfg, ["hv"])
        saved = read_json(folder / "bo.json")
        assert record["status"] == "completed" and saved == record and json_problems(saved) == []
        assert saved["task_fingerprint"] == read_json(tmp_path / "runs" / "hv" / "task.json")["task_fingerprint"]
        assert saved["n_fits"] == 2 * 2 * (13 - 10) and saved["report_points"] == [12, 13]
        trajectories = read_csv(folder / "bo_trajectories.csv")
        assert len(trajectories) == len(cfg["bo"]["strategies"]) * 2 * 13
        assert set(trajectories["strategy"]) == set(cfg["bo"]["strategies"]) >= set(RULE_STRATEGIES)
        assert saved["rules"] == {"rule_al": {"column": "x_Al", "order": "highest first"},
                                  "rule_low_vec": {"column": "d_vec", "order": "lowest first"}}
        assert 0 <= saved["init_hit_seeds"] <= 2
        assert sum(saved["surrogate_comparison"][k] for k in ("et_more", "equal", "gp_mean_more")) == 2
        assert saved["et_params"]["n_estimators"] == cfg["modeling"]["et_params"]["n_estimators"]
        assert saved["et_params"]["random_state"] == "GP fit seed of each step"
        assert [p["strategy"] for p in saved["publications"]["strategies"]] == cfg["bo"]["strategies"]
        assert trajectories.groupby(["strategy", "seed"])["candidate_id"].apply(lambda c: c.is_unique).all()
        pool = read_csv(folder / "bo_pool.csv")
        assert pool["candidate_id"].is_unique and pool["is_top"].sum() == saved["pool"]["K_actual"]
        assert saved["pool"]["records_by_role"].keys() == {"dev", "test"}

        report.run(cfg, ["hv"])
        text = (tmp_path / "reports" / rp.report_file("05_bo")).read_text(encoding="utf-8")
        assert "Table 1 Strategies" in text and saved["run_id"] in text
        assert "Surrogate (post-hoc)" in text and "Publications (post-hoc)" in text
        assert (tmp_path / "figures" / "readme" / "fig3_selection_simulation.png").is_file()
        assert len(list((tmp_path / "figures" / "05_bo").glob("*.png"))) == 4
        identity = rp.read_bo_identity(tmp_path / "reports" / rp.report_file("summary"))
        assert identity["run_id"] == saved["run_id"] and identity["status"] == "completed"
        _, check = rp.notebook_results("05_bo_retrospective")
        assert check.ok, check.problems()
        assert math.isfinite(saved["analytic_random"]["target_n_top_found"])
