"""Schemes, pipelines, target modes, tuning and selection rules.

Small synthetic data only; no numbers from the real data are fixed here.
"""

import copy
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, StandardScaler

from mpeaml.config import resolve_config
from mpeaml.diagnostics import monotone_check
from mpeaml.fileio import read_joblib, write_joblib
from mpeaml.models import (
    MODEL_NAMES,
    SCHEME_KEYS,
    build_pipeline,
    check_scheme,
    fit_predict,
    from_target,
    full_params,
    make_scheme,
    monotone_mapping,
    monotone_vector,
    nonstandard_components,
    oof_predict,
    output_sources,
    predict_saved,
    regression_metrics,
    to_target,
    with_params,
)
from mpeaml.selection import LABELS, apply_rules, complexity_key
from mpeaml.splits import inner_group_folds
from mpeaml.tuning import (
    LGBM_TUNING_FIXED,
    TUNED_PARAMS,
    one_se_choice,
    relative_position,
    ridge_alphas,
    search_space,
    tune,
)

ELEMENTS = ("Al", "Co", "Cr", "Fe", "Ni", "Ti", "Nb", "W")
MODELS = ("LinearRegression", "Ridge", "GP", "RF", "ExtraTrees", "LightGBM")


@pytest.fixture(scope="module")
def cfg():
    """Default config with small models so that the tests run quickly."""
    base = resolve_config()
    raw = copy.deepcopy({k: v for k, v in base.items() if k != "config_name"})
    raw["modeling"]["rf_params"] = {"n_estimators": 15}
    raw["modeling"]["et_params"] = {"n_estimators": 15}
    raw["modeling"]["lgbm_untuned"] = {**raw["modeling"]["lgbm_untuned"], "n_estimators": 30}
    raw["modeling"]["gp"] = {**raw["modeling"]["gp"], "n_restarts_optimizer": 0}
    raw["modeling"]["optuna"] = {**raw["modeling"]["optuna"], "trials": 4}
    raw["modeling"]["ridge_alphas"] = {"log10_min": -2.0, "log10_max": 2.0, "num": 5}
    return resolve_config({**raw, "config_name": "test"})


def synthetic(n_groups=24, per_group=3, seed=0):
    """Records of n_groups compositions (per_group records each, different conditions).

    W is used by one group only and Nb by two, so the rare-column rule has work to do.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        elements = list(rng.choice(ELEMENTS[:6], size=4, replace=False))
        if g == 0:
            elements[0] = "W"
        if g in (1, 2):
            elements[0] = "Nb"
        amounts = rng.uniform(0.5, 2.0, size=4)
        fractions = dict(zip(elements, amounts / amounts.sum(), strict=True))
        for _ in range(per_group):
            row = {f"x_{el}": float(fractions.get(el, 0.0)) for el in ELEMENTS}
            row["xcat_light"] = row["x_Al"] + row["x_Ti"]
            row["d_vec"] = float(3 * row["x_Al"] + 9 * row["x_Co"] + 6 * row["x_Cr"] + 8 * row["x_Fe"] + 10 * row["x_Ni"])
            row["processing"] = str(rng.choice(["CAST", "WROUGHT", "POWDER"]))
            row["test_temperature"] = float(rng.uniform(20, 800))
            row["base_y"] = float(200 + 150 * row["x_Ni"] + rng.normal(0, 5))
            row["group_id"] = g
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame.loc[5, "d_vec"] = np.nan                     # descriptors may be missing
    y = (300 + 400 * frame["x_Co"] - 200 * frame["x_Al"] + 40 * frame["processing"].eq("CAST")
         - 0.1 * frame["test_temperature"] + 0.5 * frame["base_y"] + rng.normal(0, 10, len(frame)))
    columns = [*(f"x_{el}" for el in ELEMENTS), "xcat_light", "d_vec", "processing", "test_temperature", "base_y"]
    return frame[columns], y.to_numpy(), frame["base_y"].to_numpy(), frame["group_id"].to_numpy(), columns


@pytest.fixture(scope="module")
def data():
    return synthetic()


def scheme_for(model, cfg, columns, mode="direct", version="original", monotone=None, params=None):
    if model in ("Mean", "Base"):
        return make_scheme(model, "none", "none", {}, [], [], 2, 42)
    return make_scheme(model, mode, version, params or full_params(model, cfg["modeling"], 42), columns,
                       ["processing", "test_type"], 2, 42, monotone)


def group_folds(groups, k=3):
    unique = np.unique(groups)
    fold_of = {g: i % k for i, g in enumerate(unique)}
    assignment = np.array([fold_of[g] for g in groups])
    return [(np.flatnonzero(assignment != f), np.flatnonzero(assignment == f)) for f in range(k)]


# ------------------------------------------------------------- targets


@pytest.mark.parametrize("mode", ["direct", "delta", "ratio"])
def test_to_target_from_target_round_trip(mode):
    rng = np.random.default_rng(1)
    y, base = rng.uniform(10, 900, 50), rng.uniform(10, 900, 50)
    t = to_target(y, base, mode)
    assert np.allclose(from_target(t, base, mode), y, rtol=1e-12, atol=0)
    expected = {"direct": y, "delta": y - base, "ratio": np.log(y / base)}[mode]
    assert np.allclose(t, expected)


def test_target_modes_need_base_and_positive_values():
    y = np.array([1.0, 2.0])
    assert np.array_equal(to_target(y, None, "direct"), y)
    for mode in ("delta", "ratio"):
        with pytest.raises(ValueError, match="needs base"):
            to_target(y, None, mode)
        with pytest.raises(ValueError, match="needs base"):
            from_target(y, None, mode)
    with pytest.raises(ValueError, match="positive"):
        to_target(np.array([1.0, -2.0]), np.array([1.0, 1.0]), "ratio")
    with pytest.raises(ValueError, match="positive"):
        to_target(np.array([1.0, 2.0]), np.array([0.0, 1.0]), "ratio")


def test_regression_metrics_r2_undefined_for_tiny_or_constant_folds():
    assert regression_metrics([3.0], [2.0])["r2"] is None
    assert regression_metrics([3.0, 3.0, 3.0], [2.0, 3.0, 4.0])["r2"] is None
    m = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 4.0])
    assert m["mae"] == pytest.approx(1 / 3) and m["rmse"] == pytest.approx(np.sqrt(1 / 3)) and m["r2"] == pytest.approx(0.5)


# ------------------------------------------------------- params, schemes


@pytest.mark.parametrize("model", MODELS)
def test_full_params_are_complete_json_native_and_single_threaded(model, cfg):
    params = full_params(model, cfg["modeling"], 7)
    assert json.loads(json.dumps(params, allow_nan=False)) == params
    assert model == "LinearRegression" or params["random_state"] == 7
    if "n_jobs" in params:
        assert params["n_jobs"] == 1
    if model == "LightGBM":
        assert params["deterministic"] is True and params["force_row_wise"] is True
        assert params["min_child_samples"] == cfg["modeling"]["lgbm_untuned"]["min_child_samples"]
    if model == "GP":
        assert params["ard"] is False and params["normalize_y"] is True
        assert params["bounds"]["noise"] == list(cfg["modeling"]["gp"]["bounds"]["noise"])
    assert check_scheme(scheme_for(model, cfg, ["x_Al", "processing"])) == []
    if model != "LinearRegression":                       # the scheme's random_state must win
        with pytest.raises(ValueError, match="random_state"):
            scheme_for(model, cfg, ["x_Al", "processing"], params=params)


def test_check_scheme_lists_problems(cfg, data):
    columns = data[4]
    groups_by_version = {"original": columns}
    good = scheme_for("RF", cfg, columns)
    assert sorted(good) == sorted(SCHEME_KEYS)
    assert check_scheme(good, groups_by_version, has_base=True) == []
    assert any("feature_groups" in p for p in check_scheme(good, {"original": columns[:-1]}, has_base=True))
    assert any("direct only" in p for p in check_scheme({**good, "mode": "delta"}, groups_by_version, has_base=False))
    assert any("'none'" in p for p in check_scheme({**scheme_for("Mean", cfg, []), "mode": "direct"}))
    assert any("LightGBM only" in p for p in check_scheme({**good, "monotone": {"test_temperature": -1}}))
    incomplete = {**good, "params": {k: v for k, v in good["params"].items() if k != "max_depth"}}
    assert any("complete" in p for p in check_scheme(incomplete))
    assert any("not JSON-native" in p for p in check_scheme({**good, "params": {**good["params"], "max_features": np.float64(1.0)}}))
    assert any("categorical" in p for p in check_scheme({**good, "categorical": []}))
    assert MODEL_NAMES[:2] == ("Mean", "Base")


def test_with_params_only_replaces_known_parameters(cfg, data):
    scheme = scheme_for("Ridge", cfg, data[4])
    tuned = with_params(scheme, {"alpha": 3.16})
    assert tuned["params"]["alpha"] == 3.16 and scheme["params"]["alpha"] == 1.0
    with pytest.raises(ValueError, match="unknown"):
        with_params(scheme, {"not_a_param": 1})


# ------------------------------------------------------------ pipeline


def test_rare_columns_are_counted_by_groups_of_the_training_fold(cfg):
    X = pd.DataFrame({
        "x_A": [0.5] * 5 + [0.0] * 5,          # 5 records, one group -> dropped
        "x_B": [0.2, 0.0, 0.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0],   # 2 records, two groups -> kept
        "x_C": [0.0] * 10,                     # unused -> dropped
        "processing": ["CAST"] * 10,
        "test_temperature": np.arange(10.0),
    })
    groups = np.array([0, 0, 0, 0, 0, 1, 2, 3, 4, 5])
    scheme = scheme_for("RF", cfg, list(X.columns))
    _, info = build_pipeline(scheme, X, groups)
    assert info["kept_columns"] == ["x_B", "processing", "test_temperature"]
    assert info["dropped_columns"] == ["x_A", "x_C"]
    # Only the rows given count: without group 1 the column x_B is used by one group.
    _, info = build_pipeline(scheme, X.drop(index=5), np.delete(groups, 5))
    assert "x_B" in info["dropped_columns"]


def test_preprocessing_depends_on_the_model(cfg, data):
    X, y, base, groups, columns = data
    for model in MODELS:
        pipeline, _ = build_pipeline(scheme_for(model, cfg, columns), X, groups)
        prep = pipeline.named_steps["prep"]
        steps = {name: transformer for name, transformer, _ in prep.transformers}
        scaled = model in ("LinearRegression", "Ridge", "GP")
        assert isinstance(steps["comp"], MinMaxScaler) if scaled else steps["comp"] == "passthrough"
        cont = steps["cont"]
        assert (isinstance(cont.named_steps["scale"], StandardScaler)) if scaled else not hasattr(cont, "named_steps")
        assert steps["cat"].named_steps["onehot"].handle_unknown == "ignore"


@pytest.mark.parametrize("model", [*MODELS, "Mean"])
def test_pipelines_use_standard_classes_only(model, cfg, data):
    X, y, base, groups, columns = data
    monotone = {"test_temperature": -1} if model == "LightGBM" else None
    scheme = scheme_for(model, cfg, columns, monotone=monotone)
    res = fit_predict(scheme, X, y, base, groups, X.iloc[:5], base[:5], keep_pipeline=True)
    assert nonstandard_components(res["pipeline"]) == []
    assert np.isfinite(res["pred"]).all()


def test_nonstandard_components_are_found(cfg, data):
    X, y, base, groups, columns = data
    res = fit_predict(scheme_for("Ridge", cfg, columns), X, y, base, groups, X, base, keep_pipeline=True)
    pipeline = res["pipeline"]
    pipeline.named_steps["prep"].transformers_[0] = ("comp", FunctionTransformer(np.log1p), ["x_Al"])
    problems = nonstandard_components(pipeline)
    assert any("FunctionTransformer with a function" in p for p in problems)

    class Custom:
        def get_params(self, deep=True):
            return {}

    assert any("not a scikit-learn or LightGBM class" in p for p in nonstandard_components(Custom()))
    assert any("callable" in p for p in nonstandard_components(ColumnTransformer([("f", "passthrough", ["a"])]).set_params(n_jobs=lambda: 1)))


@pytest.mark.parametrize("model", ["Ridge", "GP", "RF", "ExtraTrees", "LightGBM"])
def test_oof_predict_is_deterministic(model, cfg, data):
    X, y, base, groups, columns = data
    scheme = scheme_for(model, cfg, columns, mode="delta")
    folds = group_folds(groups)
    first = oof_predict(scheme, X, y, base, groups, folds, extras=True)
    second = oof_predict(json.loads(json.dumps(scheme)), X, y, base, groups, folds, extras=True)
    assert np.array_equal(first["oof"], second["oof"])
    assert first["fold_mae"] == second["fold_mae"]
    assert not np.isnan(first["oof"]).any()
    for fold in first["fold_info"]:
        assert "x_W" in fold["dropped_columns"]             # one group only: never learned


def test_oof_predict_needs_a_partition(cfg, data):
    X, y, base, groups, columns = data
    folds = group_folds(groups)
    with pytest.raises(ValueError, match="exactly once"):
        oof_predict(scheme_for("RF", cfg, columns), X, y, base, groups, folds[:2])


def test_base_values_are_required_only_for_delta_ratio_and_base(cfg, data):
    X, y, base, groups, columns = data
    no_base = [c for c in columns if c != "base_y"]
    fit_predict(scheme_for("RF", cfg, no_base), X, y, None, groups, X.iloc[:3], None)
    fit_predict(scheme_for("Mean", cfg, []), X, y, None, groups, X.iloc[:3], None)
    with pytest.raises(ValueError, match="needs base"):
        fit_predict(scheme_for("RF", cfg, no_base, mode="delta"), X, y, None, groups, X.iloc[:3], None)
    with pytest.raises(ValueError, match="needs base"):
        fit_predict(scheme_for("Base", cfg, []), X, y, None, groups, X.iloc[:3], None)


def test_controls_predict_the_training_mean_and_the_base_value(cfg, data):
    X, y, base, groups, _ = data
    train, val = np.arange(0, 40), np.arange(40, len(y))
    mean = fit_predict(scheme_for("Mean", cfg, []), X.iloc[train], y[train], None, groups[train], X.iloc[val])
    assert np.allclose(mean["pred"], y[train].mean())
    baseline = fit_predict(scheme_for("Base", cfg, []), X.iloc[train], y[train], base[train], groups[train],
                           X.iloc[val], base[val])
    assert np.array_equal(baseline["pred"], base[val])


@pytest.mark.parametrize("model, mode", [("Mean", "none"), ("Ridge", "ratio"), ("GP", "delta"), ("RF", "direct"),
                                         ("ExtraTrees", "delta"), ("LightGBM", "ratio")])
def test_saved_and_loaded_pipelines_predict_the_same(model, mode, cfg, data, tmp_path):
    X, y, base, groups, columns = data
    scheme = scheme_for(model, cfg, columns, mode=mode)
    res = fit_predict(scheme, X, y, base, groups, X, base, keep_pipeline=True)
    path = write_joblib({"scheme": scheme, "pipeline": res["pipeline"]}, tmp_path / "model.joblib")
    loaded = read_joblib(path)
    assert loaded["scheme"] == scheme
    assert np.array_equal(predict_saved(loaded["scheme"], loaded["pipeline"], X, base), res["pred"])


def test_saved_pipeline_loads_without_mpeaml(cfg, data, tmp_path):
    """A separate `python -I` process loads and predicts with joblib, pandas, sklearn and LightGBM
    only; mpeaml is never imported by unpickling."""
    X, y, base, groups, columns = data
    scheme = scheme_for("LightGBM", cfg, columns, mode="delta", monotone={"test_temperature": -1})
    res = fit_predict(scheme, X, y, base, groups, X, base, keep_pipeline=True)
    write_joblib(res["pipeline"], tmp_path / "pipeline.joblib")
    X.to_pickle(tmp_path / "X.pkl")
    script = (
        "import sys, joblib, numpy as np, pandas as pd\n"
        "pipe = joblib.load(sys.argv[1])\n"
        "assert not [m for m in sys.modules if m.split('.')[0] == 'mpeaml'], 'mpeaml was imported'\n"
        "X = pd.read_pickle(sys.argv[2])\n"
        "np.save(sys.argv[3], pipe.predict(X[sys.argv[4].split(',')]))\n"
    )
    subprocess.run([sys.executable, "-I", "-c", script, str(tmp_path / "pipeline.joblib"), str(tmp_path / "X.pkl"),
                    str(tmp_path / "t.npy"), ",".join(scheme["columns"])], check=True, cwd=tmp_path)
    t = np.load(tmp_path / "t.npy")
    assert np.array_equal(from_target(t, base, "delta"), res["pred"])


def test_gp_is_rebuilt_from_its_recorded_parameters(cfg, data):
    X, y, base, groups, columns = data
    scheme = scheme_for("GP", cfg, columns)
    scheme["params"]["bounds"]["noise"] = [1e-3, 5.0]
    res = fit_predict(scheme, X, y, base, groups, X.iloc[:4], base[:4], keep_pipeline=True)
    kernel = res["pipeline"].named_steps["model"].kernel
    assert tuple(kernel.k2.noise_level_bounds) == (1e-3, 5.0)
    assert kernel.k1.k2.nu == scheme["params"]["nu"]
    assert res["t_std"] is not None and (res["t_std"] > 0).all()


# ------------------------------------------------------------- monotone


def test_monotone_mapping_rules(cfg):
    modeling = copy.deepcopy(cfg["modeling"])
    modeling["monotone_rules"]["ys_ht"] = {"test_temperature": -1, "d_homologous_t": -1}
    modeling["monotone_by_element"]["ys_ht"] = {"Nb": 1}
    columns = ["x_Nb", "processing", "test_type", "test_temperature", "base_y"]
    mapping, skipped = monotone_mapping("ys_ht", columns, "direct", modeling)
    assert mapping == {"x_Nb": 1, "test_temperature": -1, "base_y": 1}
    assert [s["column"] for s in skipped] == ["d_homologous_t"]
    mapping, skipped = monotone_mapping("ys_ht", columns, "ratio", modeling)
    assert "base_y" not in mapping and any(s["column"] == "base_y" for s in skipped)


def test_monotone_vector_and_constrained_lightgbm(cfg, data):
    X, y, base, groups, columns = data
    scheme = scheme_for("LightGBM", cfg, columns, monotone={"test_temperature": -1, "x_W": 1})
    res = fit_predict(scheme, X, y, base, groups, X, base, keep_pipeline=True)
    pipeline = res["pipeline"]
    sources = output_sources(pipeline.named_steps["prep"], scheme["categorical"])
    vector = pipeline.named_steps["model"].get_params()["monotone_constraints"]
    assert vector == monotone_vector({"test_temperature": -1}, sources)
    assert [v for (_, source, _), v in zip(sources, vector, strict=True) if v] == [-1]
    assert all(v == 0 for (_, _, onehot), v in zip(sources, vector, strict=True) if onehot)
    assert res["monotone_active"] == {"test_temperature": -1} and res["monotone_inactive"] == ["x_W"]
    checks = monotone_check(pipeline, scheme, X, res["monotone_active"])
    assert all(c["passed"] for c in checks)


# --------------------------------------------------------------- tuning


def test_search_space_and_ridge_grid(cfg):
    space = search_space("LightGBM", 37)
    assert space["min_child_samples"]["high"] == 7 and search_space("LightGBM", 10)["min_child_samples"]["high"] == 3
    assert search_space("LightGBM", 1000)["min_child_samples"]["high"] == 20
    assert space["n_estimators"]["log"] and space["reg_lambda"]["log"] and not space["subsample"]["log"]
    alphas = ridge_alphas({"ridge_alphas": {"log10_min": -3, "log10_max": 3, "num": 25}})
    assert len(alphas) == 25 and alphas[0] == 0.001 and alphas[-1] == 1000.0
    assert all(float(f"{a:.3g}") == a for a in alphas)
    assert relative_position(10.0, {"low": 1.0, "high": 100.0, "log": True}) == pytest.approx(0.5)


def test_one_se_rule_picks_the_most_regularized_trial_within_one_se():
    def trial(number, mean, spread, **params):
        base = {"min_child_samples": 5, "num_leaves": 8, "n_estimators": 100, "reg_lambda": 0.1, "subsample": 0.8}
        return {"number": number, "params": {**base, **params}, "mean_mae": mean,
                "fold_mae": [mean - spread, mean, mean + spread]}

    trials = [
        trial(0, 10.0, 1.0),                                   # best; se = 1 / sqrt(3)
        trial(1, 10.3, 1.0, min_child_samples=9),              # within 1 SE, more regularized
        trial(2, 10.3, 1.0, min_child_samples=9, num_leaves=4),   # same min_child_samples, fewer leaves
        trial(3, 12.0, 1.0, min_child_samples=20),             # outside
    ]
    choice = one_se_choice(trials, "LightGBM", one_se_rule=True)
    assert choice["best_trial"] == 0 and choice["chosen_trial"] == 2
    assert choice["threshold"] == pytest.approx(10.0 + 1.0 / np.sqrt(3))
    assert choice["one_se_cost"] == pytest.approx(0.3)
    plain = one_se_choice(trials, "LightGBM", one_se_rule=False)
    assert plain["chosen_trial"] == plain["best_trial"] == 0 and plain["one_se_cost"] == 0.0
    ridge = [{"number": i, "params": {"alpha": a}, "mean_mae": m, "fold_mae": [m - 1, m + 1]}
             for i, (a, m) in enumerate([(0.1, 5.0), (1.0, 5.4), (10.0, 6.1), (100.0, 9.0)])]
    assert one_se_choice(ridge, "Ridge", True)["params"]["alpha"] == 1.0   # se = 1: threshold 6.0
    assert TUNED_PARAMS["LightGBM"][0] == "min_child_samples"


def test_tune_lightgbm_without_early_stopping(cfg, data, monkeypatch):
    X, y, base, groups, columns = data
    seen = []
    original = LGBMRegressor.fit

    def fit(self, X_fit, y_fit, **kwargs):
        seen.append(sorted(kwargs))
        return original(self, X_fit, y_fit, **kwargs)

    monkeypatch.setattr(LGBMRegressor, "fit", fit)
    scheme = scheme_for("LightGBM", cfg, columns)
    folds = inner_group_folds(groups, 3)
    choice, trials = tune(scheme, X, y, base, groups, folds, 42, cfg)
    assert seen and all(kwargs == [] for kwargs in seen)    # no eval_set, no callbacks
    space = choice["space"]
    for name, value in choice["params"].items():
        if name in space:
            assert space[name]["low"] <= value <= space[name]["high"]
        else:
            assert value == LGBM_TUNING_FIXED[name]
    assert len(trials) == cfg["modeling"]["optuna"]["trials"] and trials["is_chosen"].sum() == 1
    again, _ = tune(scheme, X, y, base, groups, folds, 42, cfg)
    assert again["params"] == choice["params"]                  # seeded and reproducible


def test_inner_group_folds_keep_groups_together():
    groups = np.array([3, 3, 3, 5, 7, 7, 9, 9, 9, 9, 11])
    folds = inner_group_folds(groups, 4)
    assert len(folds) == 4
    for train, val in folds:
        assert not set(groups[train]) & set(groups[val])
    assert sorted(np.concatenate([val for _, val in folds]).tolist()) == list(range(len(groups)))
    two = inner_group_folds(np.array([1, 1, 2]), 4)
    assert [sorted(set(np.array([1, 1, 2])[val])) for _, val in two] == [[1], [2]]   # leave one group out
    assert inner_group_folds(np.array([4, 4]), 4) == []


# ------------------------------------------------------------ selection


def entry(sid, label, mae, sd, mode="direct", version="original"):
    control = label in ("Mean", "Base")
    mode, version = ("none", "none") if control else (mode, version)
    return {"id": sid, "key": complexity_key(label, mode, version), "is_control": control, "mae": mae, "sd": sd}


def test_floor_rule_locks_the_control_when_no_model_is_clearly_better():
    entries = [entry("mean", "Mean", 100.0, 5.0), entry("rf", "RF", 98.5, 5.0)]   # 1.5% < 2%
    chosen, detail = apply_rules(entries, "mean", 2.0, 1.5)
    assert chosen == "mean" and detail["rule"] == "floor"


def test_tie_rule_prefers_the_simplest_scheme():
    entries = [entry("mean", "Mean", 100.0, 5.0), entry("lgbm", "LightGBM_tuned", 80.0, 5.0),
               entry("rf", "RF", 81.0, 5.0), entry("ridge", "Ridge", 90.0, 5.0)]
    chosen, detail = apply_rules(entries, "mean", 2.0, 1.5)
    assert chosen == "rf" and detail["rule"] == "tie_simplest" and detail["best_id"] == "lgbm"


def test_stability_rule_switches_to_a_more_stable_scheme():
    entries = [entry("mean", "Mean", 100.0, 5.0), entry("rf", "RF", 80.0, 9.0),
               entry("et", "ExtraTrees", 80.5, 3.0), entry("lgbm", "LightGBM", 80.2, 8.0)]
    chosen, detail = apply_rules(entries, "mean", 2.0, 1.5)
    assert chosen == "et" and detail["rule"] == "stability_switch"
    entries[2]["sd"] = 7.0                                  # 9 < 1.5 x 7: no switch
    assert apply_rules(entries, "mean", 2.0, 1.5)[0] == "rf"


def test_complexity_order():
    assert LABELS[:2] == ("Base", "Mean")                   # Base first when the controls tie
    keys = [complexity_key(label, "direct", "original") for label in LABELS[2:]]
    assert keys == sorted(keys)
    assert complexity_key("RF", "ratio", "original") < complexity_key("RF", "direct", "grouped")
    assert complexity_key("RF", "direct", "grouped") < complexity_key("RF", "direct", "engineered")
    assert complexity_key("RF", "direct", "original") < complexity_key("RF", "delta", "original")
