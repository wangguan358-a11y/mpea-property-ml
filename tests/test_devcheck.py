"""Development verdict of protocol 2.3 (docs/audit.md, 2.3 item 3): the locked scheme against the strongest
trivial prediction in CV, with a minimum effect size and a paired interval. Toy inputs only."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mpeaml.config import resolve_config
from mpeaml.devcheck import dev_verdict, development_check, paired_interval, scaled_reference_oof
from mpeaml.posthoc import scaled_reference


@pytest.mark.parametrize("gain, verdict", [
    (35.0, "usable"), (20.0, "usable"), (19.9, "indicative"), (0.1, "indicative"), (0.0, "not_better"),
    (-4.0, "not_better"), (None, "not_better"),
])
def test_verdict_thresholds(gain, verdict):
    assert dev_verdict(gain, 20.0) == verdict


def test_paired_interval_resamples_compositions():
    groups = np.repeat(np.arange(10), 3)
    assert paired_interval(np.zeros(30), groups, 500, 42, 0.95) == [0.0, 0.0]
    shifted = paired_interval(np.full(30, 5.0) + np.tile([-1.0, 0.0, 1.0], 10), groups, 500, 42, 0.95)
    assert 0 < shifted[0] <= 5.0 <= shifted[1]
    assert paired_interval(np.arange(30.0), groups, 500, 42, 0.95) == paired_interval(np.arange(30.0), groups, 500, 42, 0.95)


def _folds(n, k, reps):
    out = []
    for r in range(reps):
        assignment = np.random.default_rng(r).permutation(np.arange(n) % k)
        out.append([(np.flatnonzero(assignment != f), np.flatnonzero(assignment == f)) for f in range(k)])
    return out


def test_scaled_reference_oof_matches_the_posthoc_scaled_reference():
    rng = np.random.default_rng(0)
    n, k, reps = 24, 4, 2
    base = rng.uniform(300, 900, n)
    y = base * rng.uniform(0.4, 0.8, n)
    folds = _folds(n, k, reps)
    oof, fold_mae = scaled_reference_oof(y, base, folds)
    assert np.isfinite(oof).all() and len(fold_mae) == k * reps
    ids = [f"r{i}" for i in range(n)]
    table = pd.DataFrame([{"record_id": ids[i], "rep": r, "fold": f} for r, part in enumerate(folds)
                          for f, (_, val) in enumerate(part) for i in val])
    dataset = pd.DataFrame({"record_id": ids, "role": "dev", "y": y, "base_y": base})
    assert np.mean(fold_mae) == pytest.approx(scaled_reference(dataset, table, reps)["cv_mae_mean"])


def _result(sid, oof, y):
    mae = float(np.mean(np.abs(y - oof)))
    return SimpleNamespace(scheme_id=sid, oof=oof, mae=mae)


def test_development_check_takes_the_strongest_control_and_records_the_verdict():
    cfg = resolve_config()
    rng = np.random.default_rng(1)
    n, reps = 40, 2
    y = rng.uniform(100, 200, n)
    base = y * 0.9 + rng.normal(0, 3, n)
    groups = np.repeat(np.arange(20), 2)
    data = SimpleNamespace(y=y, base=base, groups=groups, n_reps=reps, folds=_folds(n, 5, reps),
                           info={"base_rule": {"rule": "physics_rom_e"}})
    mean = np.tile(np.full(n, y.mean()), (reps, 1))
    base_oof = np.tile(base, (reps, 1))                 # much closer than the mean: the strongest control
    model = np.tile(y + rng.normal(0, 1.5, n), (reps, 1))
    results = {"Mean|none|none": _result("Mean|none|none", mean, y), "Base|none|none": _result("Base|none|none", base_oof, y)}
    locked = _result("ET|delta|original", model, y)
    out = development_check(data, results, locked, cfg)
    assert out["strongest"] == "base" and set(out["controls"]) == {"mean", "base"}
    gain = 100 * (results["Base|none|none"].mae - locked.mae) / results["Base|none|none"].mae
    assert out["improvement_pct"] == pytest.approx(gain) and out["verdict"] == dev_verdict(gain, 20.0)
    assert out["difference_ci"][0] > 0 and not out["indistinguishable_from_zero"]
    same = development_check(data, results, results["Base|none|none"], cfg)    # a control locked: not better
    assert same["verdict"] == "not_better" and same["difference_ci"] == [0.0, 0.0] and same["indistinguishable_from_zero"]


def test_reference_rt_tasks_also_compare_with_the_scaled_reference():
    cfg = resolve_config()
    rng = np.random.default_rng(2)
    n, reps = 30, 1
    base = rng.uniform(500, 1000, n)
    y = base * 0.6 + rng.normal(0, 5, n)                # a constant ratio: the scaled reference is strong
    data = SimpleNamespace(y=y, base=base, groups=np.arange(n), n_reps=reps, folds=_folds(n, 5, reps),
                           info={"base_rule": {"rule": "reference_rt"}})
    results = {"Mean|none|none": _result("Mean|none|none", np.full((reps, n), y.mean()), y),
               "Base|none|none": _result("Base|none|none", np.tile(base, (reps, 1)), y)}
    locked = _result("ET|ratio|original", np.tile(y + rng.normal(0, 20, n), (reps, 1)), y)
    out = development_check(data, results, locked, cfg)
    assert out["strongest"] == "scaled" and out["verdict"] == "not_better"
