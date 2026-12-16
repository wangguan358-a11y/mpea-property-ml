"""Development verdict (protocol 2.3): the locked scheme against the strongest trivial prediction in CV.

The third item of the 2.3 plan in docs/audit.md, written before any 2.3 result: during development, with
the development records only, compare the locked scheme with the strongest trivial prediction and require a
minimum effect size (rules in docs/design_decisions.md, Protocol 2.3). `train` computes it on the same
n_reps saved partitions as selection and records it in selection.json before `evaluate` opens the test set;
it selects nothing and changes neither the selection rules nor the baseline check.

- Controls: the mean control, the base control (tasks with a reference value) and, for tasks whose base
  rule is reference_rt (ys_ht), the scaled reference (room-temperature value x the mean ratio y / base_y of
  the training folds), each scored on the same partitions.
- Strongest trivial prediction: the control with the smallest CV MAE (ties: mean, base, scaled).
- Gain = 100 x (CV MAE of the strongest control - CV MAE of the locked scheme) / CV MAE of the strongest
  control; >= modeling.dev_check.min_effect_pct (20%) -> usable, above 0 and below it -> indicative,
  <= 0 -> not_better.
- Paired interval of the MAE difference (strongest control - locked scheme): per record, the absolute
  errors averaged over the n_reps partitions; compositions (group_id) resampled with replacement
  (modeling.dev_check.bootstrap: 2000 resamples, seed 42, a fresh generator per task), the record-weighted
  mean difference of each resample, percentile interval. When it holds 0 the verdict carries the note "the
  difference is not distinguishable from zero".
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from .models import NO_MODE
from .selection import SchemeResult, TaskData, improvement_pct, scheme_id

DEV_VERDICTS = ("usable", "indicative", "not_better")
CONTROL_KEYS = ("mean", "base", "scaled")              # tie order of the strongest control
CONTROL_LABELS = {"mean": "Mean", "base": "Base"}      # labels of the selection controls
SCALED_RULE = "reference_rt"
RULE = "dev_check_v1"


def scaled_reference_oof(y: np.ndarray, base: np.ndarray,
                         folds: Sequence[Sequence[tuple[np.ndarray, np.ndarray]]]) -> tuple[np.ndarray, list[float]]:
    """OOF predictions (n_reps, n) of base_y x mean(y / base_y), the ratio taken from the training part of each
    fold, and the fold MAEs (rep-major), as posthoc.scaled_reference computes them."""
    oof = np.full((len(folds), len(y)), np.nan)
    fold_mae = []
    for rep, partition in enumerate(folds):
        for train, val in partition:
            ratio = float(np.mean(y[train] / base[train]))
            oof[rep, val] = ratio * base[val]
            fold_mae.append(float(np.mean(np.abs(y[val] - oof[rep, val]))))
    return oof, fold_mae


def dev_verdict(gain: float | None, min_effect_pct: float) -> str:
    """usable (gain >= min_effect_pct), indicative (0 < gain < min_effect_pct) or not_better (gain <= 0, or
    undefined because the control's CV MAE is 0)."""
    if gain is None or gain <= 0:
        return "not_better"
    return "usable" if gain >= min_effect_pct else "indicative"


def paired_interval(difference: np.ndarray, groups: np.ndarray, n: int, seed: int, level: float) -> list[float]:
    """Percentile interval of the record-weighted mean of `difference`, compositions resampled with replacement."""
    unique, inverse = np.unique(groups, return_inverse=True)
    sums = np.bincount(inverse, weights=difference, minlength=len(unique))
    counts = np.bincount(inverse, minlength=len(unique)).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(unique), size=(n, len(unique)))
    stats = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    alpha = (1.0 - level) / 2.0
    low, high = np.quantile(stats, [alpha, 1.0 - alpha])
    return [float(low), float(high)]


def control_predictions(data: TaskData, results: Mapping[str, SchemeResult]) -> dict[str, dict]:
    """CV MAE and OOF predictions (n_reps, n) of every control of the task."""
    out = {}
    for key, label in CONTROL_LABELS.items():
        sid = scheme_id(label, NO_MODE, NO_MODE)
        if sid in results:
            out[key] = {"cv_mae": float(results[sid].mae), "oof": np.asarray(results[sid].oof, dtype=float)}
    if (data.info.get("base_rule") or {}).get("rule") == SCALED_RULE and data.base is not None:
        oof, fold_mae = scaled_reference_oof(data.y, data.base, data.folds[:data.n_reps])
        out["scaled"] = {"cv_mae": float(np.mean(fold_mae)), "oof": oof}
    return out


def development_check(data: TaskData, results: Mapping[str, SchemeResult], locked: SchemeResult,
                      cfg: Mapping) -> dict:
    """The development verdict of one task (module docstring); recorded as selection.json development_check."""
    check = cfg["modeling"]["dev_check"]
    boot = check["bootstrap"]
    controls = control_predictions(data, results)
    strongest = min(controls, key=lambda k: (controls[k]["cv_mae"], CONTROL_KEYS.index(k)))
    control = controls[strongest]
    gain = improvement_pct(control["cv_mae"], float(locked.mae))
    y = data.y
    oof_model = np.asarray(locked.oof, dtype=float)[:data.n_reps]
    difference = (np.abs(y - control["oof"][:data.n_reps]).mean(axis=0) - np.abs(y - oof_model).mean(axis=0))
    interval = paired_interval(difference, data.groups, int(boot["n"]), int(boot["seed"]), float(boot["level"]))
    return {
        "rule": RULE,
        "controls": {k: v["cv_mae"] for k, v in controls.items()},
        "strongest": strongest,
        "strongest_cv_mae": control["cv_mae"],
        "scheme_id": locked.scheme_id,
        "cv_mae": float(locked.mae),
        "improvement_pct": gain,
        "min_effect_pct": float(check["min_effect_pct"]),
        "verdict": dev_verdict(gain, float(check["min_effect_pct"])),
        "difference_mean": float(difference.mean()),
        "difference_ci": interval,
        "indistinguishable_from_zero": bool(interval[0] <= 0.0 <= interval[1]),
        "n_records": int(len(y)),
        "n_groups": int(len(np.unique(data.groups))),
        "n_reps": int(data.n_reps),
        "bootstrap": dict(boot),
    }
