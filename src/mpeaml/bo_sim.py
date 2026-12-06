"""Retrospective Bayesian-optimization simulation.

The candidates are the compositions of one task measured under one processing route
(`build_bo_pool`). A simulated campaign picks them one at a time and learns a candidate's
value only through `Oracle.reveal`: strategy functions receive the candidate
features, the indices chosen so far and the values revealed so far, never the pool's values.
All strategies share the initial candidates of a seed, so they differ only in how they pick
afterwards. Besides random selection and the GP strategies, two domain rules pick by one
composition descriptor (`RULE_STRATEGIES`, added after the first results; see bo.change_log). Metrics are
computed from the recorded trajectories (`summarize_bo`).

torch / BoTorch / GPyTorch are optional dependencies (`pip install -r requirements-bo.txt`);
they are imported only by the GP functions, so the pool, the random baseline and the
summaries work without them.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import math
import time
import warnings
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

BO_DEPENDENCIES = ("torch", "botorch", "gpytorch")
BO_SOFTWARE = ("numpy", "pandas", "torch", "botorch", "gpytorch")      # versions recorded in bo.json
INSTALL_HINT = "pip install -r requirements-bo.txt   (pinned CPU torch, BoTorch and GPyTorch)"
GP_STRATEGIES = ("gp_mean", "gp_qlognei")
BASELINE = "random"
BO_REFERENCE = "gp_qlognei"          # second reference of the paired comparison
# Domain rules (added 2026-12-05 after the first results, see bo.change_log): strategy -> (pool column, sign);
# the rule picks the remaining candidate with the largest sign * column, ties to the smaller candidate_id.
RULE_STRATEGIES = {
    "rule_al": ("x_Al", 1),          # highest Al atomic fraction first (Kao et al. 2009)
    "rule_low_vec": ("d_vec", -1),   # lowest VEC first (Guo et al. 2011: low VEC favours BCC)
}
# Extra Trees surrogate, exploitation only (added 2026-12-05 after the first results, see bo.change_log): the untuned
# Extra Trees of modeling.et_params, refitted at each step with random_state = the GP fit seed of that step.
ET_STRATEGY = "et_mean"
RANDOM_SEED_OFFSET = 10_000          # rng of the random strategy: seed + 10_000 + s
FIT_SEED_STRIDE = 1_000              # GP fit and sampler seed: seed + 1_000 * s + step
POOL_COLUMNS = ("candidate_id", "comp_key", "system_key", "n_records", "y_oracle", "y_sd", "is_top",
                "record_ids", "dois")
EXCLUDED_COLUMNS = ("comp_key", "system_key", "n_records", "reason", "missing_columns", "record_ids", "dois")
TRAJECTORY_COLUMNS = ("strategy", "seed", "step", "phase", "candidate_id", "y", "is_top", "best_so_far",
                      "n_top_found")
SUMMARY_COLUMNS = (
    "strategy", "n", "n_seeds", "n_top_found_mean", "n_top_found_median", "found_any_rate", "best_so_far_median",
    "best_so_far_q25", "best_so_far_q75", "random_analytic_n_top_found", "random_analytic_found_any",
)
PAIRED_COLUMNS = ("strategy", "reference", "seed", "n_top_found", "n_top_found_reference", "d")
HYPERPARAMETER_COLUMNS = ("strategy", "seed", "feature", "lengthscale", "noise")
RESULT_FILE = "bo.json"                                                 # runs/bo/<task_id>/
OUTPUT_FILES = {
    "pool": "bo_pool.csv", "excluded": "bo_excluded.csv", "trajectories": "bo_trajectories.csv",
    "summary": "bo_summary.csv", "paired": "bo_paired.csv", "lengthscales": "bo_lengthscales.csv",
}


def config_sha256(bo_cfg: Mapping) -> str:
    """sha256 of the resolved bo block (json.dumps with sort_keys, ensure_ascii=False), in bo.json."""
    text = json.dumps(dict(bo_cfg), sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def missing_bo_dependencies() -> list[str]:
    """The optional bo packages that are not installed."""
    return [name for name in BO_DEPENDENCIES if importlib.util.find_spec(name) is None]


# =================================================================== pool


@dataclass
class BoPool:
    """Candidates in candidate order (sorted by comp_key) with their scaled features."""

    table: pd.DataFrame                  # POOL_COLUMNS + the raw feature columns used
    X: np.ndarray                        # min-max scaled features in [0, 1], float64 (n x d)
    features: list[str]                  # columns of X
    scaling: dict[str, list[float]]      # feature -> [min, max] over the pool
    dropped_constant: list[str]          # feature columns constant over the pool
    excluded: pd.DataFrame               # EXCLUDED_COLUMNS
    top: dict                            # see top_set
    n_records: int                       # eligible records under `fixed` (dev and test)
    n_compositions: int                  # their compositions, before exclusion
    records_by_role: dict[str, int]      # those records by role (the pool uses both)

    @property
    def n(self) -> int:
        return len(self.table)

    def summary(self) -> dict:
        y = self.table["y_oracle"].to_numpy(dtype=float)
        return {
            "n_records": int(self.n_records), "records_by_role": dict(self.records_by_role),
            "n_compositions": int(self.n_compositions), "n_candidates": self.n, "n_excluded": len(self.excluded),
            "excluded_reasons": {str(k): int(v) for k, v in self.excluded["reason"].value_counts().items()},
            "candidates_by_records": {str(k): int(v) for k, v in self.table["n_records"].value_counts().sort_index().items()},
            "y_median": float(np.median(y)), **self.top,
        }


def pool_feature_columns(feature_groups: Mapping[str, Sequence[str]], version: str, fixed: Mapping) -> list[str] | None:
    """Columns of a feature version in task.json without the fixed columns;
    None when the version is not available for the task."""
    if version not in feature_groups:
        return None
    return [c for c in feature_groups[version] if c not in fixed]


def top_set(y: Sequence[float], top_pct: float) -> tuple[np.ndarray, dict]:
    """Targets of the simulation: K = ceil(top_pct / 100 * N), the threshold
    is the K-th largest value and every value >= threshold is a target (ties can make K_actual > K)."""
    y = np.asarray(y, dtype=float)
    if y.size == 0 or not np.all(np.isfinite(y)):
        raise ValueError("top_set needs a non-empty array of finite values")
    k = math.ceil(Fraction(repr(float(top_pct))) * y.size / 100)      # exact: 5% of 200 is 10, not 11
    k = min(max(k, 1), y.size)
    threshold = float(np.sort(y)[::-1][k - 1])
    is_top = y >= threshold
    return is_top, {"top_pct": float(top_pct), "K": int(k), "K_actual": int(is_top.sum()), "threshold": threshold,
                    "y_max": float(y.max())}


def _joined(values) -> str:
    return ";".join(sorted({str(v) for v in values if not pd.isna(v)}))


def build_bo_pool(dataset: pd.DataFrame, features: Sequence[str], fixed: Mapping[str, str], top_pct: float,
                  aggregate: str = "median", extra: Sequence[str] = ()) -> BoPool:
    """Candidate pool from the eligible records of a task (dataset.csv, every role).

    Records under `fixed` are merged by comp_key (the target value is the median); compositions
    with a missing feature are excluded as feature_missing and never imputed; constant columns
    are dropped and the rest scaled to [0, 1] over the pool (features only, no target). `extra`
    columns (composition descriptors of the rule strategies) join the table unscaled, not X."""
    if aggregate != "median":
        raise ValueError(f"unsupported aggregate {aggregate!r}")
    features = list(features)
    extra = [c for c in extra if c not in features]
    need = ["record_id", "comp_key", "system_key", "doi", "y", *fixed, *features, *extra]
    absent = [c for c in dict.fromkeys(need) if c not in dataset.columns]
    if absent:
        raise KeyError(f"dataset has no column(s) {', '.join(absent)}")
    mask = np.ones(len(dataset), dtype=bool)
    for key, value in fixed.items():
        mask &= dataset[key].eq(value).to_numpy(dtype=bool)
    records = dataset.loc[mask].sort_values("record_id", kind="mergesort")
    text = [c for c in (*features, *extra) if not pd.api.types.is_numeric_dtype(records[c])]
    if text:
        raise TypeError(f"pool features must be numeric; fix the categorical column(s) {', '.join(text)} in bo.fixed")
    if records["y"].isna().any():
        raise ValueError("eligible records with a missing target")

    grouped = records.groupby("comp_key", sort=True)
    varying = [c for c in ("system_key", *features, *extra) if (grouped[c].nunique(dropna=False) > 1).any()]
    if varying:   # computed from the composition only
        raise AssertionError(f"column(s) differ within one comp_key: {', '.join(varying)}")
    merged = pd.DataFrame({
        "system_key": grouped["system_key"].first(),
        "n_records": grouped.size(),
        "y_oracle": grouped["y"].median(),
        "y_sd": grouped["y"].std(ddof=1),                 # NaN with one record
        "record_ids": grouped["record_id"].agg(_joined),
        "dois": grouped["doi"].agg(_joined),
    })
    raw = grouped[[*features, *extra]].first() if features or extra else pd.DataFrame(index=merged.index)
    merged = merged.join(raw).rename_axis("comp_key").reset_index()

    missing = merged[features].isna()
    bad = missing.any(axis=1).to_numpy()
    excluded = merged.loc[bad, ["comp_key", "system_key", "n_records", "record_ids", "dois"]].copy()
    excluded["reason"] = "feature_missing"
    excluded["missing_columns"] = [";".join(c for c in features if row[c]) for _, row in missing.loc[bad].iterrows()]
    excluded = excluded[list(EXCLUDED_COLUMNS)].reset_index(drop=True)

    pool = merged.loc[~bad].sort_values("comp_key", kind="mergesort").reset_index(drop=True)
    if pool.empty:
        raise ValueError("no candidate left after excluding compositions with missing features")
    constant = [c for c in features if pool[c].nunique() <= 1]
    used = [c for c in features if c not in constant]
    if not used:
        raise ValueError("every feature column is constant over the pool")
    low, high = pool[used].min(), pool[used].max()
    X = ((pool[used] - low) / (high - low)).to_numpy(dtype=np.float64)
    width = max(4, len(str(len(pool))))
    pool.insert(0, "candidate_id", [f"c{i:0{width}d}" for i in range(1, len(pool) + 1)])
    is_top, top = top_set(pool["y_oracle"].to_numpy(dtype=float), top_pct)
    pool["is_top"] = is_top
    table = pool[[*POOL_COLUMNS, *used, *extra]]
    return BoPool(
        table=table, X=X, features=used, scaling={c: [float(low[c]), float(high[c])] for c in used},
        dropped_constant=constant, excluded=excluded, top=top, n_records=len(records),
        n_compositions=len(merged),
        records_by_role=({str(k): int(v) for k, v in records["role"].value_counts().sort_index().items()}
                         if "role" in records.columns else {}),
    )


# ================================================================= oracle


class Oracle:
    """The only access to the candidates' values. Every reveal is logged."""

    def __init__(self, values: Sequence[float]):
        values = np.array(values, dtype=float)
        values.setflags(write=False)
        self._values = values
        self.log: list[int] = []

    def __len__(self) -> int:
        return len(self._values)

    def reveal(self, index: int) -> float:
        index = int(index)
        self.log.append(index)
        return float(self._values[index])


def initial_designs(n_candidates: int, n_init: int, n_seeds: int, seed: int) -> list[np.ndarray]:
    """Initial candidates of each seed s: rng(seed + s).choice(N, n_init, replace=False); shared by
    every strategy (paired comparison)."""
    return [np.random.default_rng(seed + s).choice(n_candidates, size=n_init, replace=False) for s in range(n_seeds)]


# ============================================================== GP (torch)


def configure_torch():
    """float64, one thread, and the BoTorch modules imported once; returns torch."""
    import torch

    with warnings.catch_warnings():
        # import-time notices (e.g. torch.jit on Python 3.14) are not fit warnings
        warnings.simplefilter("ignore", FutureWarning)
        import botorch.acquisition.logei  # noqa: F401
        import botorch.fit  # noqa: F401
        import botorch.models  # noqa: F401
        import gpytorch  # noqa: F401
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    return torch


def fit_gp(X_obs, y_obs, seed: int):
    """X_obs in [0, 1]^d (pool-scaled), y_obs in target units; float64, single thread.

    Kernel, likelihood and outcome transform are given explicitly: ARD RBF with
    the dimension-scaled log-normal lengthscale prior, log-normal noise prior, Standardize."""
    import torch
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.models.utils.gpytorch_modules import (
        get_covar_module_with_dim_scaled_prior,
        get_gaussian_likelihood_with_lognormal_prior,
    )
    from gpytorch.mlls import ExactMarginalLogLikelihood

    torch.manual_seed(seed)
    train_X = torch.as_tensor(np.asarray(X_obs, dtype=np.float64), dtype=torch.float64)
    train_Y = torch.as_tensor(np.asarray(y_obs, dtype=np.float64), dtype=torch.float64).unsqueeze(-1)
    model = SingleTaskGP(
        train_X, train_Y,
        covar_module=get_covar_module_with_dim_scaled_prior(ard_num_dims=train_X.shape[-1]),
        likelihood=get_gaussian_likelihood_with_lognormal_prior(),
        outcome_transform=Standardize(m=1),
    )
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    return model


def gp_hyperparameters(model, features: Sequence[str]) -> list[dict]:
    """Lengthscale per feature (inputs in [0, 1]) and the noise variance (standardized scale)."""
    kernel = getattr(model.covar_module, "base_kernel", model.covar_module)
    lengthscales = kernel.lengthscale.detach().reshape(-1).cpu().numpy()
    noise = float(model.likelihood.noise.detach().reshape(-1)[0])
    if len(lengthscales) != len(features):
        raise AssertionError(f"{len(lengthscales)} lengthscales for {len(features)} features")
    return [{"feature": f, "lengthscale": float(v), "noise": noise} for f, v in zip(features, lengthscales)]


def _argmax(values: np.ndarray) -> int:
    """First maximum (candidates are sorted, so ties go to the smaller candidate number)."""
    values = np.asarray(values, dtype=float).reshape(-1)
    if np.isnan(values).any():
        raise FloatingPointError("NaN in the acquisition values")
    return int(np.argmax(values))


# ============================================================= strategies
# Each strategy gets the candidate features, the chosen indices and the revealed values, plus
# the sorted remaining indices; it returns (index, fitted model or None). No pool values.


def select_random(X: np.ndarray, chosen: np.ndarray, y_obs: np.ndarray, remaining: np.ndarray, *,
                  rng: np.random.Generator, **_) -> tuple[int, None]:
    """Baseline: a uniformly random candidate that has not been chosen."""
    return int(rng.choice(remaining)), None


def select_gp_mean(X: np.ndarray, chosen: np.ndarray, y_obs: np.ndarray, remaining: np.ndarray, *,
                   fit_seed: int, **_):
    """Exploit only: the candidate with the largest GP posterior mean."""
    import torch

    model = fit_gp(X[chosen], y_obs, fit_seed)
    with torch.no_grad():
        mean = model.posterior(torch.as_tensor(X[remaining], dtype=torch.float64)).mean.reshape(-1)
    return int(remaining[_argmax(mean.cpu().numpy())]), model


def select_gp_qlognei(X: np.ndarray, chosen: np.ndarray, y_obs: np.ndarray, remaining: np.ndarray, *,
                      fit_seed: int, acq_mc_samples: int, **_):
    """BO: the candidate with the largest qLogNEI (q = 1) under the same GP."""
    import torch
    from botorch.acquisition.logei import qLogNoisyExpectedImprovement
    from botorch.sampling.normal import SobolQMCNormalSampler

    model = fit_gp(X[chosen], y_obs, fit_seed)
    acquisition = qLogNoisyExpectedImprovement(
        model=model,
        X_baseline=torch.as_tensor(X[chosen], dtype=torch.float64),
        sampler=SobolQMCNormalSampler(sample_shape=torch.Size([acq_mc_samples]), seed=fit_seed),
        prune_baseline=True,
    )
    with torch.no_grad():
        values = acquisition(torch.as_tensor(X[remaining], dtype=torch.float64).unsqueeze(-2))   # (n, 1, d)
    return int(remaining[_argmax(values.cpu().numpy())]), model


def select_et_mean(X: np.ndarray, chosen: np.ndarray, y_obs: np.ndarray, remaining: np.ndarray, *,
                   fit_seed: int, et_params: Mapping, **_) -> tuple[int, None]:
    """Exploit only, with an Extra Trees surrogate instead of the GP: the candidate with the largest
    predicted value (the mean over the trees)."""
    from sklearn.ensemble import ExtraTreesRegressor

    model = ExtraTreesRegressor(**{**et_params, "random_state": fit_seed}).fit(X[chosen], y_obs)
    return int(remaining[_argmax(model.predict(X[remaining]))]), None


def select_rule(X: np.ndarray, chosen: np.ndarray, y_obs: np.ndarray, remaining: np.ndarray, *,
                rule_key: np.ndarray, **_) -> tuple[int, None]:
    """Domain rule: the remaining candidate with the largest rule key (sign * descriptor,
    known from the composition); ties go to the smaller candidate number."""
    return int(remaining[_argmax(rule_key[remaining])]), None


SELECTORS: dict[str, Callable] = {
    "random": select_random,
    "gp_mean": select_gp_mean,
    "gp_qlognei": select_gp_qlognei,
    **dict.fromkeys(RULE_STRATEGIES, select_rule),
    ET_STRATEGY: select_et_mean,
}


# ============================================================= simulation


@dataclass
class Simulation:
    raw: pd.DataFrame                    # strategy, seed, step, phase, candidate (index), y
    hyperparameters: pd.DataFrame        # HYPERPARAMETER_COLUMNS, GP of the last search step
    n_fits: int
    fit_warnings: dict[str, int]         # "Category: message" -> count
    elapsed_s: float


def planned_fits(strategies: Sequence[str], n_seeds: int, n_init: int, budget: int) -> int:
    """GP fits of a simulation: GP strategies x seeds x search steps."""
    return sum(s in GP_STRATEGIES for s in strategies) * n_seeds * (budget - n_init)


def _warning_key(item: warnings.WarningMessage) -> str:
    text = str(item.message).strip().splitlines()[0] if str(item.message).strip() else ""
    return f"{item.category.__name__}: {text[:160]}"


def run_simulation(X: np.ndarray, oracle: Oracle, *, strategies: Sequence[str], n_init: int, budget: int,
                   n_seeds: int, seed: int, acq_mc_samples: int, features: Sequence[str] | None = None,
                   rule_keys: Mapping[str, np.ndarray] | None = None, et_params: Mapping | None = None,
                   logger: logging.Logger | None = None) -> Simulation:
    """Sequential selection. Values come only from `oracle`; the strategies see the
    features, the chosen indices and the revealed values; a rule strategy also gets its key per
    candidate (`rule_keys`, from the composition), the Extra Trees strategy its parameters (`et_params`)."""
    from .cli import FitProgress

    logger = logger or log
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    if len(oracle) != n:
        raise ValueError(f"oracle has {len(oracle)} values for {n} candidates")
    if not 0 < n_init < budget <= n:
        raise ValueError(f"need 0 < n_init ({n_init}) < budget ({budget}) <= candidates ({n})")
    unknown = [s for s in strategies if s not in SELECTORS]
    if unknown:
        raise ValueError(f"unknown strategy {', '.join(unknown)}")
    rule_keys = {k: np.asarray(v, dtype=float) for k, v in (rule_keys or {}).items()}
    absent = [s for s in strategies if s in RULE_STRATEGIES and s not in rule_keys]
    if absent:
        raise ValueError(f"no rule key for {', '.join(absent)}")
    if ET_STRATEGY in strategies and et_params is None:
        raise ValueError(f"no et_params for {ET_STRATEGY}")
    if any(s in GP_STRATEGIES for s in strategies):
        configure_torch()
    progress = FitProgress(logger, "bo", planned_fits(strategies, n_seeds, n_init, budget))
    rows, hyper, caught_all = [], [], Counter()
    start = time.perf_counter()
    for s, init in enumerate(initial_designs(n, n_init, n_seeds, seed)):
        for name in strategies:
            chosen = [int(i) for i in init]
            y_obs = [oracle.reveal(i) for i in chosen]
            rng = np.random.default_rng(seed + RANDOM_SEED_OFFSET + s)          # used by "random" only
            model = None
            for step in range(n_init, budget):
                remaining = np.setdiff1d(np.arange(n), chosen)                  # sorted candidate indices
                with warnings.catch_warnings(record=True) as caught:            # counted, not hidden globally
                    warnings.simplefilter("always")
                    index, model = SELECTORS[name](
                        X, np.asarray(chosen), np.asarray(y_obs, dtype=float), remaining, rng=rng,
                        fit_seed=seed + FIT_SEED_STRIDE * s + step, acq_mc_samples=acq_mc_samples,
                        rule_key=rule_keys.get(name), et_params=et_params,
                    )
                caught_all.update(_warning_key(w) for w in caught)
                if name in GP_STRATEGIES:
                    progress.add()
                if index in chosen:
                    raise AssertionError(f"{name} seed {s}: candidate {index} chosen twice")
                chosen.append(index)
                y_obs.append(oracle.reveal(index))
            if model is not None and features is not None:
                hyper += [{"strategy": name, "seed": s, **h} for h in gp_hyperparameters(model, features)]
            rows += [{"strategy": name, "seed": s, "step": k + 1, "phase": "init" if k < n_init else "search",
                      "candidate": c, "y": v} for k, (c, v) in enumerate(zip(chosen, y_obs))]
            if name in GP_STRATEGIES:
                progress.log("seed %d/%d %s done", s + 1, n_seeds, name)
    if caught_all:
        logger.info("bo: %d warning(s) during selection (counted, not hidden): %s", sum(caught_all.values()),
                    "; ".join(f"{k} x{v}" for k, v in caught_all.most_common(5)))
    return Simulation(
        raw=pd.DataFrame(rows, columns=["strategy", "seed", "step", "phase", "candidate", "y"]),
        hyperparameters=pd.DataFrame(hyper, columns=list(HYPERPARAMETER_COLUMNS)),
        n_fits=progress.done, fit_warnings=dict(caught_all), elapsed_s=time.perf_counter() - start,
    )


# ================================================================ metrics


def trajectory_table(raw: pd.DataFrame, pool_table: pd.DataFrame) -> pd.DataFrame:
    """bo_trajectories.csv: the raw trajectories with candidate_id, is_top, best_so_far and
    n_top_found. The revealed values must equal the pool's values."""
    out = raw.copy()
    index = out["candidate"].to_numpy(dtype=int)
    out["candidate_id"] = pool_table["candidate_id"].to_numpy()[index]
    out["is_top"] = pool_table["is_top"].to_numpy(dtype=bool)[index]
    if not np.array_equal(out["y"].to_numpy(dtype=float), pool_table["y_oracle"].to_numpy(dtype=float)[index]):
        raise AssertionError("revealed values differ from the pool")
    out["hit"] = out["is_top"].astype(int)
    groups = out.groupby(["strategy", "seed"], sort=False)
    out["best_so_far"] = groups["y"].cummax()
    out["n_top_found"] = groups["hit"].cumsum().astype(int)
    return out[list(TRAJECTORY_COLUMNS)].reset_index(drop=True)


def analytic_random(n_candidates: int, n_top: int, n: int) -> dict:
    """Random selection without replacement: E[n_top_found(n)] = K n / N,
    P(found_any(n)) = 1 - C(N-K, n) / C(N, n)."""
    big_n, k = int(n_candidates), int(n_top)
    if not 0 < k <= big_n or not 0 <= n <= big_n:
        raise ValueError(f"need 0 < K ({k}) <= N ({big_n}) and 0 <= n ({n}) <= N")
    return {"n_top_found": k * n / big_n, "found_any": 1 - math.comb(big_n - k, n) / math.comb(big_n, n)}


def init_hit_seeds(trajectories: pd.DataFrame) -> int:
    """Seeds whose shared initial design already contains a target. On those seeds every strategy
    has found a target before it chooses anything, which is why first_hit is not reported."""
    init = trajectories.loc[trajectories["phase"].eq("init")]
    hit = init.assign(is_top=init["is_top"].astype(bool)).groupby(["seed", "strategy"])["is_top"].any().unstack()
    if not hit.eq(hit.iloc[:, 0], axis=0).all().all():
        raise AssertionError("strategies of one seed do not share the initial design")
    return int(hit.iloc[:, 0].sum())


def curve_table(trajectories: pd.DataFrame) -> pd.DataFrame:
    """Per strategy and n = 1..budget: mean and quartiles of n_top_found, median and quartiles
    of best_so_far over the seeds (the selection-simulation figure and n_to_match_random)."""
    g = trajectories.groupby(["strategy", "step"], sort=False)
    out = pd.DataFrame({
        "n_top_found_mean": g["n_top_found"].mean(),
        "n_top_found_q25": g["n_top_found"].quantile(0.25),
        "n_top_found_q75": g["n_top_found"].quantile(0.75),
        "best_so_far_median": g["best_so_far"].median(),
        "best_so_far_q25": g["best_so_far"].quantile(0.25),
        "best_so_far_q75": g["best_so_far"].quantile(0.75),
    }).reset_index().rename(columns={"step": "n"})
    return out


def report_points(report_at: Sequence[int], budget: int) -> list[int]:
    """Experiment counts shown in the tables: report_at values up to the budget, and the budget."""
    return sorted({int(r) for r in report_at if int(r) <= budget} | {int(budget)})


def n_to_match(curve: pd.Series, target: float) -> int | None:
    """First n at which a mean curve (indexed by n) reaches `target`; None when it never does."""
    reached = curve.index[curve.to_numpy(dtype=float) >= target - 1e-12]
    return int(reached.min()) if len(reached) else None


REACH_COLUMNS = ("strategy", "level", "value", "share_reached", "n_median_reached")


def reach_levels(pool_table: pd.DataFrame) -> dict[str, float]:
    """The two highest distinct values of the pool: 'max' and 'second'."""
    values = sorted(set(pool_table["y_oracle"].to_numpy(dtype=float)), reverse=True)
    return {"max": values[0], **({"second": values[1]} if len(values) > 1 else {})}


def reach_table(trajectories: pd.DataFrame, levels: Mapping[str, float], budget: int) -> pd.DataFrame:
    """When each strategy reached the hardest compositions of the pool. Per strategy and level: the share of
    seeds whose best value reached the level within the budget, and the first n at which the median best
    value over the seeds reached it (the median curve of panel b of the selection-simulation figure; None when it never does). Computed from
    the recorded trajectories; added after the first results had been seen (descriptive only)."""
    curves = curve_table(trajectories).set_index(["strategy", "n"])["best_so_far_median"]
    final = trajectories.loc[trajectories["step"].eq(budget)]
    rows = []
    for name in dict.fromkeys(trajectories["strategy"]):
        best = final.loc[final["strategy"].eq(name), "best_so_far"].to_numpy(dtype=float)
        for level, value in levels.items():
            rows.append({"strategy": name, "level": level, "value": float(value),
                         "share_reached": float(np.mean(best >= value - 1e-9)),
                         "n_median_reached": n_to_match(curves.loc[name], value)})
    return pd.DataFrame(rows, columns=list(REACH_COLUMNS))


def summarize_bo(trajectories: pd.DataFrame, *, n_candidates: int, n_top: int, budget: int,
                 report_at: Sequence[int], strategies: Sequence[str]) -> dict:
    """Tables and figures from bo_trajectories.csv.

    Returns {"points", "summary" (bo_summary.csv), "paired" (bo_paired.csv: d against random and
    against gp_qlognei), "strategies" (one record per strategy for bo.json), "analytic" (random
    selection), "explore_vs_exploit", "init_hit_seeds"}."""
    points = report_points(report_at, budget)
    seeds = sorted(trajectories["seed"].unique())
    analytic = {n: analytic_random(n_candidates, n_top, n) for n in points}
    rows = []
    for name in strategies:
        t = trajectories.loc[trajectories["strategy"].eq(name)]
        for n in points:
            at = t.loc[t["step"].eq(n)]
            found = at["n_top_found"].to_numpy(dtype=float)
            best = at["best_so_far"].to_numpy(dtype=float)
            rows.append({
                "strategy": name, "n": n, "n_seeds": len(at), "n_top_found_mean": float(found.mean()),
                "n_top_found_median": float(np.median(found)), "found_any_rate": float(np.mean(found >= 1)),
                "best_so_far_median": float(np.median(best)), "best_so_far_q25": float(np.percentile(best, 25)),
                "best_so_far_q75": float(np.percentile(best, 75)),
                "random_analytic_n_top_found": analytic[n]["n_top_found"],
                "random_analytic_found_any": analytic[n]["found_any"],
            })
    summary = pd.DataFrame(rows, columns=list(SUMMARY_COLUMNS))

    final = trajectories.loc[trajectories["step"].eq(budget)].set_index(["strategy", "seed"])["n_top_found"]
    paired = pd.DataFrame([
        {"strategy": name, "reference": ref, "seed": int(s), "n_top_found": int(final[(name, s)]),
         "n_top_found_reference": int(final[(ref, s)]), "d": int(final[(name, s)] - final[(ref, s)])}
        for ref in (BASELINE, BO_REFERENCE) if ref in strategies
        for name in strategies if name != ref for s in seeds
    ], columns=list(PAIRED_COLUMNS))

    curves = curve_table(trajectories)
    target = analytic_random(n_candidates, n_top, budget)["n_top_found"]
    records = []
    for name in strategies:
        at_budget = summary.loc[summary["strategy"].eq(name) & summary["n"].eq(budget)].iloc[0]
        curve = curves.loc[curves["strategy"].eq(name)].set_index("n")["n_top_found_mean"]
        matched = n_to_match(curve, target)
        record = {
            "strategy": name,
            "n_top_found_mean": float(at_budget["n_top_found_mean"]),
            "found_any_rate": float(at_budget["found_any_rate"]),
            "best_so_far_median": float(at_budget["best_so_far_median"]),
            "n_to_match_random": matched,
            "saving_pct": None if matched is None else 100.0 * (1 - matched / budget),
            **_d_stats(paired, name, BASELINE),
            f"vs_{BO_REFERENCE}": _d_stats(paired, name, BO_REFERENCE) if name != BO_REFERENCE else None,
        }
        records.append(record)

    explore = None
    if all(s in strategies for s in GP_STRATEGIES):
        diff = np.array([final[("gp_qlognei", s)] - final[("gp_mean", s)] for s in seeds], dtype=float)
        explore = {"mean_diff": float(diff.mean()), "qlognei_more": int(np.sum(diff > 0)),
                   "equal": int(np.sum(diff == 0)), "gp_mean_more": int(np.sum(diff < 0))}
    surrogate = None
    if "gp_mean" in strategies and ET_STRATEGY in strategies:        # same greedy pick, another surrogate
        diff = np.array([final[(ET_STRATEGY, s)] - final[("gp_mean", s)] for s in seeds], dtype=float)
        surrogate = {"mean_diff": float(diff.mean()), "et_more": int(np.sum(diff > 0)),
                     "equal": int(np.sum(diff == 0)), "gp_mean_more": int(np.sum(diff < 0))}
    return {
        "points": points, "summary": summary, "paired": paired, "strategies": records,
        "analytic": {"n_candidates": int(n_candidates), "K_actual": int(n_top), "budget": int(budget),
                     "target_n_top_found": target, "points": [{"n": n, **analytic[n]} for n in points]},
        "explore_vs_exploit": explore, "surrogate_comparison": surrogate, "init_hit_seeds": init_hit_seeds(trajectories),
    }


def publication_counts(trajectories: pd.DataFrame, pool_table: pd.DataFrame) -> pd.DataFrame:
    """Per strategy and seed at the budget: n_top_found, publications_found (target publications, the
    dois of the target candidates, with at least one target found, initial design included) and
    followups (targets found in the search phase that share a publication with a target found
    earlier in the same campaign)."""
    dois = pool_table.set_index("candidate_id")["dois"].fillna("").map(lambda v: set(filter(None, v.split(";"))))
    rows = []
    for (name, seed), t in trajectories.sort_values("step").groupby(["strategy", "seed"], sort=False):
        seen, followups = set(), 0
        for row in t.loc[t["is_top"].astype(bool)].itertuples():
            if row.phase == "search" and dois[row.candidate_id] & seen:
                followups += 1
            seen |= dois[row.candidate_id]
        rows.append({"strategy": name, "seed": int(seed), "n_top_found": int(t["is_top"].astype(bool).sum()),
                     "publications_found": len(seen), "followups": int(followups)})
    return pd.DataFrame(rows, columns=["strategy", "seed", "n_top_found", "publications_found", "followups"])


def publication_summary(counts: pd.DataFrame, pool_table: pd.DataFrame, strategies: Sequence[str]) -> dict:
    """bo.json "publications": the target publications of the pool and, per strategy, the means of
    publication_counts and the paired d of publications_found against random selection."""
    top = pool_table.loc[pool_table["is_top"].astype(bool), "dois"].fillna("")
    publications = sorted({d for v in top for d in v.split(";") if d})
    base = counts.loc[counts["strategy"].eq(BASELINE)].set_index("seed")["publications_found"]
    out = []
    for name in strategies:
        c = counts.loc[counts["strategy"].eq(name)].set_index("seed")
        d = (c["publications_found"] - base.reindex(c.index)).to_numpy(dtype=float)
        out.append({"strategy": name, "n_top_found_mean": float(c["n_top_found"].mean()),
                    "publications_found_mean": float(c["publications_found"].mean()),
                    "followups_mean": float(c["followups"].mean()),
                    "vs_random": None if name == BASELINE else {
                        "d_mean": float(d.mean()), "d_pos": int(np.sum(d > 0)), "d_zero": int(np.sum(d == 0)),
                        "d_neg": int(np.sum(d < 0))}})
    return {"n_target_publications": len(publications), "n_targets": int(len(top)), "strategies": out}


def _d_stats(paired: pd.DataFrame, name: str, reference: str) -> dict:
    """d_mean, d_median, d_pos, d_zero, d_neg of `name` against `reference` (all None without pairs)."""
    d = paired.loc[paired["strategy"].eq(name) & paired["reference"].eq(reference), "d"].to_numpy(dtype=float)
    if not d.size:
        return dict.fromkeys(("d_mean", "d_median", "d_pos", "d_zero", "d_neg"))
    return {"d_mean": float(d.mean()), "d_median": float(np.median(d)), "d_pos": int(np.sum(d > 0)),
            "d_zero": int(np.sum(d == 0)), "d_neg": int(np.sum(d < 0))}


def lengthscale_summary(hyperparameters: pd.DataFrame, strategy: str = "gp_qlognei") -> list[dict]:
    """Median and quartiles of each feature's lengthscale over the seeds (last search step),
    shortest first; shorter means the GP is more sensitive along that direction."""
    h = hyperparameters.loc[hyperparameters["strategy"].eq(strategy)]
    if h.empty:
        return []
    g = h.groupby("feature", sort=False)["lengthscale"]
    out = pd.DataFrame({"median": g.median(), "q25": g.quantile(0.25), "q75": g.quantile(0.75)}).reset_index()
    out = out.sort_values(["median", "feature"], kind="mergesort")
    return [{"feature": r.feature, "median": float(r.median), "q25": float(r.q25), "q75": float(r.q75)}
            for r in out.itertuples()]
