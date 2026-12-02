"""reports/05_bo.md: the retrospective Bayesian-optimization simulation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from ..bo_sim import analytic_random, curve_table, first_hits
from ..export import DATA_CITATION
from .text import (
    bullets, code, current_language, dec, figure_links, integer, joined, L, md_table, MISSING, missing, num,
    report_file, share, tx,
)
from .results import Results
from .header import header, section


BO_NAMES = {"random": "random selection (baseline)",
            "gp_mean": "GP mean (exploitation only)",
            "gp_qlognei": "GP + qLogNEI (BO)"}
BO_NAMES_EN = {"random": "random", "gp_mean": "GP mean", "gp_qlognei": "GP + qLogNEI"}
BO_RUN_HINT = "Run `python -m mpeaml.bo` (dependencies: `pip install -r requirements-bo.txt`)."


def bo_name(strategy: str) -> str:
    return tx(BO_NAMES.get(strategy, strategy))


def bo_fixed_text(fixed: Mapping[str, str], english: bool = False) -> str:
    """'`processing` = `CAST`' in the report language; `english` gives the plain form of the figures and README."""
    if english:
        return ", ".join(f"{k} = {v}" for k, v in fixed.items())
    return ", ".join(f"`{k}` = `{v}`" for k, v in fixed.items())


def bo_unavailable(results: Results) -> str | None:
    """Why there is no BO result to show; None when the run completed."""
    bo = results.bo
    if bo is None or bo.record is None:
        path = f"runs/bo/{results.cfg['bo']['task']}/bo.json"
        return f"No BO result ({path}). {tx(BO_RUN_HINT)}"
    if bo.stale:
        return "The BO result does not match the current config and data: " + "; ".join(bo.stale)
    if not bo.completed:
        reason = bo.record.get("reason")
        return f"BO ran but has no result (status `{bo.status}`: {reason})."
    return None


def _first_hit_text(median, censored: int, horizon: int) -> str:
    head = num(median) if not missing(median) else f"> {horizon}"
    return f"{head} ({censored} censored)"


def bo_strategy_rows(results: Results) -> tuple[list[dict], list[tuple[str, str]]]:
    """Table 1 of 05_bo.md: one row per strategy and one for the analytic random expectation."""
    bo = results.bo
    rec, summary = bo.record, bo.table("summary")
    points, budget = rec["report_points"], rec["config"]["budget"]
    unit = results.cfg["tasks"][bo.task_id]["unit"]
    rows = []
    for s in rec["strategy_summary"]:
        part = summary.loc[summary["strategy"].eq(s["strategy"])].set_index("n")
        row = {"strategy": bo_name(s["strategy"])}
        row.update({f"found_{n}": dec(part.loc[n, "n_top_found_mean"]) for n in points})
        row.update({
            "found_any": share(s["found_any_rate"]),
            "first_hit": _first_hit_text(s["first_hit_median"], s["first_hit_censored"], budget),
            "best": num(s["best_so_far_median"]),
            "paired": MISSING if s["d_pos"] is None else f"{s['d_pos']} / {s['d_zero']} / {s['d_neg']}",
            "match": integer(s["n_to_match_random"]),
            "saving": MISSING if s["saving_pct"] is None else f"{s['saving_pct']:.0f}%",
        })
        rows.append(row)
    a = rec["analytic_random"]
    by_n = {p["n"]: p for p in a["points"]}
    expected = num(a["first_hit_expected"])
    rows.append({"strategy": "random selection (analytic)",
                 **{f"found_{n}": dec(by_n[n]["n_top_found"]) for n in points},
                 "found_any": share(by_n[budget]["found_any"]),
                 "first_hit": f"expected {expected} (no censoring)"})
    columns = [("strategy", "strategy"),
               *((f"found_{n}", f"n_top_found@{n}" + (" (budget)" if n == budget else "")) for n in points),
               ("found_any", f"found_any@{budget}"), ("first_hit", "first_hit median (censored)"),
               ("best", f"best_so_far@{budget} median ({unit})"),
               ("paired", "paired with random d>0 / =0 / <0"),
               ("match", "n_to_match_random"), ("saving", "saving_pct")]
    return rows, columns


def bo_target_rows(results: Results) -> list[dict]:
    """Table 2 of 05_bo.md: every composition of the target set, highest first."""
    pool = results.bo.table("pool")
    top = pool.loc[pool["is_top"].astype(str).eq("True")].sort_values(["y_oracle", "candidate_id"],
                                                                        ascending=[False, True], kind="mergesort")
    return [{"candidate_id": code(r.candidate_id), "comp_key": code(r.comp_key), "y_oracle": num(r.y_oracle),
             "n_records": integer(r.n_records), "doi": joined(str(r.dois).split(";"), MISSING)}
            for r in top.itertuples()]


BO_TARGET_COLUMNS = (("candidate_id", "candidate_id"), ("comp_key", "comp_key"), ("y_oracle", "y_oracle"),
                     ("n_records", "n_records"), ("doi", "doi"))
BO_CHANGE_COLUMNS = (("date", "date"), ("change", "change"), ("reason", "reason"),
                     ("seen_results", "results seen before the change"))


def bo_change_rows(record: Mapping) -> list[dict]:
    return [{"date": c["date"], "change": c["change"], "reason": c["reason"],
             "seen_results": "yes" if c["seen_results"] else "no"} for c in record.get("change_log", [])]


def bo_setting_lines(results: Results) -> list[str]:
    rec = results.bo.record
    c = rec["config"]
    shown = rec.get("report_points") or []
    strategies, points = joined(f"`{s}`" for s in c["strategies"]), joined(map(str, shown))
    return [
        (f"Task `{c['task']}`, candidate condition {bo_fixed_text(c['fixed'])}, feature version "
          f"`{c['feature_version']}`, aggregation of one composition `{c['aggregate']}`."),
        (f"Targets: the top {c['top_pct']:g}%. Initial random designs `n_init` = {c['n_init']} (shared by all "
          f"strategies), experiment budget `budget` = {c['budget']}, seeds `n_seeds` = {c['n_seeds']} "
          f"(`seed` = {c['seed']})."),
        (f"Strategies: {strategies}. Sobol samples of qLogNEI: {c['acq_mc_samples']}. Experiment counts in the "
          f"tables: {points} (`report_at` = {c['report_at']}; values above the budget are not shown)."),
        f"Config hash `config_sha256` = `{rec['config_sha256'][:16]}…` (recorded in full in bo.json).",
    ]


def bo_pool_lines(results: Results) -> list[str]:
    bo = results.bo
    rec, pool = bo.record, bo.record["pool"]
    unit = results.cfg["tasks"][bo.task_id]["unit"]
    roles = pool.get("records_by_role", {})
    excluded = bo.table("excluded")
    cols = sorted({c for v in (excluded["missing_columns"] if excluded is not None else []) for c in str(v).split(";") if c})
    by_records = ", ".join(f"{v} with {k} records" for k, v in pool["candidates_by_records"].items())
    missing_cols = joined(f"`{x}`" for x in cols)
    features, dropped = joined(f"`{x}`" for x in rec["features"]), joined(f"`{x}`" for x in rec["dropped_constant"])
    version = rec["config"]["feature_version"]
    return [
        (f"{pool['n_records']} eligible records (development {roles.get('dev', 0)}, test {roles.get('test', 0)}), "
          f"{pool['n_compositions']} compositions. Test-set records join the pool too: the simulation is not used to "
          "select, tune or train the prediction models and reads no model or result of train / evaluate."),
        (f"Excluded: {pool['n_excluded']} compositions (`feature_missing`; missing columns: {missing_cols}). "
          "Nothing is imputed."),
        (f"Candidate pool N = {pool['n_candidates']} ({by_records}). A composition's value is the median of its "
          "records."),
        (f"Features (the `{version}` version without the fixed columns and columns constant in the pool): "
          f"{len(rec['features'])} columns {features}. Constant columns dropped: {dropped}. Scaled to [0, 1] on the "
          "pool's features only, without the target."),
        (f"Target set: K = {pool['K']} ({pool['K_actual']} with ties at the threshold), threshold "
          f"{num(pool['threshold'])} {unit}, maximum {num(pool['y_max'])} {unit}, median of all candidates "
          f"{num(pool['y_median'])} {unit}."),
        ("Surrogate: an ARD RBF kernel (log-normal prior on the length scales, scaled with the dimension), a "
          "log-normal noise prior and explicit output standardization. Unlike the GP of train (isotropic "
          "Matérn with few parameters, to compare models on equal terms), it learns which feature directions "
          "matter."),
        (f"Computation: {rec['n_fits']} GP fits, {rec['n_fit_warnings']} warnings during fitting, "
          f"{num(rec['elapsed_s'])} s."),
    ]


def bo_lengthscale_rows(record: Mapping) -> list[dict]:
    return [{"feature": code(r["feature"]), "median": num(r["median"]), "iqr": f"{num(r['q25'])}–{num(r['q75'])}"}
            for r in record.get("lengthscale_median", [])]


BO_LENGTHSCALE_COLUMNS = (("feature", "feature"), ("median", "median length scale"),
                          ("iqr", "interquartile range"))


def conclusions_bo(results: Results) -> list[str]:
    """Conclusions of 05_bo.md; the first two also go to summary.md."""
    reason = bo_unavailable(results)
    if reason:
        return [reason]
    rec = results.bo.record
    c, a = rec["config"], rec["analytic_random"]
    budget, n_top, target = c["budget"], a["K_actual"], a["target_n_top_found"]
    random = results.bo.strategy("random")
    best = results.bo.strategy("gp_qlognei") or next((s for s in rec["strategy_summary"] if s["strategy"] != "random"), None)
    out = []
    if best is not None:
        name = bo_name(best["strategy"])
        found, rnd = dec(best["n_top_found_mean"]), dec(random["n_top_found_mean"])
        text = (f"In {budget} experiments, {name} found on average {found} of the target compositions (top "
                 f"{c['top_pct']:g}%, {n_top}); random selection found {rnd} in simulation, {dec(target)} expected "
                 "analytically.")
        if best["n_to_match_random"] is not None:
            text += (f" It reached random selection's expected yield of {budget} experiments after "
                      f"{best['n_to_match_random']} ({best['saving_pct']:.0f}% fewer experiments).")
        else:
            text += f" It did not reach random selection's expected yield within {budget} experiments."
        better = best["n_top_found_mean"] > target and (best["d_pos"] or 0) > (best["d_neg"] or 0)
        text += (" In this pool, the descriptors and the GP focused the experiments on the target compositions."
                 if better else
                 (" It cannot be called better than random selection. Matching the baseline is a valid conclusion, "
                   "and the settings are not changed to rescue the result."))
        out.append(text)
        if best["d_pos"] is not None:
            total = best["d_pos"] + best["d_zero"] + best["d_neg"]
            text = (f"Paired by seed (same initial designs), the difference d in targets found, {name} minus random "
                     f"selection: d > 0 for {best['d_pos']} seeds, d = 0 for {best['d_zero']}, d < 0 for "
                     f"{best['d_neg']} (mean {dec(best['d_mean'])}, median {num(best['d_median'])}).")
            text += (" d > 0 for a majority of seeds, so the advantage does not rest on a few lucky starts."
                     if best["d_pos"] > total / 2 else
                     " d > 0 for less than a majority, so the difference depends on the luck of the start.")
            out.append(text + " Seeds differ only in the initial designs; no significance test is made.")
    ee = rec.get("explore_vs_exploit")
    mean_s = results.bo.strategy("gp_mean")
    if ee is not None and mean_s is not None and best is not None and best["strategy"] == "gp_qlognei":
        text = (f"Value of exploration: the GP mean (always picking the highest prediction) found "
                 f"{dec(mean_s['n_top_found_mean'])} on average, qLogNEI {dec(best['n_top_found_mean'])}. By seed, "
                 f"qLogNEI found more for {ee['qlognei_more']}, the same for {ee['equal']} and fewer for "
                 f"{ee['gp_mean_more']}.")
        if ee["qlognei_more"] > ee["gp_mean_more"]:
            text += (" Searching with the uncertainty found more than choosing by the prediction alone (exploration "
                      "helped).")
        elif ee["qlognei_more"] < ee["gp_mean_more"]:
            text += " Picking the highest prediction found more; in this pool, exploration showed no value."
        else:
            text += (" No difference: the high-value compositions may cluster in feature space, so picking the "
                      "highest prediction was enough.")
        out.append(text)
    if random is not None:
        by_n = {p["n"]: p for p in a["points"]}
        out.append((f"Simulated random selection ({c['n_seeds']} seeds): {dec(random['n_top_found_mean'])} found on "
                     f"average in {budget} experiments (analytic {dec(by_n[budget]['n_top_found'])}), at least one found "
                     f"by {share(random['found_any_rate'])} of seeds (analytic {share(by_n[budget]['found_any'])}). The "
                     f"gap is described as sampling variation over {c['n_seeds']} seeds; the implementation is checked "
                     "by the tests."))
    changes = rec.get("change_log", [])
    out.append((f"The settings were fixed in `configs/{rec['config_name']}.yaml` before the first production run. Later "
                 f"changes (change_log): {len(changes)}"
                 + ("." if not changes else ": " + "; ".join(f"{x['date']} {x['change']}" for x in changes) + ".")))
    out.append((f"Limits: the pool holds only the {rec['pool']['n_candidates']} alloys already in the literature, which "
                 "tends to report the interesting ones. This is one dataset, one property and one processing route, and "
                 "does not carry over to other systems or properties as it is. Choosing from a finite pool is not "
                 "optimization over continuous compositions."))
    return out


def bo_report(results: Results, figures: Mapping[str, Sequence[str]], created_at: str, report_commit: str | None) -> str:
    lines = header(results, "05 Retrospective Bayesian-optimization simulation",
                   "bo", created_at, report_commit)
    lines += [("> A simulation of choosing, one step at a time, which alloy to test next, with the alloys already in the "
                "data as candidates. The \"experimental result\" of a chosen candidate is its measured value in the data: "
                "no new experiment or new alloy. Random selection is the baseline."), ""]
    reason = bo_unavailable(results)
    if reason:
        lines += section("Status", [reason])
        if results.bo is not None and results.bo.record is not None and results.bo.record.get("problems"):
            lines += bullets(results.bo.record["problems"]).splitlines() + [""]
        lines += section("Next steps", bullets([
            tx(BO_RUN_HINT), "Then rebuild this report with `python -m mpeaml.report`."]))
        return "\n".join(lines)
    rec = results.bo.record
    lines += section("Settings fixed in advance", [
        bullets(bo_setting_lines(results)), "",
        ("**change_log** (setting changes after the first production run; every change is recorded, including any "
          "made after seeing results):"), "",
        md_table(bo_change_rows(rec), BO_CHANGE_COLUMNS) if rec.get("change_log") else "_none (0)_"])
    lines += section("Candidate pool", bullets(bo_pool_lines(results)))
    rows, columns = bo_strategy_rows(results)
    lines += section("Table 1 Strategies", [
        md_table(rows, columns), "",
        ("_n_top_found@n: target compositions found in n experiments (mean over seeds). found_any: share of seeds that "
          "found at least one. first_hit: median experiment of the first target found; seeds without a find by the "
          "budget are censored, and a censored median reads \"> budget\". d: difference in targets found against "
          "random selection with the same seed. n_to_match_random: first experiment at which the mean number found "
          "reaches random selection's expected number at the budget (— if never). saving_pct = 100 × (1 − "
          "n_to_match_random / budget)._"),
    ])
    lines += section("Table 2 Target set", [
        md_table(bo_target_rows(results), BO_TARGET_COLUMNS), "",
        ("_Many top compositions rest on a single publication's value and may carry measurement or curation errors; "
          "all are listed, none removed._"),
    ])
    lines += section("Main figures", figure_links(figures, (
        ("readme_fig4", "Figure 4 Retrospective simulation: targets found and best value"),
        ("bo_pool", "Distribution of the pool values and the threshold"),
        ("bo_first_hit", "Experiment of the first target found (censored seeds shown apart)"),
        ("bo_paired", "Distribution of d paired with random selection"),
        ("bo_lengthscales", "Length scales of the qLogNEI GP"),
    )))
    lines += section("Length scales (gp_qlognei, last step of each seed)", [
        md_table(bo_lengthscale_rows(rec), BO_LENGTHSCALE_COLUMNS), "",
        ("_Inputs are scaled to [0, 1] on the pool. The shorter the length scale, the more sensitive the surrogate "
          "is along that direction. An association inside the surrogate, not a cause._"),
    ])
    lines += section("Conclusions", bullets(conclusions_bo(results)))
    lines += section("Limitations", bullets([
        ("The pool holds only alloys already made in the literature, far smaller than the real design space. The "
          "literature tends to report interesting alloys, so the pool itself is selectively biased."),
        "Choosing from a finite pool is not optimization over continuous compositions.",
        ("One dataset, one property and one processing route: the result does not carry over to other systems or "
          "properties as it is."),
        ("Seeds differ only in the initial designs; the data are not resampled, so the spread reflects only the "
          "luck of the start."),
        ("Literature data differ between laboratories, and values of one composition scatter; the ranking near the "
          "threshold is itself uncertain."),
        "The target set includes extreme values from single records; they are kept in Table 2.",
    ]))
    lines += section("Next steps", bullets([
        (f"Overall summary: `reports/{report_file('summary')}`; display notebook: "
          "`notebooks/05_bo_retrospective.ipynb`."),
        ("Any setting change goes into `bo.change_log` of `configs/default.yaml` with the date, change, reason and "
          "whether results had been seen."),
    ]))
    lines += [f"_Data source: {DATA_CITATION} (Apache-2.0)._", ""]
    return "\n".join(lines)


def bo_figure_inputs(results: Results) -> dict | None:
    """Inputs of figure 4 and figures/05_bo/ from the recorded BO tables; None without a result."""
    bo = results.bo
    if bo is None or not bo.completed:
        return None
    rec = bo.record
    c, pool = rec["config"], rec["pool"]
    trajectories = bo.table("trajectories")
    budget, n_top, n_candidates = c["budget"], pool["K_actual"], pool["n_candidates"]
    analytic = pd.DataFrame([{"n": n, "n_top_found": analytic_random(n_candidates, n_top, n)["n_top_found"]}
                             for n in range(1, budget + 1)])
    unit = results.cfg["tasks"][bo.task_id]["unit"]
    fixed = bo_fixed_text(c["fixed"], english=True)
    return {
        "fig4": {"curves": curve_table(trajectories), "analytic": analytic, "strategies": c["strategies"],
                 "n_init": c["n_init"], "threshold": pool["threshold"], "y_max": pool["y_max"],
                 "n_candidates": n_candidates, "n_top": n_top, "n_seeds": c["n_seeds"], "task_id": bo.task_id,
                 "unit": unit, "fixed": fixed},
        "pool": {"pool": bo.table("pool"), "threshold": pool["threshold"], "task_id": bo.task_id, "unit": unit,
                 "fixed": fixed},
        "first_hit": {"hits": first_hits(trajectories), "strategies": c["strategies"], "budget": budget,
                      "n_init": c["n_init"], "expected_random": rec["analytic_random"]["first_hit_expected"]},
        "paired": {"paired": bo.table("paired"), "budget": budget},
        "lengthscales": {"hyper": bo.table("lengthscales")},
    }


BO_NAMES_JA = {"random": "ランダム選択", "gp_mean": "GP 平均", "gp_qlognei": "GP + qLogNEI"}


def readme_bo_line(results: Results) -> str:
    """One line on the BO simulation for the README results block."""
    head = L("**ベイズ最適化の回顧シミュレーション**",
             "**Retrospective Bayesian optimization**")
    bo = results.bo
    if bo is None or not bo.completed:
        why = (L("未実行", "not run") if bo is None or bo.record is None else
               L("古い結果。`python -m mpeaml.bo` を再実行する", "stale, re-run `python -m mpeaml.bo`") if bo.stale
               else f"status {bo.status}")
        return L(f"{head}：結果なし（{why}）。", f"{head}: no result ({why}).")
    rec = bo.record
    c, pool, a = rec["config"], rec["pool"], rec["analytic_random"]
    names = BO_NAMES_JA if current_language() == "ja" else BO_NAMES_EN
    found = L("、", ", ").join(f"{names.get(s['strategy'], s['strategy'])} {s['n_top_found_mean']:.2f}"
                               for s in rec["strategy_summary"])
    fixed = bo_fixed_text(c["fixed"], english=True)
    text = L(f"{head}：文献にある {pool['n_candidates']} 組成（`{bo.task_id}`、{fixed}）のうち、上位 {c['top_pct']:g}%"
             f"（{pool['K_actual']} 個）を目標とする。{c['budget']} 回の実験までに見つけた数（{c['n_seeds']} 種の平均）："
             f"{found}（ランダム選択の解析的な期待値 {a['target_n_top_found']:.2f}）。",
             f"{head}: among {pool['n_candidates']} literature compositions (`{bo.task_id}`, "
             f"{fixed}), the top {c['top_pct']:g}% ({pool['K_actual']}) are the targets. "
             f"Found within {c['budget']} experiments, mean of {c['n_seeds']} seeds: {found} (analytic expectation for "
             f"random {a['target_n_top_found']:.2f}).")
    q = bo.strategy("gp_qlognei")
    if q is not None:
        if q["n_to_match_random"] is not None:
            text += L(f"GP + qLogNEI は、ランダム選択が {c['budget']} 回で見つける数に {q['n_to_match_random']} 回で達した。",
                      f" GP + qLogNEI matched random selection's {c['budget']}-experiment yield after "
                      f"{q['n_to_match_random']}.")
        else:
            text += L(f"GP + qLogNEI は {c['budget']} 回以内にランダム選択に追いつかなかった。",
                      f" GP + qLogNEI did not match random selection within {c['budget']} experiments.")
    return text
