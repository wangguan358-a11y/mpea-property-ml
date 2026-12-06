"""reports/05_bo.md: the retrospective Bayesian-optimization simulation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from ..bo_sim import analytic_random, BASELINE, BO_REFERENCE, curve_table, ET_STRATEGY, RULE_STRATEGIES
from ..export import DATA_CITATION
from .text import (
    bullets, code, current_language, dec, figure_links, integer, joined, L, md_table, MISSING, num,
    report_file, share, tx,
)
from .results import Results
from .header import header, section


BO_NAMES = {"random": "random selection (baseline)",
            "gp_mean": "GP mean (exploitation only)",
            "gp_qlognei": "GP + qLogNEI (BO)",
            "rule_al": "rule: highest Al first (post-hoc)",
            "rule_low_vec": "rule: lowest VEC first (post-hoc)",
            "et_mean": "Extra Trees mean (exploitation only, post-hoc)"}
BO_NAMES_EN = {"random": "random", "gp_mean": "GP mean", "gp_qlognei": "GP + qLogNEI", "rule_al": "Al-first rule (post-hoc)",
               "rule_low_vec": "low-VEC rule (post-hoc)", "et_mean": "Extra Trees mean (post-hoc)"}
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


def _paired_text(d: Mapping | None) -> str:
    return MISSING if d is None or d["d_pos"] is None else f"{d['d_pos']} / {d['d_zero']} / {d['d_neg']}"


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
            "best": num(s["best_so_far_median"]),
            "paired": _paired_text(s),
            "paired_ref": _paired_text(s.get(f"vs_{BO_REFERENCE}")),
            "match": integer(s["n_to_match_random"]),
            "saving": MISSING if s["saving_pct"] is None else f"{s['saving_pct']:.0f}%",
        })
        rows.append(row)
    a = rec["analytic_random"]
    by_n = {p["n"]: p for p in a["points"]}
    rows.append({"strategy": "random selection (analytic)",
                 **{f"found_{n}": dec(by_n[n]["n_top_found"]) for n in points},
                 "found_any": share(by_n[budget]["found_any"])})
    columns = [("strategy", "strategy"),
               *((f"found_{n}", f"n_top_found@{n}" + (" (budget)" if n == budget else "")) for n in points),
               ("found_any", f"found_any@{budget}"),
               ("best", f"best_so_far@{budget} median ({unit})"),
               ("paired", "paired with random d>0 / =0 / <0"),
               ("paired_ref", f"paired with {BO_NAMES_EN[BO_REFERENCE]} d>0 / =0 / <0"),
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
        *rule_lines(rec),
        *et_lines(rec),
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


def rule_lines(record: Mapping) -> list[str]:
    """The domain-rule strategies of the run (added after review, logged in change_log)."""
    rules = record.get("rules") or {}
    if not rules:
        return []
    listed = joined(f"`{s}`: `{r['column']}`, {r['order']}" for s, r in rules.items())
    return [(f"Domain rules (added on {RULE_DATE} after the results above had been seen; see change_log): {listed}. "
             "After the shared initial designs each picks the remaining candidate by its rule, one at a time; ties go "
             "to the smaller `candidate_id`. Al fraction: Kao et al. 2009; low VEC favours BCC: Guo et al. 2011.")]


RULE_DATE = "2026-12-05"


def et_lines(record: Mapping) -> list[str]:
    """The Extra Trees strategy of the run (added after the second review, logged in change_log)."""
    p = record.get("et_params")
    if not p:
        return []
    return [(f"Extra Trees surrogate `{ET_STRATEGY}` (added on {RULE_DATE} after a second review, with every result "
             f"above already seen; see change_log): the untuned Extra Trees of `modeling.et_params` ({p['n_estimators']} "
             "trees, scikit-learn defaults otherwise, random_state = the GP fit seed of each step), refitted at each "
             "step on the revealed candidates. Like `gp_mean`, it picks the highest prediction; ties go to the smaller "
             "`candidate_id`.")]


def init_hit_text(record: Mapping) -> str | None:
    k, n = record.get("init_hit_seeds"), record["config"]["n_seeds"]
    if k is None:
        return None
    return (f"Seeds whose shared initial design ({record['config']['n_init']} random candidates) already contains a "
            f"target: {k}/{n}. On those seeds every strategy has found a target before choosing anything, so the "
            "experiment of the first target found cannot separate the strategies and is not reported.")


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
    out += rule_conclusions(results)
    out += surrogate_conclusion(results)
    out += publication_conclusion(results)
    hits = init_hit_text(rec)
    if hits:
        out.append(hits)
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


def rule_conclusions(results: Results) -> list[str]:
    """GP + qLogNEI against each domain rule (post-hoc), from the recorded paired d."""
    q = results.bo.strategy(BO_REFERENCE)
    out = []
    for name in RULE_STRATEGIES:
        s = results.bo.strategy(name)
        if s is None or q is None:
            continue
        d = s[f"vs_{BO_REFERENCE}"]
        out.append((f"{bo_name(name)}: {dec(s['n_top_found_mean'])} targets found on average in "
                    f"{results.bo.record['config']['budget']} experiments, against {dec(q['n_top_found_mean'])} for "
                    f"{bo_name(BO_REFERENCE)} and {dec(results.bo.strategy('random')['n_top_found_mean'])} for random "
                    f"selection. Paired by seed, the rule minus {BO_NAMES_EN[BO_REFERENCE]}: d > 0 for {d['d_pos']} "
                    f"seeds, d = 0 for {d['d_zero']}, d < 0 for {d['d_neg']} (mean {dec(d['d_mean'])})."))
    return out


def surrogate_verdict(record: Mapping) -> bool | None:
    """True when the gain is specific to the GP: gp_mean found more targets than et_mean for more than
    half of the seeds (rule in docs/design_decisions.md); None without both strategies."""
    sc = record.get("surrogate_comparison")
    return None if sc is None else sc["gp_mean_more"] > record["config"]["n_seeds"] / 2


def publication_verdict(record: Mapping) -> bool | None:
    """True when the advantage reaches beyond same-publication neighbours: GP + qLogNEI found targets
    in more publications than random selection for more than half of the seeds; None without both."""
    by = {p["strategy"]: p for p in (record.get("publications") or {}).get("strategies", [])}
    if BO_REFERENCE not in by or BASELINE not in by:
        return None
    return by[BO_REFERENCE]["vs_random"]["d_pos"] > record["config"]["n_seeds"] / 2


def surrogate_conclusion(results: Results) -> list[str]:
    """Extra Trees against the GP mean (post-hoc), from the recorded paired comparison."""
    rec = results.bo.record
    verdict = surrogate_verdict(rec)
    if verdict is None:
        return []
    sc, et, gp = rec["surrogate_comparison"], results.bo.strategy(ET_STRATEGY), results.bo.strategy("gp_mean")
    return [(f"Surrogate (post-hoc): {bo_name(ET_STRATEGY)} found {dec(et['n_top_found_mean'])} targets on average in "
             f"{rec['config']['budget']} experiments, against {dec(gp['n_top_found_mean'])} for {bo_name('gp_mean')}, "
             f"the same greedy pick with the GP. By seed, the GP mean found more for {sc['gp_mean_more']}, the same for "
             f"{sc['equal']} and fewer for {sc['et_more']} (mean of Extra Trees minus GP mean {dec(sc['mean_diff'])}). "
             + ("The GP mean found more for a majority of seeds, so the gain is specific to the GP." if verdict else
                "The GP mean did not find more for a majority of seeds, so the gain is shown for a surrogate model, "
                "not for the GP in particular."))]


def publication_rows(record: Mapping) -> list[dict]:
    return [{"strategy": bo_name(p["strategy"]), "found": dec(p["n_top_found_mean"]),
             "publications": dec(p["publications_found_mean"]), "followups": dec(p["followups_mean"]),
             "paired": _paired_text(p["vs_random"])} for p in record["publications"]["strategies"]]


PUBLICATION_COLUMNS = (("strategy", "strategy"), ("found", "targets found (mean)"),
                       ("publications", "target publications found (mean)"),
                       ("followups", "follow-ups (mean)"), ("paired", "publications, paired with random d>0 / =0 / <0"))


def publication_conclusion(results: Results) -> list[str]:
    """Target publications found by GP + qLogNEI against random selection (post-hoc)."""
    rec = results.bo.record
    verdict = publication_verdict(rec)
    if verdict is None:
        return []
    pub = rec["publications"]
    by = {p["strategy"]: p for p in pub["strategies"]}
    q, r = by[BO_REFERENCE], by[BASELINE]
    d = q["vs_random"]
    return [(f"Publications (post-hoc): the {pub['n_targets']} targets come from {pub['n_target_publications']} "
             f"publications. Within {rec['config']['budget']} experiments, {bo_name(BO_REFERENCE)} found targets in "
             f"{dec(q['publications_found_mean'])} of them on average, random selection in "
             f"{dec(r['publications_found_mean'])}; paired by seed, d > 0 for {d['d_pos']} seeds, d = 0 for "
             f"{d['d_zero']}, d < 0 for {d['d_neg']}. Follow-ups (targets found from a publication in which a target "
             f"had already been found): {dec(q['followups_mean'])} against {dec(r['followups_mean'])}. "
             + ("GP + qLogNEI reached more publications for a majority of seeds, so its advantage reaches beyond "
                "same-publication neighbours." if verdict else
                "GP + qLogNEI did not reach more publications for a majority of seeds, so its advantage is not shown "
                "beyond same-publication neighbours."))]


def bo_report(results: Results, figures: Mapping[str, Sequence[str]], created_at: str, report_commit: str | None) -> str:
    lines = header(results, "05 Retrospective Bayesian-optimization simulation",
                   "bo", created_at, report_commit)
    lines += [("> A simulation of choosing, one step at a time, which alloy to test next, with the alloys already in the "
                "data as candidates. The \"experimental result\" of a chosen candidate is its measured value in the data: "
                "no new experiment or new alloy. Random selection is the baseline. The two domain-rule strategies and the "
                f"Extra Trees surrogate were added on {RULE_DATE}, after the results had been seen (post-hoc; see "
                "change_log)."), ""]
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
        (f"_n_top_found@n: target compositions found in n experiments (mean over seeds). found_any: share of seeds that "
          f"found at least one. d: difference in targets found at the budget against random selection, or against "
          f"{BO_NAMES_EN[BO_REFERENCE]}, with the same seed. n_to_match_random: first experiment at which the mean number "
          "found reaches random selection's expected number at the budget (— if never). saving_pct = 100 × (1 − "
          "n_to_match_random / budget)._"),
        "",
        *([init_hit_text(rec), ""] if init_hit_text(rec) else []),
    ])
    lines += section("Table 2 Target set", [
        md_table(bo_target_rows(results), BO_TARGET_COLUMNS), "",
        ("_Many top compositions rest on a single publication's value and may carry measurement or curation errors; "
          "all are listed, none removed._"),
    ])
    lines += section("Main figures", figure_links(figures, (
        ("readme_fig4", "Figure 4 Retrospective simulation: targets found and best value"),
        ("bo_pool", "Distribution of the pool values and the threshold"),
        ("bo_paired", "Distribution of d paired with random selection"),
        ("bo_paired_reference", f"Distribution of d paired with {BO_NAMES_EN[BO_REFERENCE]}"),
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
        "paired": {"paired": bo.table("paired"), "budget": budget, "reference": "random"},
        "paired_reference": {"paired": bo.table("paired"), "budget": budget, "reference": BO_REFERENCE},
        "lengthscales": {"hyper": bo.table("lengthscales")},
    }


BO_NAMES_JA = {"random": "ランダム選択", "gp_mean": "GP 平均", "gp_qlognei": "GP + qLogNEI", "rule_al": "Al 優先の規則（事後）",
               "rule_low_vec": "低 VEC の規則（事後）", "et_mean": "Extra Trees 平均（事後）"}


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


RULE_NAMES = {"rule_al": ("Al の多い順の規則", "the Al-first rule"), "rule_low_vec": ("VEC の低い順の規則", "the low-VEC rule")}


def readme_bo_finding(results: Results) -> str:
    """Finding 3 of the README summary from the recorded BO result: the GP against random selection and
    the domain rules (post-hoc), picking by the GP mean against qLogNEI, and the two checks of the second
    review (post-hoc): Extra Trees against the GP mean, and the target publications found. A rule that
    found fewer targets than random selection is reported as no real comparison, not as a baseline the
    GP beat; the headline names the GP only when the gain is specific to it. The strategies other than
    random selection that reached more publications than GP + qLogNEI are listed after the publication
    verdict (added after the results had been seen)."""
    bo = results.bo
    gp_specific = None if bo is None or not bo.completed else surrogate_verdict(bo.record)
    head = (L("**発見 3：ここでは代理モデルが役に立つが、GP に限らない。探索の価値は示されない。**",
              "**Finding 3: A surrogate model pays off here, not the GP in particular; exploration is not shown.**")
            if gp_specific is False else
            L("**発見 3：ここでは GP の代理モデルが役に立つ。探索の価値は示されない。**",
              "**Finding 3: A GP surrogate pays off here; exploration is not shown.**"))
    if bo is None or not bo.completed:
        return L(f"- {head} BO の結果がない（`python -m mpeaml.bo`）。", f"- {head} No BO result (`python -m mpeaml.bo`).")
    rec = bo.record
    c, pool, ee = rec["config"], rec["pool"], rec["explore_vs_exploit"]
    found = {s["strategy"]: dec(s["n_top_found_mean"]) for s in rec["strategy_summary"]}
    vs_random = bo.strategy(BO_REFERENCE)["d_pos"]
    n = c["n_seeds"]
    rules = []
    for name in RULE_STRATEGIES:
        s, rule = bo.strategy(name), L(*RULE_NAMES[name])
        if s["n_top_found_mean"] < bo.strategy("random")["n_top_found_mean"]:
            rules.append(L(f"{rule}は {found[name]} 個でランダム選択より少なく、比較になっていない（[限界](#限界)）",
                           f"{rule} found {found[name]}, fewer than random selection, so it is no real comparison "
                           "([Limitations](#limitations))"))
        else:
            more = s[f"vs_{BO_REFERENCE}"]["d_neg"]                                   # the rule found fewer
            rules.append(L(f"{rule}は {found[name]} 個で、GP + qLogNEI の方が多く見つけたのは {more} 種",
                           f"{rule} found {found[name]}, and GP + qLogNEI found more than it for {more} seeds"))
    checks = []
    if gp_specific is not None:
        sc = rec["surrogate_comparison"]
        checks.append(L(
            f"同じく結果を見た後の確認として、調整しない Extra Trees を各ステップで学習し直し、予測が最も高いものを選ぶと "
            f"{found[ET_STRATEGY]} 個（GP 平均は {found['gp_mean']} 個）で、GP 平均の方が多く見つけたのは {sc['gp_mean_more']} 種、"
            f"少なかったのは {sc['et_more']} 種。"
            + ("利得は GP に特有である。" if gp_specific else "利得は代理モデル一般について示されたもので、GP に特有とは言えない。"),
            f" A check added after the results had been seen: an untuned Extra Trees, refitted at each step and picking "
            f"its highest prediction, found {found[ET_STRATEGY]} against {found['gp_mean']} for the GP mean; the GP mean "
            f"found more for {sc['gp_mean_more']} seeds and fewer for {sc['et_more']}, so "
            + ("the gain is specific to the GP." if gp_specific else
               "the gain is shown for a surrogate model, not for the GP in particular.")))
    beyond = publication_verdict(rec)
    if beyond is not None:
        pub = rec["publications"]
        by = {x["strategy"]: x for x in pub["strategies"]}
        q, r = by[BO_REFERENCE], by[BASELINE]
        checks.append(L(
            ("もう一つの確認として、" if checks else "結果を見た後の確認として、") +
            f"目標 {pub['n_targets']} 個は {pub['n_target_publications']} 文献に由来する。目標を見つけた文献の数は平均で "
            f"GP + qLogNEI が {dec(q['publications_found_mean'])}、ランダム選択が {dec(r['publications_found_mean'])} で、"
            f"GP + qLogNEI の方が多かったのは {q['vs_random']['d_pos']} 種。"
            + ("優位は同じ文献の近傍を超えて及ぶ。" if beyond else "優位は同じ文献の近傍を超えては示されない。"),
            (" A second check: the" if checks else " A check added after the results had been seen: the") +
            f" {pub['n_targets']} targets come from {pub['n_target_publications']} publications: GP + qLogNEI found "
            f"targets in {dec(q['publications_found_mean'])} of them on average, random selection in "
            f"{dec(r['publications_found_mean'])}, and GP + qLogNEI reached more than random selection for "
            f"{q['vs_random']['d_pos']} seeds, so "
            + ("its advantage reaches beyond neighbours from the same publication." if beyond else
               "its advantage is not shown beyond neighbours from the same publication.")))
        above = sorted((x for x in pub["strategies"] if x["strategy"] not in (BO_REFERENCE, BASELINE)
                        and x["publications_found_mean"] > q["publications_found_mean"]),
                       key=lambda x: -x["publications_found_mean"])
        if above:
            names = BO_NAMES_JA if current_language() == "ja" else BO_NAMES_EN
            listed = L("、", ", ").join(f"{names[x['strategy']]} {dec(x['publications_found_mean'])}" for x in above)
            checks.append(L(
                f"結果を見た後に加えた注記：GP + qLogNEI が目標を見つけた文献の数（平均 {dec(q['publications_found_mean'])}）は、"
                f"{listed} より少なく、この判定はランダム選択との比較にとどまる。",
                f" Added after these results had been seen: GP + qLogNEI reached fewer target publications "
                f"({dec(q['publications_found_mean'])} on average) than {listed}, so this verdict compares it with "
                "random selection only."))
    return L(
        f"- {head} 鋳造材の硬さの回顧シミュレーション（文献にある {pool['n_candidates']} 組成、上位 {c['top_pct']:g}% が目標）"
        f"で、GP の代理モデルは {c['budget']} 回の実験までに平均 {found['gp_qlognei']} 個の目標を qLogNEI で、"
        f"{found['gp_mean']} 個を予測が最も高いものを常に選ぶことで見つけた。ランダム選択は {found['random']} 個で、"
        f"種ごとに対にすると（{n} 種）、GP + qLogNEI の方が多く見つけたのは {vs_random} 種。結果を見た後に加えた"
        f"領域規則のうち、{'；'.join(rules)}。"
        f"探索は上乗せにならなかった：予測が最も高いものを選ぶ方が qLogNEI より多く見つけたのは {ee['gp_mean_more']} 種、"
        f"少なかったのは {ee['qlognei_more']} 種（[図 4](#4-ベイズ最適化の回顧シミュレーション)）。{''.join(checks)}",
        f"- {head} In a retrospective simulation on cast-alloy hardness ({pool['n_candidates']} literature compositions, "
        f"the top {c['top_pct']:g}% as targets), a GP surrogate found on average {found['gp_qlognei']} targets within "
        f"{c['budget']} experiments with qLogNEI and {found['gp_mean']} by always picking the highest prediction, against "
        f"{found['random']} for random selection; paired by seed ({n} seeds), GP + qLogNEI found more than random "
        f"selection for {vs_random}. Of the domain rules added after the results had been seen, "
        f"{'; '.join(rules)}. Exploration added nothing on top: picking the highest prediction found more than qLogNEI "
        f"for {ee['gp_mean_more']} seeds and fewer for {ee['qlognei_more']} "
        f"([Figure 4](#4-retrospective-bayesian-optimization)).{''.join(checks)}")
