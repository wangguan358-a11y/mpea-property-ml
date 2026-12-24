"""reports/05_bo.md: the retrospective candidate-selection simulation (random selection, surrogate ranking,
Bayesian optimization and domain rules), and Finding 3 of the README."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from ..bo_sim import (
    analytic_random, BASELINE, BO_REFERENCE, curve_table, ET_STRATEGY, reach_levels, reach_table, RULE_STRATEGIES,
)
from ..export import DATA_CITATION
from .text import (
    bullets, code, counted, current_language, dec, figure_links, integer, joined, L, md_table, MISSING, num,
    README_REPORT, report_file, share, tx,
)
from .results import Results
from .header import header, section


BO_NAMES = {"random": "random selection (baseline)",
            "gp_mean": "GP mean (exploitation only)",
            "gp_qlognei": "GP + qLogNEI (Bayesian optimization)",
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


def _targets(results: Results) -> pd.DataFrame:
    pool = results.bo.table("pool")
    return pool.loc[pool["is_top"].astype(str).eq("True")].sort_values(["y_oracle", "candidate_id"],
                                                                      ascending=[False, True], kind="mergesort")


# Notes on the sources of target compositions, written by the author after the results had been seen,
# from the publications' titles (the AlCoCrNi paper also from its full text, read on 2026-12-11); keyed by DOI.
# They describe the record, they remove nothing.
TARGET_SOURCE_NOTES = {
    "10.1016/j.jallcom.2018.11.057": ("source: 'Chemical evolution-induced strengthening on AlCoCrNi dual-phase "
                                      "high-entropy alloy with high specific strength' (J. Alloys Compd. 2019); "
                                      "checked against the paper: as-cast, as labelled, but measured by "
                                      "nanoindentation (11.6 GPa), not Vickers"),
    "10.1038/s41467-019-10533-1": "source: an informatics-guided alloy-screening study (Nat. Commun. 2019)",
}
# Sources whose value is not a Vickers hardness; the README says so where it names the hardest composition.
CHECK_SOURCES = frozenset(d for d, note in TARGET_SOURCE_NOTES.items() if "not Vickers" in note)


def _target_roles(results: Results, record_ids: str) -> set[str]:
    """Roles (dev / test) of the target's records in the prediction task of the same property."""
    t = results.tasks.get(results.bo.task_id)
    data = None if t is None else t.dataset()
    if data is None or "role" not in data.columns:
        return set()
    ids = {x for x in str(record_ids).split(";") if x}
    return set(data.loc[data["record_id"].astype(str).isin(ids), "role"].astype(str))


def bo_target_rows(results: Results) -> list[dict]:
    """Table 3 of 05_bo.md: every composition of the target set, highest first, with notes: shared
    publications, records in the hold-out test set of the prediction task, and source notes."""
    top = _targets(results)
    per_doi = pd.Series([d for v in top["dois"] for d in str(v).split(";") if d]).value_counts()
    n_targets, task_id = len(top), results.bo.task_id
    rows = []
    for r in top.itertuples():
        dois = [d for d in str(r.dois).split(";") if d]
        notes = []
        if int(r.n_records) == 1:
            notes.append("single record")
        shared = max((int(per_doi[d]) for d in dois), default=0)
        if shared > 1:
            notes.append(f"{shared} of {n_targets} targets from this publication")
        if "test" in _target_roles(results, r.record_ids):
            notes.append(f"in the `{task_id}` test set")
        notes += [TARGET_SOURCE_NOTES[d] for d in dois if d in TARGET_SOURCE_NOTES]
        rows.append({"candidate_id": code(r.candidate_id), "comp_key": code(r.comp_key), "y_oracle": num(r.y_oracle),
                     "n_records": integer(r.n_records), "doi": joined(dois, MISSING), "note": "; ".join(notes) or MISSING})
    return rows


BO_TARGET_COLUMNS = (("candidate_id", "candidate_id"), ("comp_key", "comp_key"), ("y_oracle", "y_oracle"),
                     ("n_records", "n_records"), ("doi", "doi"), ("note", "note"))


SURROGATES = ("gp_mean", BO_REFERENCE, ET_STRATEGY)


def reach(results: Results) -> pd.DataFrame | None:
    """When each strategy reached the two hardest compositions of the pool (bo_sim.reach_table), from the
    recorded trajectories; None without a completed run."""
    bo = results.bo
    if bo is None or not bo.completed:
        return None
    return reach_table(bo.table("trajectories"), reach_levels(bo.table("pool")), bo.record["config"]["budget"])


def reach_rows(results: Results) -> list[dict]:
    table = reach(results)
    rows = []
    for name in results.bo.record["config"]["strategies"]:
        part = table.loc[table["strategy"].eq(name)].set_index("level")
        row = {"strategy": bo_name(name)}
        for level in part.index:
            row[f"{level}_share"] = share(part.loc[level, "share_reached"])
            row[f"{level}_n"] = integer(part.loc[level, "n_median_reached"])
        rows.append(row)
    return rows


def reach_columns(results: Results) -> list[tuple[str, str]]:
    table, budget = reach(results), results.bo.record["config"]["budget"]
    unit = results.cfg["tasks"][results.bo.task_id]["unit"]
    values = table.drop_duplicates("level").set_index("level")["value"]
    names = {"max": "pool maximum", "second": "second highest"}
    out = [("strategy", "strategy")]
    for level, value in values.items():
        label = f"{names[level]} ({num(value)} {unit})"
        out += [(f"{level}_share", f"{label}: seeds reaching it by {budget}"),
                (f"{level}_n", f"{label}: experiment of the median best")]
    return out


def reach_conclusion(results: Results) -> list[str]:
    """Which strategy reached the hardest composition first (median curve), and why a rule's success is one
    ordering repeated over the seeds rather than independent successes."""
    table = reach(results)
    if table is None or table.empty:
        return []
    top = table.loc[table["level"].eq("max")]
    reached = top.dropna(subset=["n_median_reached"]).sort_values("n_median_reached", kind="mergesort")
    unit = results.cfg["tasks"][results.bo.task_id]["unit"]
    value = num(top["value"].iloc[0])
    if reached.empty:
        text = f"No strategy's median best value reached the pool maximum ({value} {unit}) within the budget."
    else:
        listed = joined(f"{bo_name(r.strategy)} at experiment {int(r.n_median_reached)}" for r in reached.itertuples())
        text = f"Median best value reaching the pool maximum ({value} {unit}): {listed}; the others never did."
    rules = [s for s in RULE_STRATEGIES if s in set(top["strategy"])]
    if rules:
        text += (f" A rule orders the pool once and only its {results.bo.record['config']['n_init']} random initial "
                 "designs differ between seeds, so a rule reaching a composition in many seeds is one ordering repeated, "
                 "not many independent successes.")
    return [text + " Added after the first results had been seen (descriptive only)."]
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
    by_records = ", ".join(f"{v} with {counted(k, 'record')}" for k, v in pool["candidates_by_records"].items())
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
    """The domain-rule strategies of the run (added after the first results, logged in change_log)."""
    rules = record.get("rules") or {}
    if not rules:
        return []
    listed = joined(f"`{s}`: `{r['column']}`, {r['order']}" for s, r in rules.items())
    return [(f"Domain rules (added on {RULE_DATE} after the results above had been seen; see change_log): {listed}. "
             "After the shared initial designs each picks the remaining candidate by its rule, one at a time; ties go "
             "to the smaller `candidate_id`. Al fraction: Kao et al. 2009; low VEC favours BCC: Guo et al. 2011.")]


RULE_DATE = "2026-12-05"


def et_lines(record: Mapping) -> list[str]:
    """The Extra Trees strategy of the run (added later the same day, logged in change_log)."""
    p = record.get("et_params")
    if not p:
        return []
    return [(f"Extra Trees surrogate `{ET_STRATEGY}` (added later on {RULE_DATE}, with every result above already "
             f"seen; see change_log): the untuned Extra Trees of `modeling.et_params` ({p['n_estimators']} "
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
                     f"selection: d > 0 for {counted(best['d_pos'], 'seed')}, d = 0 for {best['d_zero']}, d < 0 for "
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
    out += reach_conclusion(results)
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
                    f"selection. Paired by seed, the rule minus {BO_NAMES_EN[BO_REFERENCE]}: d > 0 for "
                    f"{counted(d['d_pos'], 'seed')}, d = 0 for {d['d_zero']}, d < 0 for {d['d_neg']} "
                    f"(mean {dec(d['d_mean'])})."))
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
             f"{dec(r['publications_found_mean'])}; paired by seed, d > 0 for {counted(d['d_pos'], 'seed')}, d = 0 for "
             f"{d['d_zero']}, d < 0 for {d['d_neg']}. Follow-ups (targets found from a publication in which a target "
             f"had already been found): {dec(q['followups_mean'])} against {dec(r['followups_mean'])}. "
             + ("GP + qLogNEI reached more publications for a majority of seeds, so its advantage reaches beyond "
                "same-publication neighbours." if verdict else
                "GP + qLogNEI did not reach more publications for a majority of seeds, so its advantage is not shown "
                "beyond same-publication neighbours."))]


def bo_report(results: Results, figures: Mapping[str, Sequence[str]], created_at: str, report_commit: str | None) -> str:
    lines = header(results, "05 Retrospective candidate-selection simulation",
                   "bo", created_at, report_commit)
    lines += [("> A simulation of choosing, one step at a time, which alloy to test next, with the alloys already in the "
                "data as candidates. The \"experimental result\" of a chosen candidate is its measured value in the data: "
                "no new experiment or new alloy. Random selection is the baseline; the strategies rank the candidates by "
                "a surrogate model (GP or Extra Trees), by Bayesian optimization (GP + qLogNEI) or by a domain rule. The "
                f"two domain rules and the Extra Trees surrogate were added on {RULE_DATE}, after the first results had "
                "been seen (post-hoc; see change_log)."), ""]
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
    lines += section("Table 2 Hardest compositions reached", [
        md_table(reach_rows(results), reach_columns(results)), "",
        ("_Seeds reaching it: share of seeds whose best value reached the composition within the budget. Experiment "
         "of the median best: the first experiment at which the median best value over the seeds (figure, panel b) "
         "reached it; — if never. Added after the first results had been seen (descriptive only)._"),
    ])
    lines += section("Table 3 Target set", [
        md_table(bo_target_rows(results), BO_TARGET_COLUMNS), "",
        ("_Many top compositions rest on a single publication's value and may carry measurement or curation errors; "
          "all are listed, none removed. Notes on the sources were added after the results had been seen._"),
    ])
    lines += section("Main figures", figure_links(figures, (
        ("readme_selection", "Retrospective candidate selection: targets found and best value so far"),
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
        "The target set includes extreme values from single records; they are kept in Table 3.",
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
    """Inputs of the selection-simulation figure and figures/05_bo/ from the recorded BO tables; None without a result."""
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


BO_NAMES_JA = {"random": "ランダム選択", "gp_mean": "GP の予測値順", "gp_qlognei": "GP + qLogNEI",
               "rule_al": "Al 含有量順（事後）", "rule_low_vec": "VEC の低い順（事後）", "et_mean": "Extra Trees の予測値順（事後）"}


README_SELECTION_FIGURE = "figures/readme/fig3_selection_simulation.png"
CLOSE_PUBLICATIONS = 1.5     # surrogates within this many target publications of the Al rule read as "close"
SUBJECT_NAMES_EN = {"random": "random selection", "rule_al": "the Al-first rule", "rule_low_vec": "the low-VEC rule"}


def _subject(plain: Mapping[str, str], strategy: str) -> str:
    """A strategy as the subject of a Finding 3 sentence: 'the Al-first rule' / 'GP + qLogNEI'; in Japanese the
    name with a space before the particle only after Latin letters ('GP + qLogNEI は', 'Al 含有量順は')."""
    if current_language() == "ja":
        name = plain[strategy]
        return name + (" " if name[-1:].isascii() else "")
    return SUBJECT_NAMES_EN.get(strategy, plain[strategy])


def finding3_numbers(results: Results) -> dict | None:
    """The values Finding 3 quotes, all from the recorded BO result; None without a completed run or
    without the strategies it compares (random, the GP mean, GP + qLogNEI and the Al rule)."""
    bo = results.bo
    if bo is None or not bo.completed:
        return None
    rec = bo.record
    need = ("random", "gp_mean", BO_REFERENCE, "rule_al")
    if any(bo.strategy(s) is None for s in need):
        return None
    found = {s["strategy"]: float(s["n_top_found_mean"]) for s in rec["strategy_summary"]}
    pubs = {p["strategy"]: float(p["publications_found_mean"])
            for p in (rec.get("publications") or {}).get("strategies", [])}
    table = reach(results) if bo.table("trajectories") is not None and bo.table("pool") is not None else None
    top = None if table is None else table.loc[table["level"].eq("max")].set_index("strategy")
    second = None if table is None else table.loc[table["level"].eq("second")].set_index("strategy")
    surrogates = [s for s in SURROGATES if s in found]
    return {
        "rec": rec, "found": found, "pubs": pubs, "surrogates": surrogates,
        "n_target_publications": (rec.get("publications") or {}).get("n_target_publications"),
        "y_max": float(rec["pool"]["y_max"]),
        "reach_n": {} if top is None else {s: (None if pd.isna(v) else int(v))
                                           for s, v in top["n_median_reached"].items()},
        "y_second": None if second is None or second.empty else float(second["value"].iloc[0]),
        "reach_second": {} if second is None else {s: (None if pd.isna(v) else int(v))
                                                    for s, v in second["n_median_reached"].items()},
        "ee": rec.get("explore_vs_exploit") or {},
        "unit": results.cfg["tasks"][bo.task_id]["unit"],
    }


def _pool_value_note(results: Results, value: float | None = None) -> tuple[bool, bool]:
    """(single record, not a Vickers value) for the composition of the pool at `value` (default: the hardest),
    from the n_records and dois columns of the pool table; (False, False) when the table lacks them."""
    pool = results.bo.table("pool")
    if pool is None or not {"y_oracle", "n_records", "dois"} <= set(pool.columns):
        return False, False
    y = pool["y_oracle"].to_numpy(dtype=float)
    value = y.max() if value is None else value
    top = pool.loc[abs(y - value) < 1e-9]
    if top.empty:
        return False, False
    single = len(top) == 1 and int(top["n_records"].iloc[0]) == 1
    dois = {d for v in top["dois"] for d in str(v).split(";") if d}
    return single, bool(dois & CHECK_SOURCES)


def finding3_parts(results: Results) -> dict | None:
    """Finding 3 in the current README language: the headline (without "Finding 3:"), the setting and the
    points (targets found; publications and the hardest composition; the value of exploration, without a final
    period). Every number is recorded; None without a completed run. Used by the README and reports/summary.md."""
    v = finding3_numbers(results)
    if v is None:
        return None
    rec, found, pubs, unit = v["rec"], v["found"], v["pubs"], v["unit"]
    c, pool = rec["config"], rec["pool"]
    names = BO_NAMES_JA if current_language() == "ja" else BO_NAMES_EN
    plain = {k: x.replace("（事後）", "").replace(" (post-hoc)", "") for k, x in names.items()}
    best = max(v["surrogates"], key=found.get)
    model = "Extra Trees" if best == "et_mean" else "GP"      # the Japanese headline names the best surrogate
    gain_over_rule = found[best] > found["rule_al"]
    ranked = sorted((s for s in v["surrogates"] if s in pubs), key=lambda s: -pubs[s])
    gap = None if not ranked or "rule_al" not in pubs else pubs[ranked[0]] - pubs["rule_al"]
    shown = ranked[:1] + ["rule_al"]
    close = gap is not None and gap <= CLOSE_PUBLICATIONS
    if gain_over_rule and close:
        title = L(f"{model} で候補を順位づけるとランダム選択を大きく上回るが、出典文献数で比べると単純なルールとの差は小さい。",
                  "Ranking candidates with a surrogate model beats random picking; counted by source publication, its "
                  "lead over a one-line metallurgical rule is small.")
    elif gain_over_rule:
        title = L(f"{model} で候補を順位づけると、ランダム選択も単純なルールも上回る。",
                  "Ranking candidates with a surrogate model beats both random picking and a one-line metallurgical "
                  "rule.")
    else:
        title = L(f"{model} で候補を順位づけるとランダム選択より良いが、単純なルールは上回らない。",
                  "Ranking candidates with a surrogate model beats random picking but not a one-line metallurgical "
                  "rule.")
    setting = L(
        f"鋳造材の硬さを対象に、過去データを用いて行ったシミュレーション（文献の実測値を実験結果とみなし、{pool['n_candidates']} "
        f"組成から最も硬い {pool['K_actual']} 組成を {c['budget']} 回の試行で探す。{c['n_seeds']} シード）。",
        f"Retrospective simulation on cast-alloy hardness: {pool['n_candidates']} literature compositions, the top "
        f"{pool['K_actual']} as targets, {c['budget']} experiments, {c['n_seeds']} seeds.")
    points = [L(
        f"見つけた上位組成の数（平均）：GP の予測値が最も高いものを常に選ぶと {dec(found['gp_mean'])}、Al 含有量の多い順に選ぶと "
        f"{dec(found['rule_al'])}、ランダム選択では {dec(found['random'])}。",
        f"Targets found on average: always testing the GP's highest prediction {dec(found['gp_mean'])}, the "
        f"highest-Al-first rule {dec(found['rule_al'])}, random selection {dec(found['random'])}.")]
    second = []
    if gap is not None:
        listed = L("、", ", ").join(f"{plain[s]} {dec(pubs[s])}" + L(" 件", "") for s in shown)
        total = v["n_target_publications"]
        sources = f"上位 {pool['K_actual']} 組成の出典は全 {total} 文献"
        if gap <= 0:
            second.append(L(f"出典文献数で比べると、Al 含有量順はモデルによる順位づけと同じか、それを上回った（{listed}。{sources}）。",
                            f"By source publication the Al rule reached as many as the surrogates ({listed}, of {total})."))
        elif close:
            second.append(L(f"出典文献数で比べると、Al 含有量順との差は最大でも {dec(gap, 1)} 件分にとどまる（{listed}。"
                            f"{sources}）。",
                            f"By source publication the lead over the Al rule shrinks to {dec(gap, 1)} or less ({listed}, "
                            f"of {total})."))
        else:
            second.append(L(f"出典文献数で比べても、モデルによる順位づけが上回る（{listed}。{sources}）。",
                            f"By source publication the surrogates stay ahead ({listed}, of {total})."))
    reach_n = v["reach_n"]
    reached = sorted((n, s) for s, n in reach_n.items() if n is not None)
    single, check = _pool_value_note(results)
    second_note = _pool_value_note(results, v["y_second"]) if v["y_second"] is not None else (False, True)
    reached_second = sorted((n, s) for s, n in v["reach_second"].items() if n is not None)
    if check and reached_second and not second_note[1]:
        # The hardest value of the pool is not a Vickers hardness: the sentence follows the second-highest
        # composition, and says why the hardest one is left out (reach table, level "second").
        seeds = c["n_seeds"]
        n_first, s_first = reached_second[0]
        note = L("、レコード 1 件", ", a single record") if second_note[0] else ""
        alloy = L(f"2 番目に硬い合金（{num(v['y_second'])} {unit}{note}）",
                  f"the second-hardest alloy ({num(v['y_second'])} {unit}{note})")
        if len(reached_second) > 1:
            n_next, s_next = reached_second[1]
            first, after = _subject(plain, s_first), _subject(plain, s_next)
            head = L(f"「それまでの最良値」の {seeds} シード中央値で比べると、{alloy}に最も早く到達したのは {first}だった"
                     f"（{n_first} 回目。{after}は {n_next} 回目）。",
                     f"Judged by the median of the {seeds} seeds' best values, {first} reached {alloy} first, "
                     f"by experiment {n_first} ({after} by experiment {n_next});")
        else:
            first = _subject(plain, s_first)
            head = L(f"「それまでの最良値」の {seeds} シード中央値で比べると、{alloy}に到達したのは {first}だけだった（{n_first} 回目）。",
                     f"Judged by the median of the {seeds} seeds' best values, only {first} reached {alloy}, "
                     f"by experiment {n_first};")
        second.append(head + L(f"最も硬い {num(v['y_max'])} {unit} はビッカースではなくナノインデンテーションで測った値なので、"
                               "ここでは比べない。",
                               f" the hardest value ({num(v['y_max'])} {unit}) was measured by nanoindentation, not "
                               "Vickers, so it is left out of this comparison."))
    elif reached:
        n_first, s_first = reached[0]
        note = ""
        if single:
            note = L("、レコード 1 件で、ビッカースではなくナノインデンテーションで測った値" if check else "、レコード 1 件",
                     ", a single record, measured by nanoindentation, not Vickers" if check else ", a single record")
        alloy = L(f"最も硬い合金（{num(v['y_max'])} {unit}{note}）", f"the hardest alloy ({num(v['y_max'])} {unit}{note})")
        seeds = c["n_seeds"]
        if s_first == "rule_al" and all(reach_n.get(s) is None for s in v["surrogates"]):
            second.append(L(f"「それまでの最良値」の {seeds} シード中央値で比べると、{alloy}に到達したのは Al 含有量順だけだった（{n_first} 回目）。",
                            f"Judged by the median of the {seeds} seeds' best values, only the Al rule reached {alloy}, "
                            f"by experiment {n_first}."))
        else:
            second.append(L(f"「それまでの最良値」の {seeds} シード中央値で比べると、{alloy}に最も早く到達したのは {_subject(plain, s_first)}だった"
                            f"（{n_first} 回目）。",
                            f"Judged by the median of the {seeds} seeds' best values, {plain[s_first]} reached {alloy} "
                            f"first, by experiment {n_first}."))
    if second:
        points.append(L("", " ").join(second))
    ee = v["ee"]
    if ee.get("gp_mean_more", 0) > ee.get("qlognei_more", 0):
        points.append(L(f"qLogNEI による探索を加えても、GP の予測値順に選ぶだけの場合を上回らなかった（{dec(found[BO_REFERENCE])} 組成）。"
                        "この結果が示すのは、GP による順位づけを小規模なクローズドループ実験で試す価値があるという点までであり、"
                        "ベイズ最適化の有効性を示すものではない",
                        f"qLogNEI's exploration added nothing over the plain ranking ({dec(found[BO_REFERENCE])} "
                        "targets), so this supports a small closed-loop test, not a claim that Bayesian optimization "
                        "pays off"))
    else:
        points.append(L(f"qLogNEI の探索は、GP の予測値順に選ぶだけの場合と同等以上だった（{dec(found[BO_REFERENCE])} 組成）",
                        f"qLogNEI's exploration did at least as well as the plain ranking ({dec(found[BO_REFERENCE])} "
                        "targets)"))
    return {"title": title, "setting": setting, "points": points}


def readme_bo_finding(results: Results) -> str:
    """Finding 3 of the README summary: a headline with the setting, then three points: the targets found by
    the surrogate ranking, the Al rule and random selection; the target publications and who reached the hardest
    composition (by the median of the seeds' best values, with a note when it rests on a single record; the
    second-highest composition when the hardest value is not a Vickers hardness, CHECK_SOURCES); and
    whether exploration (qLogNEI) added anything. The wording follows the recorded comparisons; every number
    is recorded."""
    parts = finding3_parts(results)
    if parts is None:
        head = L("**発見 3：過去データを用いた候補選択のシミュレーション。**", "**Finding 3: retrospective candidate selection.**")
        return L(f"- {head} 結果がない（`python -m mpeaml.bo`）。", f"- {head} No result (`python -m mpeaml.bo`).")
    report = README_REPORT["05_bo"]
    links = L(f"（[図]({README_SELECTION_FIGURE})、[詳細]({report})、英語）",
              f" ([figure]({README_SELECTION_FIGURE}), [details]({report}))")
    head = L(f"**発見 3：{parts['title']}**", f"**Finding 3: {parts['title']}**")
    *points, last = parts["points"]
    lines = [f"- {head} {parts['setting']}", *(f"  - {p}" for p in points), f"  - {last}{links}{L('。', '.')}"]
    return "\n".join(lines)


def summary_bo_lines(results: Results) -> list[str]:
    """The candidate-selection bullets of reports/summary.md: the same headline and points as Finding 3 of
    the README, so the two cannot differ; without a completed run, the reason."""
    parts = finding3_parts(results)
    if parts is None:
        return conclusions_bo(results)[:1]
    *points, last = parts["points"]
    return [f"{parts['title']} {parts['setting']}", *points, f"{last}."]
