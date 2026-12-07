"""reports/03_evaluation.md: the single test evaluation, SHAP and permutation importance."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from .. import hypotheses as hy
from ..features import COVERAGE_STATES
from .text import (
    bullets, code, counted, COVERAGE_ABBR, current_language, dec, FAMILY_TEXT, figure_links, integer, joined, md_table,
    MISSING, missing, num, pct, pm, r2_pm, report_file, scheme_text, share,
)
from .results import Results, TaskResult
from .header import header, section


def evaluation_rows(results: Results) -> list[dict]:
    """Table 1 of 03_evaluation.md: test metrics and usability per task."""
    rows = []
    for t in results.selected():
        if not t.evaluated:
            rows.append({"task_id": code(t.task_id), "scope": code(t.scope),
                         "usable": f"no ({t.pending_reason()})"})
            continue
        e, s = t.evaluation, t.selection
        l1, stab = e["layer1"], s["cv_stability"]
        usable = ("yes" if e["usable"] else
                  "no (" + "; ".join(e["not_usable_reasons"]) + ")")
        rows.append({
            "task_id": code(t.task_id), "floor_control": s["floor_control"], "scope": code(e["evaluation_scope"]),
            "selected": scheme_text(e["scheme_id"]), "n_test_groups": integer(l1["n_test_groups"]),
            "test_r2": dec(l1["test_r2"]), "test_mae": num(l1["test_mae"]), "test_rmse": num(l1["test_rmse"]),
            "cv": f"{pm(s['cv_metrics']['mae_mean'], s['cv_metrics']['mae_std'])} / {num(stab['mae_max'])}",
            "cv_r2": r2_pm(s["cv_metrics"]),
            "floor_mae_test": num(l1["floor_mae_test"]), "improvement": pct(l1["mae_improvement_vs_floor_pct"]),
            "groups": f"{integer(l1['n_groups_improved'])} / {integer(l1['n_test_groups'])}",
            "position": code(l1["test_position"]), "repro": e["repro_check"], "load": (e.get("load_check") or {}).get("status", MISSING),
            "usable": usable,
        })
    return rows


EVALUATION_COLUMNS = (
    ("task_id", "task_id"), ("floor_control", "floor_control"), ("scope", "evaluation_scope"), ("selected", "selected"),
    ("n_test_groups", "n_test_groups"), ("test_r2", "test_r2"), ("test_mae", "test_mae"), ("test_rmse", "test_rmse"),
    ("cv", "cv_mae ± sd / worst"), ("cv_r2", "cv_r2 ± sd"), ("floor_mae_test", "floor_mae_test"),
    ("improvement", "mae_improvement_vs_floor_pct"),
    ("groups", "n_groups_improved / n_test_groups"), ("position", "test_position"), ("repro", "repro_check"),
    ("load", "load_check"), ("usable", "beats baseline (check fixed before testing)"),
)


def locked_shap(t: TaskResult, n: int = 5) -> pd.DataFrame | None:
    """Top-n rows of shap_global for the locked scheme (None when it is a control)."""
    table = t.table("shap_global")
    if table is None or not t.evaluated or t.evaluation["shap"]["status"] != "done":
        return None
    part = table.loc[table["scheme_id"].eq(t.evaluation["scheme_id"])].sort_values("rank", kind="mergesort")
    return part.head(n)


def shap_rows(results: Results) -> list[dict]:
    """Table 2 of 03_evaluation.md: the locked scheme's top-5 inputs, direction and how many of
    the three tree models have each in their top 5."""
    rows = []
    for t in results.evaluated:
        top = locked_shap(t)
        if top is None:
            rows.append({"task_id": code(t.task_id), "unit": "—",
                         "top5": "no SHAP: the selected scheme is a control"})
            continue
        cells = [f"`{r.feature}` ({r.direction if isinstance(r.direction, str) else '·'}, {integer(r.n_tree_top5)}/3)"
                 for r in top.itertuples()]
        rows.append({"task_id": code(t.task_id), "unit": top["shap_unit"].iloc[0], "top5": ", ".join(cells)})
    return rows


SHAP_COLUMNS = (("task_id", "task_id"), ("unit", "SHAP unit"),
                ("top5", "top 5 inputs (direction, times in the top 5 of the three tree models)"))


RANK_TOP_SHARE = 0.10    # top share of the test records for the screening precision
MIN_RANK_RECORDS = 3


def _spearman(frame: pd.DataFrame) -> float | None:
    if len(frame) < MIN_RANK_RECORDS:
        return None
    rho = frame["actual"].astype(float).corr(frame["predicted"].astype(float), method="spearman")
    return None if pd.isna(rho) else float(rho)


def rank_stats(results: Results, t: TaskResult) -> dict | None:
    """Spearman ρ between predicted and measured values, from the saved predictions: on the test set,
    and per main CV fold of the development out-of-fold predictions (mean ± SD over the folds), plus
    the share of the top RANK_TOP_SHARE of the test records by prediction that are also in the top
    share by measurement. Descriptive only; added after the first results, not used by any check."""
    table = results.all_predictions()
    if table is None or not t.evaluated:
        return None
    part = table.loc[table["task_id"].eq(t.task_id)]
    out: dict = {}
    test = part.loc[part["prediction_source"].eq("test")]
    rho = _spearman(test)
    if rho is not None:
        k = max(1, int(round(RANK_TOP_SHARE * len(test))))
        top_pred = set(test.nlargest(k, "predicted")["record_id"])
        top_actual = set(test.nlargest(k, "actual")["record_id"])
        out.update(test_rho=rho, n_test=int(len(test)), top_k=k, top_hits=len(top_pred & top_actual))
    data = t.dataset()
    oof = part.loc[part["prediction_source"].eq("development_oof")]
    if data is not None and "cv_fold" in data and len(oof):
        folds = data.drop_duplicates("record_id").set_index("record_id")["cv_fold"]
        frame = oof.assign(fold=oof["record_id"].map(folds)).dropna(subset=["fold"])
        rhos = [r for r in (_spearman(g) for _, g in frame.groupby("fold", sort=True)) if r is not None]
        if rhos:
            out.update(cv_rho_mean=float(np.mean(rhos)),
                       cv_rho_sd=float(np.std(rhos, ddof=1)) if len(rhos) > 1 else None, n_folds=len(rhos))
    return out or None


def rho_text(value) -> str:
    return MISSING if value is None else f"{value:.2f}"


def cv_rho_text(stats: Mapping | None) -> str:
    if not stats or stats.get("cv_rho_mean") is None:
        return MISSING
    sd = stats.get("cv_rho_sd")
    return rho_text(stats["cv_rho_mean"]) + ("" if sd is None else f" ± {sd:.2f}")


def mixed_conditions(t: TaskResult) -> bool:
    """True when the task's records span more than one test temperature or test type."""
    data = t.dataset()
    if data is None:
        return False
    return any(c in data and data[c].nunique(dropna=True) > 1 for c in ("test_temperature", "test_type"))


def rank_rows(results: Results) -> list[dict]:
    rows = []
    for t in results.evaluated:
        stats = rank_stats(results, t) or {}
        rows.append({
            "task_id": code(t.task_id),
            "test": MISSING if stats.get("test_rho") is None else f"{rho_text(stats['test_rho'])} (n = {stats['n_test']})",
            "cv": cv_rho_text(stats) + (f" ({stats['n_folds']} folds)" if stats.get("n_folds") else ""),
            "top": MISSING if stats.get("top_k") is None else f"{stats['top_hits']} / {stats['top_k']}",
        })
    return rows


RANK_COLUMNS = (("task_id", "task_id"), ("test", "test Spearman ρ"),
                ("cv", "CV Spearman ρ, mean ± SD over the main folds"),
                ("top", f"top {RANK_TOP_SHARE:.0%} of the test set by prediction also in the top {RANK_TOP_SHARE:.0%} measured"))


def rank_section(results: Results) -> list[str]:
    """Section of 03_evaluation.md: how well the predictions rank the records (descriptive)."""
    if not results.evaluated:
        return []
    mixed = [t for t in results.evaluated if mixed_conditions(t)]
    lines = [md_table(rank_rows(results), RANK_COLUMNS), "",
             ("_Spearman ρ between predicted and measured values, computed from the saved predictions without "
              "retraining: once on the test set, and per fold of the main CV partition (development out-of-fold "
              "predictions), summarized as mean ± SD over the folds. A screening use ranks candidates rather than "
              "reading single values, so this is the number to look at for `hv`. Descriptive only: added after the "
              "first results and not used by any check or by the Reading._")]
    if mixed:
        names = joined(f"`{t.task_id}`" for t in mixed)
        lines += ["", (f"_{names}: the records span several test temperatures or test types, so ρ also counts ranking "
                       "across conditions (a hot test below a room-temperature one), which is not how these models "
                       "would be used to compare alloys._")]
    return section("Ranking (descriptive, added after the first results)", lines + [""])


def shap_cross_check(t: TaskResult) -> str | None:
    """The column ranked first by permutation importance and its mean |SHAP| rank in each tree
    comparison model (RF, ExtraTrees, LightGBM)."""
    perm = t.table("perm_importance")
    shap = t.table("shap_global")
    comparison = (t.selection or {}).get("comparison_schemes") or {}
    if perm is None or shap is None or not comparison:
        return None
    features = perm.loc[perm["kind"].eq("feature")].sort_values("rank", kind="mergesort")
    if features.empty:
        return None
    top = str(features["name"].iloc[0])
    ranks = []
    for name, comp in comparison.items():
        part = shap.loc[shap["scheme_id"].eq(comp["scheme_id"]) & shap["feature"].eq(top)]
        if not part.empty:
            ranks.append((name, int(part["rank"].iloc[0])))
    if not ranks:
        return None
    first = sum(rank == 1 for _, rank in ranks)
    listed = ", ".join(f"{name} {rank}" for name, rank in ranks)
    if first == len(ranks):
        verdict = f"SHAP agrees: `{top}` is first in all {len(ranks)} tree models"
    elif first:
        verdict = f"SHAP partly agrees: `{top}` is first in {first} of {len(ranks)} tree models"
    else:
        verdict = f"SHAP ranks `{top}` lower: it is first in none of the {len(ranks)} tree models"
    return (f"Cross-check: the main method is permutation importance with ALE for the direction. {verdict} "
            f"(mean |SHAP| rank: {listed}).")


def _below_floor_text(t: TaskResult) -> str:
    """'`ys` 182 vs 415 MPa': test MAE against the baseline's, for a task that did not beat it."""
    l1 = t.evaluation["layer1"]
    return f"`{t.task_id}` {num(l1['test_mae'])} vs {num(l1['floor_mae_test'])} {t.unit}"


def conclusions_evaluation(results: Results) -> list[str]:
    """Conclusions of 03_evaluation.md (also shown by notebook 03)."""
    evaluated = results.evaluated
    if not evaluated:
        return ["No `evaluate` results. Run `python -m mpeaml.evaluate`."]
    out = []
    usable = [t for t in evaluated if t.evaluation["usable"]]
    others = [t for t in results.selected() if t not in usable]
    listed = joined(f"`{t.task_id}` {scheme_text(t.evaluation['scheme_id'])}" for t in usable)
    text = f"Beat the baseline (check fixed before testing): {len(usable)}/{len(results.task_ids)}: " + listed + "."
    if others:
        listed = joined(f"`{t.task_id}` ({'; '.join(t.evaluation['not_usable_reasons']) if t.evaluated else t.pending_reason()})"
                        for t in others)
        text += " Did not pass the check: " + listed + "."
    out.append(text)
    tested = [t for t in evaluated if t.has_test]
    below = [t for t in tested if not t.evaluation["test"]["beats_floor"]]
    below_text = joined(_below_floor_text(t) for t in below)
    out.append((f"Of the {len(tested)} tasks with a test set, the test MAE did not fall below the floor for {len(below)}"
        + (" (" + below_text + ")" if below else "") + ". Even above the floor, whether a model can screen alloys "
        "depends on the error each property can tolerate."))
    if tested:
        positions = Counter(t.evaluation["test"]["test_position"] for t in tested)
        worse = [t.task_id for t in tested if t.evaluation["test"]["test_position"] == "worse_than_cv"]
        text = ("Placed in the distribution of the selected scheme's outer-fold MAE, the test MAE is within range for "
                 f"{positions.get('within_cv_range', 0)} tasks, above the largest for {positions.get('worse_than_cv', 0)} "
                 f"and below the smallest for {positions.get('better_than_cv', 0)}.")
        if worse:
            names = joined(f"`{w}`" for w in worse)
            text += (f" For the worse_than_cv tasks ({names}), look first at the alloy systems and input coverage of "
                      "the test groups.")
        odd = [t.task_id for t in tested if (t.evaluation.get("locked_stability") or {}).get("test_size_vs_folds") not in (None, "comparable")]
        if odd:
            names = joined(f"`{o}`" for o in odd)
            text += (f" Read this comparison with care for tasks whose number of test groups lies outside the range "
                      f"of the validation folds ({names}).")
        out.append(text)
    parts = []
    for t in tested:
        table = {r["coverage_status"]: r for r in t.evaluation["coverage_errors"]}
        cells = [f"{COVERAGE_ABBR[s]} {num(table[s]['mae'])} ({counted(table[s]['n_records'], 'record')})"
                 for s in COVERAGE_STATES if s in table and table[s]["n_records"]]
        parts.append(f"`{t.task_id}` " + ", ".join(cells))
    if parts:
        out.append(("Test MAE by input-coverage status: " + "; ".join(parts) + ". The coverage flags are warnings "
                     "only; no record was removed because of them."))
    top = []
    for t in evaluated:
        rows = locked_shap(t, 2)
        if rows is not None and len(rows):
            top.append(f"`{t.task_id}` " + ", ".join(f"`{f}`" for f in rows["feature"]))
    out.append((("Top SHAP inputs (out of fold, development only): " + "; ".join(top) + ". " if top else "")
                 + "SHAP describes associations in the model's predictions, not causal effects. Composition is "
                 "closed data (fractions sum to 1), so the SHAP of one element is not the effect of adding that "
                 "element alone."))
    exploratory = [t for t in evaluated if not t.has_test]
    names = joined(f"`{t.task_id}`" for t in exploratory)
    out.append((("The `exploratory_cv` tasks without a test set (" + names + ") have no independent test score, and their "
         "OOF results are not entered as test metrics. " if exploratory else "Every evaluated task has a test set. ")
        + "The test set is an internal hold-out from the same data, not prospective external validation."))
    return out


IMPORTANCE_FAMILY_COLUMNS = (("family", "family"), ("n_columns", "columns"),
                             ("value", "MAE increase mean ± SD"), ("positive", "mean − SD > 0"))
IMPORTANCE_FEATURE_COLUMNS = (("rank", "rank"), ("feature", "column"),
                              ("value", "MAE increase mean ± SD"), ("positive", "mean − SD > 0"),
                              ("direction", "effect direction (ALE)"),
                              ("status", "against the hypothesis library"))


NUMERICAL_ZERO = 1e-9   # |MAE increase| below this is rounding noise (a column the model does not use): shown as 0


def importance_value(mean, sd) -> str:
    """'2.25 ± 1.73'; rounding noise such as -7.11e-16 shows as 0."""
    def shown(v):
        return num(0.0 if not missing(v) and abs(float(v)) < NUMERICAL_ZERO else v)
    return f"{shown(mean)} ± {shown(sd)}"


def importance_rows(t: TaskResult, n: int = 10) -> tuple[list[dict], list[dict]]:
    """Family rows and the top-n single-column rows of one task (perm_importance.csv)."""
    table = t.table("perm_importance")
    if table is None or table.empty:
        return [], []
    items = {i.feature: i for i in hy.read_task(t.task_id, t.evaluation["importance"], t.table("feature_effects"))}
    families = table.loc[table["kind"].eq("family")].sort_values("rank", kind="mergesort")
    lang = current_language()
    yes, no = "yes", "no"
    fam_rows = [{"family": FAMILY_TEXT.get(r.name, {}).get(lang, r.name), "n_columns": integer(r.n_columns),
                 "value": importance_value(r.mean, r.sd), "positive": yes if str(r.positive) == "True" else no}
                for r in families.itertuples()]
    features = table.loc[table["kind"].eq("feature")].sort_values("rank", kind="mergesort").head(n)
    feat_rows = []
    for r in features.itertuples():
        item = items.get(r.name)
        direction = r.direction if isinstance(r.direction, str) else None
        if direction == "categorical" and item is not None:
            direction_text = " > ".join(sorted(item.levels, key=lambda k: -item.levels[k]))
        else:
            direction_text = hy.DIRECTION_TEXT.get(direction or "", {}).get(lang, MISSING)
        status = MISSING if item is None else hy.STATUS_TEXT[item.status] + (
            f" ({item.hypothesis.key})" if item.hypothesis is not None else "")
        feat_rows.append({"rank": integer(r.rank), "feature": code(r.name), "value": importance_value(r.mean, r.sd),
                          "positive": yes if str(r.positive) == "True" else no, "direction": direction_text,
                          "status": status})
    return fam_rows, feat_rows


def importance_section(results: Results, figures: Mapping[str, Sequence[str]]) -> list[str]:
    """Section of 03_evaluation.md: permutation importance, effect directions and hypotheses."""
    ready = [t for t in results.evaluated if importance_ready(t)]
    title = "Permutation importance and physical interpretation (hypotheses)"
    if not ready:
        return section(title, ["_No permutation-importance results (run `evaluate`)._"])
    first = ready[0].evaluation["importance"]
    lines = [
        ("For each model of the selected scheme's main folds, one column (or all columns of a family together) of "
          f"that fold's validation records was shuffled; the MAE increase was averaged over {first['n_repeats']} "
          f"shuffles and summarized as mean ± SD over {first['n_folds']} folds (in the target's unit). The effect "
          f"direction of the top {first['top_n']} columns comes from ALE of the final model on the development "
          "records (partial dependence per level for categories). The test set is not touched, and none of this is "
          "used for selection or the check."),
        "",
        ("Reading rules: correlated columns share importance, so families are read first and single columns support "
          "them. Only columns with mean − SD > 0 are interpreted, and a hypothesis is adopted only when the direction "
          "agrees with the hypothesis library. Columns without a library entry, or with the opposite "
          "direction, get no new mechanism; possible confounding is described instead."),
        "",
    ]
    for t in ready:
        fam_rows, feat_rows = importance_rows(t)
        scheme = scheme_text(t.evaluation["scheme_id"])
        lines += [f"### `{t.task_id}` ({t.unit}, {scheme})", ""]
        lines += [md_table(fam_rows, IMPORTANCE_FAMILY_COLUMNS), "", md_table(feat_rows, IMPORTANCE_FEATURE_COLUMNS), ""]
        lines += [bullets(task_interpretation(t)), ""]
        check = shap_cross_check(t)
        if check:
            lines += [check, ""]
        lines += figure_links(figures, (
            (f"perm_importance_{t.task_id}", f"{t.task_id} permutation importance (top 10 columns)"),
            (f"perm_families_{t.task_id}", f"{t.task_id} permutation importance by family")))
    lines += [f"**{hy.CLOSING['en']}**", "", "**Caveats:**"]
    lines += [bullets(importance_limitation(item) for item in first.get("limitations") or []), ""]
    refs = hy.reference_lines(k for t in ready for k in hy.cited_keys(
        t.task_id, t.evaluation["importance"], t.table("feature_effects")))
    if refs:
        lines += ["**References** (authors, year and DOI checked against Crossref):", "", bullets(refs), ""]
    return section(title, lines)


def importance_limitation(item: Mapping) -> str:
    """One recorded caveat of the importance results ({key, text}), by key, so results recorded
    with the earlier Japanese notes read in English too."""
    from ..importance import LIMITATION_TEXT

    return LIMITATION_TEXT.get(item.get("key"), item["text"])


def evaluation_report(results: Results, figures: Mapping[str, Sequence[str]], created_at: str,
                      report_commit: str | None) -> str:
    lines = header(results, "03 Test evaluation and interpretation", "evaluation", created_at,
                   report_commit)
    lines += section("Test scores and usability", [
        md_table(evaluation_rows(results), EVALUATION_COLUMNS), "",
        ("_The test set scored the selected scheme only, once. test_position says where the test MAE lies in the "
          "range of the outer-fold MAE._"),
    ])
    lines += section("SHAP clues", [
        md_table(shap_rows(results), SHAP_COLUMNS), "",
        ("_Direction: sign of the correlation between an input's value and its SHAP (· for categorical inputs). SHAP "
          "is an association in the predictions, not a causal effect._"),
    ])
    lines += section("Main figures", figure_links(figures, (
        ("readme_parity", "Predicted vs measured (parity; filled: test, hollow: development OOF, y=x)"),
        ("physics_baseline", "Young's modulus: rule of mixtures vs the final model (e_exp)"),
        ("shap_beeswarm", "SHAP beeswarm (selected scheme, out of fold)"),
        ("locked_floor_test", "Outer-fold and test MAE of the selected scheme and the floor"),
    )))
    lines += rank_section(results)
    lines += importance_section(results, figures)
    lines += section("Conclusions", bullets(conclusions_evaluation(results)))
    lines += section("Next steps", bullets([
        f"Example predictions: `reports/{report_file('04_prediction')}`. Model cards are in `reports/model_cards/`.",
        ("Tables: `runs/<task_id>/tables/` (test_predictions, large_errors, coverage_errors, shap_global and others) "
          "and `runs/deliverables.json`. Models and parameters are not changed after seeing the test results."),
    ]))
    return "\n".join(lines)


def importance_context(t: TaskResult) -> dict:
    """Values the hypothesis texts quote, all from recorded results."""
    imp = (t.evaluation or {}).get("importance") or {}
    l1 = (t.evaluation or {}).get("layer1") or {}
    improvement = l1.get("mae_improvement_vs_floor_pct") if t.has_test else (t.selection or {}).get("improvement_vs_floor_pct")
    groups = (t.info or {}).get("groups") or {}
    gap = imp.get("base_gap") or {}
    return {
        "improvement": pct(improvement), "n_records": integer(((t.info or {}).get("eligibility_summary") or {}).get("n_eligible")),
        "n_groups": integer(((t.info or {}).get("split") or {}).get("n_eligible_groups")),
        "largest": share(groups.get("largest_group_share")), "base_gap": gap or None,
        "group4_gap": (gap.get("element_sets") or {}).get("Hf-Nb-Ta-Ti-Zr"),
    }


def importance_ready(t: TaskResult) -> bool:
    imp = (t.evaluation or {}).get("importance") or {}
    return imp.get("status") == "done"


def task_interpretation(t: TaskResult, max_matched: int | None = None,
                        max_others: int | None = None) -> list[str]:
    imp = t.evaluation["importance"]
    return hy.interpret(t.task_id, t.unit, imp, t.table("feature_effects"), FAMILY_TEXT,
                        context=importance_context(t), max_matched=max_matched, max_others=max_others)
