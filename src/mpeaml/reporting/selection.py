"""reports/02_model_selection.md: the nested-CV selection and the split-method sensitivity."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence

from ..selection import tuning_text
from .text import (
    bullets, code, dec, figure_links, integer, joined, md_table, MISSING, num, pct, pm, report_file, scheme_text,
    STATUS_TEXT, tx,
)
from .results import Results, TaskResult
from .header import header, section


# The tuning clause as train wrote it up to the committed results (code `c5bdc1d`): the number is the improvement
# of tuned on untuned, so "-3.207%" meant that tuning raised the MAE by 3.207%, while the words read as a fall.
OLD_TUNING_CLAUSE = re.compile(
    r"tuning LightGBM changed CV MAE by (\S+)% versus untuned \((?:more|not more) than (\S+)%\)")


def selection_reason(selection: Mapping) -> str:
    """The recorded reason of the selection (rule 7) for display. In reasons recorded with the old tuning
    clause, that clause is rewritten from the recorded improvement to say whether tuning lowered or raised the
    CV MAE; the rest of the reason and every number are unchanged."""
    effect = (selection.get("diagnostics") or {}).get("tuning_effect") or {}

    def rewrite(match: re.Match) -> str:
        gain = effect.get("improvement_pct")
        if gain is None and match.group(1) != "n/a":
            gain = float(match.group(1))
        return tuning_text(gain, float(match.group(2)))

    return OLD_TUNING_CLAUSE.sub(rewrite, selection["reason"])


def selection_rows(results: Results) -> list[dict]:
    """Table 1 of 02_model_selection.md: unified metrics and the selection per task."""
    rows = []
    for t in results.selected():
        if not t.trained:
            rows.append({"task_id": code(t.task_id), "status": t.pending_reason()})
            continue
        s = t.selection
        cv, stab = s["cv_metrics"], s["cv_stability"]
        rows.append({
            "task_id": code(t.task_id), "floor_control": s["floor_control"], "n_dev_records": integer(s["n_dev_records"]),
            "n_dev_groups": integer(s["n_dev_groups"]), "selected": scheme_text(s["scheme_id"]),
            "cv_mae": pm(cv["mae_mean"], cv["mae_std"]), "worst": num(stab["mae_max"]),
            "cv_r2": f"{dec(cv['r2_mean'])} ± {dec(cv['r2_std'])}", "oof_r2": dec(cv["oof_r2"]),
            "floor_mae": num(s["floor_mae"]), "improvement": pct(s["improvement_vs_floor_pct"]),
            "beat_floor_rate": dec(stab["beat_floor_rate"]), "grade": s["assessment"]["stability_grade"] or MISSING,
            "agreement": f"{dec(s['selection_agreement'])} ({s['n_reps']} sets)", "status": code(s["status"]),
        })
    return rows


SELECTION_COLUMNS = (
    ("task_id", "task_id"), ("floor_control", "floor_control"), ("n_dev_records", "n_dev_records"),
    ("n_dev_groups", "n_dev_groups"), ("selected", "selected"), ("cv_mae", "cv_mae ± sd"),
    ("worst", "worst_fold_mae"), ("cv_r2", "cv_r2 ± sd"), ("oof_r2", "oof_r2"), ("floor_mae", "floor_mae"),
    ("improvement", "improvement_vs_floor_pct"), ("beat_floor_rate", "beat_floor_rate"),
    ("grade", "stability_grade"), ("agreement", "selection_agreement"), ("status", "status"),
)


def _methods(selection: Mapping) -> dict:
    return ((selection or {}).get("split_sensitivity") or {}).get("methods") or {}


def _physics(t: TaskResult) -> dict[str, float]:
    table = t.table("physics_base_comparison")
    if table is None or table.empty:
        return {}
    return dict(zip(table["role"], table["cv_mae_mean"], strict=True))


def split_physics_rows(results: Results) -> list[dict]:
    """Table 2 of 02_model_selection.md: split-method ratios and the physics base comparison."""
    rows = []
    for t in results.trained:
        methods = _methods(t.selection)
        physics = _physics(t)
        best_mode = min((physics[k] for k in ("best_delta", "best_ratio") if k in physics), default=None)
        rows.append({
            "task_id": code(t.task_id), "scheme": scheme_text((t.selection.get("split_sensitivity") or {}).get("scheme_id")),
            "comp_key": num((methods.get("comp_key") or {}).get("mae")),
            **{key: dec((methods.get(m) or {}).get("ratio_to_comp_key")) for key, m in
               (("random", "random"), ("doi", "doi"), ("strict", "comp_key+doi"))},
            "base": num(physics.get("base_control")), "direct": num(physics.get("best_direct")), "delta_ratio": num(best_mode),
        })
    return rows


SPLIT_PHYSICS_COLUMNS = (
    ("task_id", "task_id"), ("scheme", "scheme diagnosed"), ("comp_key", "comp_key CV MAE"),
    ("random", "random KFold ratio (counterexample)"), ("doi", "doi ratio"),
    ("strict", "comp_key+doi ratio"),
    ("base", "Base control CV MAE"), ("direct", "best direct"),
    ("delta_ratio", "best delta / ratio"),
)


def _verdicts(t: TaskResult, name: str) -> Counter:
    table = t.table(name)
    if table is None or table.empty or "verdict" not in table.columns:
        return Counter()
    return Counter(v for v in table["verdict"] if v != "reference")


def split_ratios(results: Results, method: str) -> dict[str, float]:
    """Recorded ratio of one split method's CV MAE to the composition-grouped CV, per trained task."""
    out = {}
    for t in results.trained:
        value = (_methods(t.selection).get(method) or {}).get("ratio_to_comp_key")
        if value is not None:
            out[t.task_id] = float(value)
    return out


def conclusions_leakage(results: Results) -> list[str]:
    """The split-method conclusion of 02_model_selection.md (also shown by notebook 00)."""
    ratios, doi = split_ratios(results, "random"), split_ratios(results, "doi")
    strict = split_ratios(results, "comp_key+doi")
    if not ratios:
        return []
    ordered = sorted(ratios.items(), key=lambda kv: kv[1])
    listed = ", ".join(f"`{k}` {dec(v)}" for k, v in ordered)
    low, high = dec(min(ratios.values())), dec(max(ratios.values()))
    text = (f"The CV MAE of random KFold (the counterexample) was {low}–{high}× that of composition-grouped CV ("
             + listed + "). The further below 1, the more an ungrouped split flatters the score; how much depends on "
             "the task, and for some it is close to 1.")
    if doi or strict:
        parts = []
        if doi:
            above = f"{sum(v > 1 for v in doi.values())}/{len(doi)}"
            parts.append((f"grouping by publication (doi) gives {dec(min(doi.values()))}–{dec(max(doi.values()))}× "
                           f"(above 1 for {above} tasks)"))
        if strict:
            above = f"{sum(v > 1 for v in strict.values())}/{len(strict)}"
            parts.append((f"the strict version grouping by composition and publication (comp_key+doi) gives "
                           f"{dec(min(strict.values()))}–{dec(max(strict.values()))}× (above 1 for {above} tasks)"))
        text += (" The clearer finding is that alloys from publications the model has not seen are harder to "
                  "predict: " + "; ".join(parts) + ".")
    return [text + " This is an approximation with the final parameters fixed and is not used for selection."]


def conclusions_model_selection(results: Results) -> list[str]:
    """Conclusions of 02_model_selection.md (also shown by notebook 02)."""
    trained = results.trained
    if not trained:
        return ["No `train` results. Run `python -m mpeaml.train`."]
    tie = results.cfg["modeling"]["simple_tie_pct"]
    out = []
    selected = [t for t in trained if t.selection["status"] == "model_selected"]
    floor = [t for t in trained if t.selection["status"] != "model_selected"]
    listed = joined((f"`{t.task_id}` {scheme_text(t.selection['scheme_id'])}, CV MAE {num(t.selection['cv_metrics']['mae_mean'])} "
                      f"{t.unit} against {num(t.selection['floor_mae'])} for the {t.floor_control} control, "
                      f"{pct(t.selection['improvement_vs_floor_pct'])}") for t in selected)
    text = (f"A model more than {tie:g}% better than the floor was selected for {len(selected)}/{len(trained)} tasks ("
             + listed + ").")
    if floor:
        listed = joined(f"`{t.task_id}` ({tx(STATUS_TEXT.get(t.selection['status'], t.selection['status']))})"
                        for t in floor)
        text += (" The floor was selected for " + listed + ": not a program failure, but the conclusion that the "
                  "data do not support anything better than the simple prediction yet.")
    for task_id, meaning in (("e_exp", "the rule of mixtures (Base control)"),
                             ("ys_ht", "the Base control that uses the room-temperature value as it is")):
        t = results.tasks.get(task_id)
        if t is not None and t.trained:
            physics = _physics(t)
            better = t.selection["status"] == "model_selected"
            mae, base = num(t.selection["cv_metrics"]["mae_mean"]), num(physics.get("base_control"))
            text += (f" The selected scheme of `{task_id}` reached a CV MAE of {mae} {t.unit}, "
                      + ("better" if better else "not better") + f" than {meaning} at {base} {t.unit}.")
    out.append(text)
    out += conclusions_leakage(results)
    reps = sorted({t.selection["n_reps"] for t in trained})
    spread = joined(f"`{t.task_id}` SD {num(t.selection['cv_stability']['mae_sd'])}, worst {num(t.selection['cv_stability']['mae_max'])} {t.unit}"
                    for t in trained)
    text = f"MAE across folds of the selected schemes: {spread}. Fold sets: {joined(map(str, reps))}."
    if reps == [1]:
        text += " With repeats = 1, stability across partitions was not checked."
    sensitive = [t.task_id for t in trained if t.selection["n_reps"] > 1 and t.selection["selection_agreement"] <= 0.5]
    if sensitive:
        names = joined(f"`{s}`" for s in sensitive)
        text += (f" Selection agreement of half or less, so the choice is sensitive to the partition: {names} (the "
                  "data may not yet be enough to tell the schemes apart).")
    out.append(text)
    trees = Counter()
    for t in trained:
        trees += _verdicts(t, "tree_comparison")
    tuning = [t for t in trained if (t.selection["diagnostics"].get("tuning_effect") or {}).get("beyond_tie")]
    tuned_names = joined(f"`{t.task_id}`" for t in tuning)
    out.append((f"The three tree models (fold-by-fold against RF) were comparable {trees.get('comparable', 0)}, better "
        f"{trees.get('better', 0)} and worse {trees.get('worse', 0)} times. Nested tuning of LightGBM improved on the "
        f"untuned version by more than {tie:g}% for {len(tuning)}/{len(trained)} tasks"
        + (f" ({tuned_names})" if tuning else "")
        + "; without an improvement, the data do not support finer parameters."))
    versions = Counter()
    for t in trained:
        versions += _verdicts(t, "feature_version_comparison")
    monotone = [t for t in trained if (t.selection["diagnostics"].get("monotone") or {}).get("status") == "done"]
    mono_ok = [t for t in monotone if t.selection["diagnostics"]["monotone"].get("within_tie")]
    curve = {t.task_id: (t.selection["diagnostics"].get("learning_curve") or {}).get("status") for t in trained}
    still = [k for k, v in curve.items() if v == "still_decreasing"]
    drawn = [k for k, v in curve.items() if v in ("still_decreasing", "flat")]
    if not drawn:
        curve_text = " No learning curve was made (`learning_curve.enabled: false`, or it could not be computed)."
    else:
        still_names = joined(f"`{s}`" for s in still)
        curve_text = (f" Of the {len(drawn)} tasks with a learning curve, still decreasing: "
                       + (still_names + " (more data on new compositions would likely help)" if still else "none") + ".")
    out.append((f"Feature versions with descriptors against `original` (same model and mode): better {versions.get('better', 0)}, "
        f"comparable {versions.get('comparable', 0)}, worse {versions.get('worse', 0)}. Monotone constraints were "
        f"compared for {len(monotone)} tasks and cost at most {tie:g}% accuracy for {len(mono_ok)}.") + curve_text)
    out.append(("All of these are development-side scores, not independent test scores. The CV MAE used for selection "
                 "is optimistic for the chosen scheme, so generalization is checked once on the held-out test set in "
                 "`evaluate`."))
    return out


def model_selection_report(results: Results, figures: Mapping[str, Sequence[str]], created_at: str,
                           report_commit: str | None) -> str:
    lines = header(results, "02 Model selection and diagnostics", "selection", created_at,
                   report_commit)
    if any(t.selection["n_reps"] == 1 for t in results.trained):
        lines += ["> Includes results with repeats = 1: stability across partitions was not checked.", ""]
    lines += section("Unified metrics and selection", [
        md_table(selection_rows(results), SELECTION_COLUMNS), "",
        ("_CV metrics are the mean ± SD over all outer folds (sets × folds); Ridge and tuned LightGBM are scored by "
          "nested CV. worst_fold_mae is the MAE of the worst outer fold. Units differ by task and are never averaged "
          "across tasks._"),
    ])
    lines += section("Split methods and physics reference values", [
        md_table(split_physics_rows(results), SPLIT_PHYSICS_COLUMNS), "",
        ("_Ratios are relative to the MAE of composition-grouped CV (comp_key). Random KFold puts one composition in "
          "both training and validation: a **counterexample**, never used for selection._"),
    ])
    lines += section("Main figures", figure_links(figures, (
        ("readme_split", "Split sensitivity (ratio to composition-grouped CV)"),
    )))
    lines += section("Conclusions", bullets(conclusions_model_selection(results)))
    lines += section("Next steps", bullets([
        (f"Test evaluation: `reports/{report_file('03_evaluation')}`. Per-task figures are in "
          "`figures/02_model_selection/` (three tree models, selection stability, tuning process, parameters and "
          "error, learning curves, final_oof, MAE by group)."),
        ("Tables are in `runs/<task_id>/tables/` (stage_a_results, stability_table, assessment_table and others). To "
          "change the selection criteria, revise the selection rules and re-run `train`; do not swap models after "
          "reading the tables."),
    ]))
    return "\n".join(lines)
