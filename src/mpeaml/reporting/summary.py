"""reports/summary.md, and the identifier tables that the notebooks check their inputs against."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from ..export import DATA_CITATION
from .text import (
    bullets, code, dec, figure_links, integer, md_table, missing, MISSING, num, pct, pm, r2_pm, report_file, REPORT_STEMS,
    scheme_text,
)
from .results import Results
from .header import header, section
from .data import conclusions_data
from .selection import conclusions_leakage, conclusions_model_selection
from .evaluation import conclusions_evaluation, cv_rho_text, rank_stats, rho_text
from .bo import summary_bo_lines
from .external import summary_external_section
from .joint import summary_joint_section
from .posthoc import (
    control_name, DEV_READINGS, holdout_limitation, indicative_limitation, reading, reading_text, READINGS, verdict,
)


def summary_rows(results: Results) -> list[dict]:
    rows = []
    for t in results.selected():
        info, s, e = t.info, t.selection, t.evaluation
        l1 = (e or {}).get("layer1") or {}
        ranks = (rank_stats(results, t) if t.evaluated else None) or {}
        rows.append({
            "task_id": code(t.task_id), "scope": code(t.scope),
            "records": f"{integer(info['eligibility_summary']['n_eligible'])} / {integer(info['split']['n_eligible_groups'])}"
            if info else MISSING,
            "selected": scheme_text(s["scheme_id"]) if s else MISSING,
            "cv": pm(s["cv_metrics"]["mae_mean"], s["cv_metrics"]["mae_std"]) if s else MISSING,
            "cv_r2": r2_pm(s["cv_metrics"]) if s else MISSING, "test_r2": dec(l1.get("test_r2")),
            "cv_improvement": pct(s["improvement_vs_floor_pct"]) if s else MISSING,
            "test": num(l1.get("test_mae")), "floor": f"{s['floor_control']} {num(l1.get('floor_mae_test'))}" if s else MISSING,
            "test_improvement": pct(l1.get("mae_improvement_vs_floor_pct")),
            "test_rho": rho_text(ranks.get("test_rho")), "cv_rho": cv_rho_text(ranks),
            "usable": MISSING if not t.evaluated else ("yes" if e["usable"] else "no"),
            "reading": reading_text(results, t),
        })
    return rows


SUMMARY_COLUMNS = (
    ("task_id", "task_id"), ("scope", "evaluation_scope"), ("records", "records / groups"),
    ("selected", "selected scheme"),
    ("cv", "CV MAE ± SD"), ("cv_r2", "CV R² ± SD"), ("cv_improvement", "CV improvement vs baseline"),
    ("test", "test MAE"), ("test_r2", "test R²"), ("floor", "baseline (test MAE)"),
    ("test_improvement", "test improvement vs baseline"), ("cv_rho", "CV Spearman ρ"), ("test_rho", "test Spearman ρ"),
    ("usable", "beats baseline (check fixed before testing)"), ("reading", "Reading (post-hoc)"),
)


VERDICT_SECTION = "Verdict (spec 2.3)"
VERDICT_COLUMNS = (
    ("task_id", "task_id"), ("strongest", "strongest control (CV MAE)"), ("cv", "CV MAE"),
    ("gain", "CV gain"), ("difference", "MAE difference, 95% paired interval"), ("dev", "development verdict"),
    ("reading", "test-side Reading"), ("verdict", "Verdict (README)"),
)


def verdict_rows(results: Results) -> list[dict]:
    """Per task: the development verdict (selection.json development_check), the test-side Reading and the
    README Verdict, the lower of the two."""
    rows = []
    for t in results.trained:
        v = verdict(results, t)
        dev, r = v["dev"], v["reading"]
        if dev is None:
            rows.append({"task_id": code(t.task_id), "dev": MISSING, "verdict": MISSING})
            continue
        low, high = dev["difference_ci"]
        key = v["key"]
        rows.append({
            "task_id": code(t.task_id),
            "strongest": f"{control_name(t, dev['strongest'])} {num(dev['strongest_cv_mae'])}",
            "cv": num(dev["cv_mae"]), "gain": pct(dev["improvement_pct"]),
            "difference": f"{num(dev['difference_mean'])} [{num(low)}, {num(high)}]"
            + (" (holds 0)" if v["indistinguishable"] else ""),
            "dev": DEV_READINGS[dev["verdict"]][1],
            "reading": MISSING if r.get("key") is None else READINGS[r["key"]][1],
            "verdict": MISSING if key is None else (READINGS["not_shown"][1] if key == "not_shown" else DEV_READINGS[key][1])
            + (" (CV only)" if v["cv_only"] and key != "not_shown" else ""),
        })
    return rows


def verdict_section(results: Results) -> list[str]:
    effect = results.cfg["modeling"]["dev_check"]["min_effect_pct"]
    boot = results.cfg["modeling"]["dev_check"]["bootstrap"]
    return section(VERDICT_SECTION, [
        bullets([
            (f"Development verdict (fixed before the 2.3 run; `train`, before the test set is opened): the gain of the "
             f"selected scheme's CV MAE over the strongest control in CV (the smallest CV MAE among the mean control, "
             f"the base control and, for tasks with a room-temperature reference, the scaled reference, all on the "
             f"selection partitions): at least {effect:g}% → usable, above 0 → indicative, otherwise → not better than a "
             f"simple baseline. Paired interval: the per-record MAE difference (strongest control − model, averaged over "
             f"the partitions), {boot['n']} resamples of compositions, seed {boot['seed']}; when it holds 0 the verdict "
             "carries “the difference is not distinguishable from zero”."),
            ("Test-side Reading: the rule of `reports/06_posthoc.md` (added after the 2.2 results, fixed before the "
             "2.3 run). README Verdict: the lower of the two; with no test reading (CV only), the development verdict."),
        ]), "",
        md_table(verdict_rows(results), VERDICT_COLUMNS),
    ])


def reading_overview(results: Results) -> str | None:
    """'5 tasks read on the test set, 1 exploratory (CV only)', from the Reading of each task."""
    keys = {t.task_id: reading(results, t)["key"] for t in results.evaluated}
    if not keys:
        return None
    on_test = [k for k, v in keys.items() if v in ("usable", "indicative")]
    cv_only = [k for k, v in keys.items() if v == "cv_only"]
    hidden = [k for k, v in keys.items() if v == "not_shown"]
    text = f"{len(on_test)} tasks read on the test set"
    if on_test:
        text += " (" + ", ".join(f"`{k}`" for k in on_test) + ")"
    if cv_only:
        text += f", {len(cv_only)} exploratory (CV only: " + ", ".join(f"`{k}`" for k in cv_only) + ")"
    if hidden:
        text += f", {len(hidden)} not shown (did not pass the check: " + ", ".join(f"`{k}`" for k in hidden) + ")"
    return text + "."


def conclusions_summary(results: Results) -> list[str]:
    """Overall conclusions and limitations (summary.md)."""
    out = []
    overview = reading_overview(results)
    if overview:
        out.append(overview)
    else:
        data = conclusions_data(results)
        if data:
            out.append(data[0])
    if results.trained:
        out.append(conclusions_model_selection(results)[0])
        out += [f"Effect of the split method (README figure 1): {text}"
                for text in conclusions_leakage(results)]
    if results.evaluated:
        out.append(conclusions_evaluation(results)[0])
        out += [line.removeprefix("- ") for line in indicative_limitation(results)]
        if any(reading(results, t)["key"] == "cv_only" for t in results.evaluated):
            out.append(holdout_limitation(results).removeprefix("- "))
    out.append(("Limits: the data are compiled from the literature, with systematic differences between publications "
                 "and a bias in alloy families (mainly 3d transition-metal and refractory systems). The test set is an "
                 "internal hold-out from the same data, not prospective validation. Development-side CV scores are not "
                 "independent test scores."))
    return out


def table_facts(results: Results) -> list[str]:
    """Facts about the README results table a reader would otherwise ask about: negative test R², and test
    MAE below CV MAE with its reasons."""
    readings = {t.task_id: reading(results, t) for t in results.evaluated}
    out = []
    negative = [t for t in results.evaluated if t.has_test and not missing(t.evaluation["layer1"].get("test_r2"))
                and float(t.evaluation["layer1"]["test_r2"]) < 0]
    if negative:
        listed = ", ".join(f"`{t.task_id}` ({dec(t.evaluation['layer1']['test_r2'])})" for t in negative)
        out.append(f"Test R² is negative for {listed}: the squared error exceeds the spread of those test values, "
                   "although the MAE beats the baseline.")
    below = [t for t in results.evaluated if t.has_test and readings[t.task_id]["key"] in ("usable", "indicative")
             and float(t.evaluation["layer1"]["test_mae"]) < float(t.selection["cv_metrics"]["mae_mean"])]
    if below:
        listed = ", ".join(f"`{t.task_id}`" for t in below)
        easier = [t for t in below if float(t.evaluation["layer1"]["floor_mae_test"]) < float(t.selection["floor_mae"])]
        fraction = " / ".join(f"{n - 1}/{n}" for n in sorted({t.selection["n_folds"] for t in below}))
        text = (f"Test MAE is below CV MAE for {listed}: the final model is trained on all development records (each "
                f"CV fit sees {fraction} of them)")
        if easier:
            text += ", and for " + ", ".join(f"`{t.task_id}`" for t in easier) + " the test set is easier for the baseline too"
        out.append(text + ".")
    return out


def summary_report(results: Results, figures: Mapping[str, Sequence[str]], created_at: str, report_commit: str | None) -> str:
    lines = header(results, "Summary", "summary", created_at, report_commit)
    lines += section("All steps at a glance", [
        md_table(summary_rows(results), SUMMARY_COLUMNS), "",
        ("_Records / groups: eligible records and their validation groups. Baseline: the floor control of "
          "selection (mean, or the reference value where the task has one); the README's strongest control can be "
          "stronger (`reports/06_posthoc.md`). Spearman ρ: descriptive, added after the first results "
          "(`reports/03_evaluation.md`). Units differ by task and are never averaged across tasks._"),
        *(["", *(f"- {fact}" for fact in table_facts(results))] if table_facts(results) else []),
    ])
    if results.trained:
        lines += verdict_section(results)
    selection_report = report_file("02_model_selection")
    lines += section("README figures", figure_links(figures, (
        ("readme_split", "Figure 1 How the split method changes the estimate (ratio to composition-grouped CV)"),
        ("readme_parity", "Figure 2 Predicted vs measured (parity; filled: test, hollow: development OOF)"),
        ("readme_selection", "Linked from Finding 3: retrospective candidate-selection simulation"),
    )) + [f"Box plots of the outer-fold MAE (models vs the floor) are in `{selection_report}`.", ""])
    lines += section("Conclusions and limitations", bullets(conclusions_summary(results)))
    lines += section("Candidate-selection simulation (retrospective)", bullets(summary_bo_lines(results)))
    lines += summary_external_section(results)
    lines += summary_joint_section(results)
    step_reports = ", ".join(f"`reports/{report_file(stem)}`" for stem in REPORT_STEMS if stem != "summary")
    lines += section("Next steps", bullets([
        f"Details of each step: {step_reports}.",
        "The display notebooks (`notebooks/`) read the same results and show figures with explanations.",
    ]))
    lines += section(IDENTITY_SECTION, [
        ("Each display notebook first checks this table against the files in `runs/` (`task_fingerprint` of "
          "`task.json`, `run_id` of `deliverables.json`) and stops on a mismatch."),
        "",
        md_table(identity_rows(results), IDENTITY_COLUMNS),
    ])
    lines += section(BO_IDENTITY_SECTION, [
        "Notebook 05 first checks this table against `run_id` and `task_fingerprint` of `runs/bo/<task_id>/bo.json`.",
        "",
        md_table(bo_identity_rows(results), BO_IDENTITY_COLUMNS),
    ])
    lines += [f"_Data source: {DATA_CITATION} (Apache-2.0)._", ""]
    return "\n".join(lines)


# Identity tables, read back by the notebooks.
IDENTITY_SECTION = "Identifiers for checking"
IDENTITY_COLUMNS = (("task_id", "task_id"), ("task_fingerprint", "task_fingerprint"), ("run_id", "run_id"),
                    ("config", "config"))
BO_IDENTITY_SECTION = "Identifiers for checking (BO)"
BO_IDENTITY_COLUMNS = (("task_id", "task_id"), ("task_fingerprint", "task_fingerprint"),
                       ("run_id", "run_id (bo)"), ("status", "status"))


def _section_lines(lines: list[str], title: str) -> list[str] | None:
    """The lines after the '## {title}' heading up to the next heading."""
    start = next((i for i, line in enumerate(lines) if line == f"## {title}"), None)
    if start is None:
        return None
    out = []
    for line in lines[start + 1:]:
        if line.startswith("## "):
            break
        out.append(line)
    return out


def bo_identity_rows(results: Results) -> list[dict]:
    """The BO run the reports describe; written to summary.md and read back by `read_bo_identity`."""
    bo = results.bo
    record = (bo.record if bo is not None and not bo.stale else None) or {}
    return [{"task_id": code(results.cfg["bo"]["task"]), "task_fingerprint": code(record.get("task_fingerprint")),
             "run_id": code(record.get("run_id")), "status": code(record.get("status"))}]


def read_bo_identity(path: str | Path) -> dict | None:
    """The row of the BO identity table of summary.md ({task_id, task_fingerprint, run_id,
    status}); None when the file or the section is missing (values shown as — become None)."""
    path = Path(path)
    if not path.is_file():
        return None
    body = _section_lines(path.read_text(encoding="utf-8").splitlines(), BO_IDENTITY_SECTION)
    if body is None:
        return None
    for line in body:
        if line.startswith("| `"):
            cells = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
            return {key: (None if cell == MISSING else cell) for (key, _), cell in zip(BO_IDENTITY_COLUMNS, cells)}
    return None


def identity_rows(results: Results) -> list[dict]:
    """One row per task: task_fingerprint (task.json), the evaluate run_id and the config of
    the report run. Written to summary.md and read back by `read_identity`."""
    run_id = (results.deliverables or {}).get("run_id")
    return [{"task_id": code(t.task_id), "task_fingerprint": code((t.info or {}).get("task_fingerprint")),
             "run_id": code(run_id), "config": code(results.cfg["config_name"])} for t in results.selected()]


def read_identity(path: str | Path) -> dict | None:
    """The identity table of summary.md as {"config", "run_id", "tasks": {task_id: fingerprint}};
    None when the file or the section is missing (values shown as — become None)."""
    path = Path(path)
    if not path.is_file():
        return None
    body = _section_lines(path.read_text(encoding="utf-8").splitlines(), IDENTITY_SECTION)
    if body is None:
        return None
    rows = []
    for line in body:
        if line.startswith("| `"):
            cells = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
            rows.append({key: (None if cell == MISSING else cell) for (key, _), cell in zip(IDENTITY_COLUMNS, cells)})
    if not rows:
        return None
    return {"config": rows[0]["config"], "run_id": rows[0]["run_id"],
            "tasks": {r["task_id"]: r["task_fingerprint"] for r in rows}}
