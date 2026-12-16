"""Step reports, all figures and the README blocks.

    python -m mpeaml.report [--update-readme] [--external-only | --joint-only] [--predictions CSV] [--config FILE]
                            [--tasks TASK ...]

Reads the results of prepare / train / evaluate / predict / bo / posthoc / joint / external, draws every
figure into figures/, writes reports/01_data.md ... 08_joint.md and summary.md
(English) and renders the model cards from the recorded results (reports/model_cards/). With
--update-readme only the generated blocks (results, bo_finding, external_finding, literature, figures,
learned, limitations, external_limitation and, with a current joint result, joint_limitation) of README.md
(English) and README-日本語.md (Japanese) are
rewritten, and only when the results and the working tree are committed: it stops with an error when
code_commit is unrecorded or the git working tree has uncommitted changes. It also stops when the
external validation is registered but has no current result, or when that result was not made after
the commit that added the registration (docs/design_decisions.md, External validation (EV1)).

--external-only writes the outputs of the external validation alone: reports/07_external.md, its
figures (figures/07_external/ and figures/readme/fig4_external_validation.png), the External validation
section of reports/summary.md (replaced in place) and, with --update-readme, the external_finding and
external_limitation blocks of the READMEs; every other report, figure and block is left as it is. It
needs only the runs/ and models/ of the locked task.

--joint-only writes the outputs of the joint evaluation alone: reports/08_joint.md, figures/08_joint/,
the Joint evaluation section of reports/summary.md (replaced in place) and, with --update-readme, the
joint_limitation block of the READMEs. It does not touch the external validation, so it does not check
its state; the other refusals of --update-readme apply.

No new analysis or metric is computed; the only file read besides CSV / JSON is development.joblib,
for the trial table of the final LightGBM tuning (figures of the tuning process).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from . import paths, plots
from .cli import base_parser, close_logging, setup_logging, timed
from .config import ConfigError, resolve_config, select_tasks
from .export import model_card
from .external import archived_reason, is_ancestor, REGISTRATION_FILE, registration_commit
from .fileio import CODE_COMMIT_ENV, code_commit, git_code_commit, now_iso, read_joblib, working_tree_changes
from .importance import FAMILY_LABELS
from .models import is_control
from .reporting import (
    README_FILES,
    REPORT_STEMS,
    ReadmeBlockError,
    Results,
    al_fraction,
    bo_figure_inputs,
    bo_report,
    data_report,
    evaluation_report,
    EXTERNAL_SECTION,
    external_figure_inputs,
    external_report,
    external_state,
    JOINT_FIGURE_DIR,
    JOINT_SECTION,
    joint_figure_inputs,
    joint_report,
    joint_state,
    final_oof_panels,
    group_mae_panels,
    importance_panels,
    learning_curve_panels,
    load_results,
    locked_floor_panels,
    model_selection_report,
    outer_fold_panels,
    posthoc_report,
    parity_panels,
    phase_map,
    prediction_panels,
    prediction_report,
    readme_blocks,
    readme_commit,
    readme_external_finding,
    readme_external_limitation,
    readme_joint_limitation,
    readme_physics_inputs,
    readme_split_tables,
    readme_language,
    replace_section,
    report_file,
    selection_stability_panels,
    shap_panels,
    split_panels,
    summary_external_section,
    summary_joint_section,
    summary_report,
    task_frames,
    tensile_records,
    tree_panels,
    update_readme_blocks,
    write_report,
)
from .tuning import TUNED_PARAMS

log = logging.getLogger("mpeaml.report")  # not __name__: it is "__main__" under `python -m`

FIGURE_DIRS = ("01_data", "02_model_selection", "03_evaluation", "04_prediction", "05_bo", "07_external", "08_joint",
               "readme")
# Figures linked from the README (figures/readme/), numbered in README order; the physics-baseline figure of
# e_exp is in figures/03_evaluation/.
README_FIGURES = {"readme_split": "fig1_split_sensitivity", "readme_parity": "fig2_parity",
                  "readme_selection": "fig3_selection_simulation", "readme_external": "fig4_external_validation"}
EXTERNAL_FIGURE_DIR = "07_external"
EXTERNAL_README_BLOCKS = ("external_finding", "external_limitation")
JOINT_README_BLOCK = "joint_limitation"


class FigureWriter:
    """Saves figures under figures/<folder>/ and remembers their ROOT-relative paths by key."""

    def __init__(self, root: Path):
        self.root = root
        self.written: dict[str, list[str]] = {}

    def clear(self, keep: Iterable[Path] = ()) -> int:
        """Remove the PNGs of the managed folders (regenerated in full on every run), except `keep`."""
        keep = {Path(k).resolve() for k in keep}
        removed = 0
        for folder in FIGURE_DIRS:
            for png in (self.root / folder).glob("*.png"):
                if png.resolve() in keep:
                    continue
                png.unlink()
                removed += 1
        return removed

    def external_files(self) -> list[Path]:
        """The figures of the external validation: figures/07_external/ and the README figure of Finding 4."""
        return [*sorted((self.root / EXTERNAL_FIGURE_DIR).glob("*.png")),
                self.root / "readme" / f"{README_FIGURES['readme_external']}.png"]

    def put(self, key: str, folder: str, name: str, figs) -> None:
        figs = [figs] if not isinstance(figs, list) else figs
        rels = []
        for i, fig in enumerate(figs, 1):
            file = f"{name}.png" if len(figs) == 1 else f"{name}_p{i}.png"
            path = plots.save_figure(fig, self.root / folder / file)
            rels.append(paths.rel_to_root(path))
        if rels:
            self.written[key] = rels


def tuning_trials(task) -> dict | None:
    """Trials of the final LightGBM tuning on the main folds (locked or comparison scheme)
    from development.joblib; None when absent."""
    path = paths.run_dir(task.task_id) / "development.joblib"
    if not path.is_file():
        return None
    selection = task.selection
    sid = selection["scheme_id"] if selection["scheme_id"].startswith("LightGBM_tuned") else \
        selection["comparison_schemes"]["LightGBM"]["scheme_id"]
    entry = read_joblib(path).get("final_tuning", {}).get(sid)
    if entry is None or entry["trials"] is None:
        return None
    space = entry["tuning"].get("search_space") or {}
    return {"task_id": task.task_id, "unit": task.unit, "scheme_id": sid, "trials": pd.DataFrame(entry["trials"]),
            "threshold": entry["tuning"].get("threshold"),
            "log_params": [p for p, spec in space.items() if isinstance(spec, Mapping) and spec.get("log")]}


def data_figures(results: Results, out: FigureWriter, per_page: int, palette: Mapping[str, str]) -> None:
    units, rt = results.units(), results.cfg["data"]["rt_range"]
    frames = task_frames(results)
    if frames:
        out.put("a1_target_distributions", "01_data", "a1_target_distributions",
                plots.fig_target_distributions(frames, units))
        temperature = {t: frames[t] for t in ("ys", "uts_t", "elong_t") if t in frames}
        if temperature:
            out.put("a2_condition_scatter", "01_data", "a2_condition_scatter", plots.fig_condition_scatter(temperature, units))
        out.put("a3_composition_vs_target", "01_data", "a3_composition_vs_target",
                plots.fig_composition_vs_target(frames, units, palette, per_page=per_page))
        hv, ys = frames.get("hv"), frames.get("ys")
        if hv is not None or ys is not None:
            out.put("a4_descriptors_vs_target", "01_data", "a4_descriptors_vs_target",
                    plots.fig_descriptors_vs_target(hv, ys, phase_map(results), rt, units))
            out.put("a5_al_fraction", "01_data", "a5_al_fraction", plots.fig_al_fraction(hv, ys, al_fraction(results), rt, units))
    if results.records() is not None:
        out.put("a6_ys_vs_elongation", "01_data", "a6_ys_vs_elongation", plots.fig_ys_vs_elongation(tensile_records(results)))
    dev = task_frames(results, dev_only=True)
    if "ys_ht" in results.tasks:
        out.put("b1_reference_rt", "01_data", "b1_reference_rt", plots.fig_reference_rt(dev.get("ys_ht")))
    if "e_exp" in results.tasks:
        out.put("b2_physics_rom_e", "01_data", "b2_physics_rom_e", plots.fig_physics_rom(dev.get("e_exp")))
    if dev:
        out.put("b4_dev_relations", "01_data", "b4_dev_relations", plots.fig_dev_relations(dev, units, palette, per_page))


def selection_figures(results: Results, out: FigureWriter, per_page: int, palette: Mapping[str, str]) -> None:
    if not results.trained:
        return
    folder = "02_model_selection"
    out.put("outer_fold_mae", folder, "outer_fold_mae", plots.fig_outer_fold_mae(outer_fold_panels(results), per_page))
    out.put("tree_comparison", folder, "tree_comparison", plots.fig_tree_comparison(tree_panels(results), per_page))
    out.put("selection_stability", folder, "selection_stability",
            plots.fig_selection_stability(selection_stability_panels(results), per_page))
    trials = [t for t in (tuning_trials(task) for task in results.trained) if t is not None]
    if trials:
        out.put("tuning_trials", folder, "tuning_trials", plots.fig_tuning_trials(trials, per_page))
        out.put("param_error", folder, "param_error", plots.fig_param_error(trials, TUNED_PARAMS["LightGBM"], per_page))
    out.put("learning_curve", folder, "learning_curve", plots.fig_learning_curve(learning_curve_panels(results), per_page))
    out.put("final_oof", folder, "final_oof", plots.fig_final_oof(final_oof_panels(results), palette, per_page))
    out.put("group_mae", folder, "group_mae", plots.fig_group_mae(group_mae_panels(results), per_page))
    out.put("split_sensitivity", folder, "split_sensitivity", plots.fig_split_mae(split_panels(results), per_page))


def evaluation_figures(results: Results, out: FigureWriter, per_page: int) -> None:
    if not results.evaluated:
        return
    folder = "03_evaluation"
    predictions = prediction_panels(results)
    if predictions:
        out.put("pred_vs_actual", folder, "pred_vs_actual", plots.fig_pred_vs_actual(predictions, per_page))
        out.put("residuals", folder, "residuals", plots.fig_residuals(predictions, per_page))
    out.put("locked_floor_test", folder, "locked_floor_test", plots.fig_locked_floor_test(locked_floor_panels(results), per_page))
    shap = shap_panels(results)
    out.put("shap_importance", folder, "shap_importance", plots.fig_shap_importance(shap, per_page))
    out.put("shap_beeswarm", folder, "shap_beeswarm", plots.fig_shap_beeswarm(shap, per_page))
    out.put("shap_dependence", folder, "shap_dependence", plots.fig_shap_dependence(shap, per_page))
    out.put("shap_tree_agreement", folder, "shap_tree_agreement", plots.fig_shap_tree_agreement(shap, per_page))
    for panel in importance_panels(results):                      # one pair of figures per task
        task_id = panel["task_id"]
        out.put(f"perm_importance_{task_id}", folder, f"perm_importance_{task_id}", plots.fig_perm_importance(panel))
        out.put(f"perm_families_{task_id}", folder, f"perm_importance_groups_{task_id}",
                plots.fig_perm_families(panel, FAMILY_LABELS))


def bo_figures(results: Results, out: FigureWriter) -> None:
    """The selection-simulation figure (linked from Finding 3) and figures/05_bo/, when the BO run completed."""
    inputs = bo_figure_inputs(results)
    if inputs is None:
        return
    out.put("readme_selection", "readme", README_FIGURES["readme_selection"], plots.fig_bo_retrospective(**inputs["fig4"]))
    out.put("bo_pool", "05_bo", "bo_pool_distribution", plots.fig_bo_pool_distribution(**inputs["pool"]))
    out.put("bo_paired", "05_bo", "bo_paired_difference", plots.fig_bo_paired(**inputs["paired"]))
    out.put("bo_paired_reference", "05_bo", "bo_paired_difference_qlognei",
            plots.fig_bo_paired(**inputs["paired_reference"]))
    out.put("bo_lengthscales", "05_bo", "bo_lengthscales", plots.fig_bo_lengthscales(**inputs["lengthscales"]))


def external_figures(results: Results, out: FigureWriter) -> None:
    """figures/07_external/ and the README figure linked from Finding 4, when there is a current external
    result."""
    inputs = external_figure_inputs(results)
    if inputs is None:
        return
    out.put("external_parity", EXTERNAL_FIGURE_DIR, "parity",
            plots.fig_external_parity(inputs["alloys"], inputs["main"], inputs["unit"]))
    out.put("external_errors", EXTERNAL_FIGURE_DIR, "errors_by_coverage",
            plots.fig_external_errors(inputs["alloys"], inputs["unit"]))
    out.put("readme_external", "readme", README_FIGURES["readme_external"], plots.fig_external_validation(**inputs))


def joint_figures(results: Results, out: FigureWriter) -> None:
    """figures/08_joint/residual_pairs.png, when there is a current joint result."""
    panels = joint_figure_inputs(results)
    if panels is None:
        return
    out.put("joint_residuals", JOINT_FIGURE_DIR, "residual_pairs", plots.fig_joint_residuals(panels))


def readme_figures(results: Results, out: FigureWriter) -> None:
    if results.trained:
        out.put("readme_split", "readme", README_FIGURES["readme_split"],
                plots.fig_readme_split_sensitivity(readme_split_tables(results)))
    if results.evaluated:
        out.put("readme_parity", "readme", README_FIGURES["readme_parity"], plots.fig_parity(parity_panels(results)))
    if "e_exp" in results.tasks and results.tasks["e_exp"].evaluated:
        inputs = readme_physics_inputs(results)
        out.put("physics_baseline", "03_evaluation", "physics_baseline", plots.fig_readme_physics_baseline(**inputs))


def make_figures(results: Results) -> dict[str, list[str]]:
    """Every figure; returns ROOT-relative paths by figure key."""
    out = FigureWriter(paths.figures_dir())
    archived = external_state(results) == "archived"
    removed = out.clear(keep=out.external_files() if archived else ())
    if removed:
        log.info("removed %d figure(s) of the previous report run (regenerated in full)", removed)
    if archived:
        log.info("the figures of the archived external validation are kept as they are")
    per_page = int(results.cfg["report"]["tasks_per_page"])
    palette = results.palette()
    with timed(log, "figures 01_data"):
        data_figures(results, out, per_page, palette)
    with timed(log, "figures 02_model_selection"):
        selection_figures(results, out, per_page, palette)
    with timed(log, "figures 03_evaluation"):
        evaluation_figures(results, out, per_page)
    if results.predictions is not None:
        figs = plots.fig_predictions(results.predictions, results.units(), per_page)
        if figs:
            out.put("predictions", "04_prediction", "predictions", figs)
    readme_figures(results, out)
    with timed(log, "figures 05_bo"):
        bo_figures(results, out)
    external_figures(results, out)
    joint_figures(results, out)
    log.info("wrote %d figure file(s) to figures/", sum(len(v) for v in out.written.values()))
    return out.written


def card_inputs(t) -> tuple[SimpleNamespace, Mapping, SimpleNamespace]:
    """The inputs of export.model_card rebuilt from the recorded files of one evaluated task
    (task.json, selection.json, evaluation.json and the development records): the card in
    reports/ comes from the same records as the card evaluate wrote into models/<task_id>/."""
    e, scheme = t.evaluation, t.selection["scheme"]      # the locked scheme with its parameters
    task = SimpleNamespace(task_id=t.task_id, info=t.info, selection=t.selection, scheme=scheme, dev=t.dev(),
                           locked_is_control=is_control(scheme))
    ctx = SimpleNamespace(config_name=e["config_name"], run_id=e["run_id"], code_commit=e["code_commit"],
                          created_at=e["created_at"])
    return task, e, ctx


def write_model_cards(results: Results) -> list[Path]:
    """reports/model_cards/<task_id>.md for every evaluated task."""
    written = []
    folder = paths.reports_dir() / "model_cards"
    for t in results.evaluated:
        task, evaluation, ctx = card_inputs(t)
        target = folder / f"{t.task_id}.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(model_card(task, evaluation, ctx, results.cfg), encoding="utf-8", newline="\n")
        written.append(target)
    return written


def readme_update_problems(root: Path, results: Results, report_commit: str | None) -> list[str]:
    """Why the README blocks must not be written now: the code commit is unrecorded
    (ROOT outside git, or results made outside git) or comes from MPEAML_CODE_COMMIT outside a git
    checkout (Docker), the results come from uncommitted code, or
    the git working tree has uncommitted or untracked changes. Empty when the update may go ahead."""
    problems = []
    if report_commit is None:
        problems.append("code_commit is unrecorded: the repository root is not the top level of a git repository "
                        "(or git is not installed)")
    elif git_code_commit(root) is None:
        problems.append(f"the repository root is not a git checkout (code_commit {report_commit} comes from "
                        f"{CODE_COMMIT_ENV}, e.g. in Docker): the README is updated only from a git checkout")
    deliverables = results.deliverables
    if deliverables is not None and not deliverables.get("code_commit"):
        problems.append("code_commit of the evaluate results (runs/deliverables.json) is unrecorded: they were made "
                        "outside git; re-run from a committed checkout")
    commit = readme_commit(results, report_commit)
    if commit and commit.endswith("-dirty"):
        problems.append(f"the results were made from uncommitted code (code_commit {commit}); commit, then re-run")
    changes = working_tree_changes(root) if report_commit is not None else None
    if changes:
        shown = ", ".join(changes[:5]) + (", ..." if len(changes) > 5 else "")
        problems.append(f"the git working tree has {len(changes)} uncommitted change(s) ({shown}); commit or stash them "
                        "first")
    return problems


def external_update_problems(root: Path, results: Results, check_git: bool = True) -> list[str]:
    """Why the README must not be written from the external validation now: it is registered but
    has no current result, or (with check_git) the registration is not committed or the result's
    code_commit is unrecorded, dirty or not a descendant of the commit that added the registration
    (git log --diff-filter=A, git merge-base --is-ancestor). Empty when not registered or disabled."""
    state = external_state(results)
    if state in ("archived", "disabled", "not_registered"):
        return []
    if state != "current":
        why = "; ".join(results.external.stale) or "`python -m mpeaml.external` has not run since the registration"
        return [f"the external validation is registered ({REGISTRATION_FILE}) but has no current result ({why}): "
                "run `python -m mpeaml.external` first"]
    if not check_git:
        return []
    registered = registration_commit(root)
    if registered is None:
        return [f"{REGISTRATION_FILE} is not committed: commit the registration before the evaluation"]
    made = results.external.record.get("code_commit")
    if not made or made.endswith("-dirty"):
        return [f"the external result was made from {'uncommitted code' if made else 'an unrecorded commit'} "
                f"(code_commit {made}); commit, then re-run `python -m mpeaml.external`"]
    if is_ancestor(registered, made, root) is not True:
        return [f"the external result (code_commit {made[:12]}) was not made after the registration commit "
                f"{registered[:12]} (git merge-base --is-ancestor): re-run `python -m mpeaml.external` from a "
                "descendant of the registration commit"]
    return []


def update_problems(results: Results, commit: str | None, check_git: bool) -> list[str]:
    """readme_update_problems (with check_git) and external_update_problems."""
    problems = readme_update_problems(paths.ROOT, results, commit) if check_git else []
    return problems + external_update_problems(paths.ROOT, results, check_git)


def run(cfg: Mapping, task_ids: Iterable[str] | None = None, *, update_readme: bool = False,
        predictions: str | Path | None = None, check_git: bool = True) -> dict:
    """Figures, the reports, model cards and (optionally) the README blocks. With update_readme,
    nothing is written when readme_update_problems (with check_git; the CLI always checks) or
    external_update_problems finds a reason not to update the README."""
    task_ids = select_tasks(cfg, task_ids)
    results = load_results(cfg, task_ids, predictions)
    created, commit = now_iso(), code_commit(paths.ROOT)
    if update_readme:
        problems = update_problems(results, commit, check_git)
        if problems:
            raise ReadmeBlockError("--update-readme refused: " + "; ".join(problems))
    log.info("report: %d task(s); prepared %d, trained %d, evaluated %d; predictions %s; bo %s", len(task_ids),
             len(results.selected(lambda t: t.prepared)), len(results.trained), len(results.evaluated),
             results.predictions_file or "none",
             "none" if results.bo.record is None else ("stale" if results.bo.stale else results.bo.status))
    for problem in results.bo.stale:
        log.warning("bo results not used: %s", problem)
    for problem in results.posthoc_stale:
        log.warning("posthoc results not used: %s", problem)
    log_external(results)
    log_joint(results)
    figures = make_figures(results)
    builders = {
        "01_data": data_report, "02_model_selection": model_selection_report, "03_evaluation": evaluation_report,
        "04_prediction": prediction_report, "05_bo": bo_report, "06_posthoc": posthoc_report,
        "07_external": external_report, "08_joint": joint_report, "summary": summary_report,
    }
    assert tuple(builders) == REPORT_STEMS
    if external_state(results) == "archived":
        del builders["07_external"]          # the committed report of the archived validation is kept as it is
    reports = [write_report(paths.reports_dir() / report_file(stem), build(results, figures, created, commit))
               for stem, build in builders.items()]
    cards = write_model_cards(results)
    log.info("wrote %s and %d model card(s)", ", ".join(paths.rel_to_root(p) for p in reports), len(cards))
    changed = None
    if update_readme:
        changed = False
        for lang, name in README_FILES.items():           # README.md (English), README-日本語.md
            with readme_language(lang):
                blocks = readme_blocks(results, figures, created, commit)
            updated = update_readme_blocks(paths.ROOT / name, blocks)
            log.info("%s blocks %s", name, "updated" if updated else "unchanged")
            changed = changed or updated
    return {"figures": figures, "reports": reports, "model_cards": cards, "readme_changed": changed}


def log_joint(results: Results) -> None:
    state = joint_state(results)
    log.info("joint evaluation: %s", state.replace("_", " "))
    for problem in results.joint.stale if results.joint is not None else []:
        log.warning("joint results not used: %s", problem)
    if state != "current":
        log.info("the README joint_limitation block is left as it is (no current joint result)")


def log_external(results: Results) -> None:
    state = external_state(results)
    log.info("external validation: %s", state.replace("_", " "))
    if state == "stale":
        for problem in results.external.stale:
            log.warning("external results not used: %s", problem)


def run_external(cfg: Mapping, task_ids: Iterable[str] | None = None, *, update_readme: bool = False,
                 check_git: bool = True) -> dict:
    """The outputs of the external validation alone (--external-only): reports/07_external.md, its figures,
    the External validation section of reports/summary.md and, with update_readme, the external_finding
    and external_limitation blocks of the READMEs. Other reports, figures and blocks are not touched, so
    this needs only the runs/ and models/ of the locked task. The refusals of run() apply."""
    task_ids = select_tasks(cfg, task_ids)
    archived = archived_reason(cfg)
    if archived:
        raise ReadmeBlockError(f"--external-only refused: the external validation is {archived}; its committed "
                               "report, figures and README blocks are kept as they are")
    results = load_results(cfg, task_ids)
    created, commit = now_iso(), code_commit(paths.ROOT)
    if update_readme:
        problems = update_problems(results, commit, check_git)
        if problems:
            raise ReadmeBlockError("--update-readme refused: " + "; ".join(problems))
    log_external(results)
    out = FigureWriter(paths.figures_dir())
    old = [*(out.root / EXTERNAL_FIGURE_DIR).glob("*.png"), out.root / "readme" / f"{README_FIGURES['readme_external']}.png"]
    for png in old:
        png.unlink(missing_ok=True)
    external_figures(results, out)
    reports = [write_report(paths.reports_dir() / report_file("07_external"),
                            external_report(results, out.written, created, commit))]
    summary = paths.reports_dir() / report_file("summary")
    if summary.is_file():
        text = summary.read_text(encoding="utf-8")
        reports.append(write_report(summary, replace_section(text, EXTERNAL_SECTION, summary_external_section(results))))
    else:
        log.warning("%s is missing: its External validation section is not written (run the full report)",
                    paths.rel_to_root(summary))
    log.info("wrote %s and %d external figure file(s)", ", ".join(paths.rel_to_root(p) for p in reports),
             sum(len(v) for v in out.written.values()))
    changed = None
    if update_readme:
        changed = False
        for lang, name in README_FILES.items():
            with readme_language(lang):
                blocks = {"external_finding": readme_external_finding(results),
                          "external_limitation": readme_external_limitation(results)}
            assert tuple(blocks) == EXTERNAL_README_BLOCKS
            updated = update_readme_blocks(paths.ROOT / name, blocks)
            log.info("%s external blocks %s", name, "updated" if updated else "unchanged")
            changed = changed or updated
    return {"figures": out.written, "reports": reports, "readme_changed": changed}


def run_joint(cfg: Mapping, task_ids: Iterable[str] | None = None, *, update_readme: bool = False,
              check_git: bool = True) -> dict:
    """The outputs of the joint evaluation alone (--joint-only): reports/08_joint.md, figures/08_joint/, the
    Joint evaluation section of reports/summary.md and, with update_readme, the joint_limitation block of the
    READMEs (only with a current joint result). Other reports, figures and blocks are not touched. The external
    validation is not touched either, so its state is not checked; readme_update_problems (with check_git)
    still applies."""
    task_ids = select_tasks(cfg, task_ids)
    results = load_results(cfg, task_ids)
    created, commit = now_iso(), code_commit(paths.ROOT)
    if update_readme:
        problems = readme_update_problems(paths.ROOT, results, commit) if check_git else []
        if problems:
            raise ReadmeBlockError("--update-readme refused: " + "; ".join(problems))
    log_joint(results)
    out = FigureWriter(paths.figures_dir())
    for png in (out.root / JOINT_FIGURE_DIR).glob("*.png"):
        png.unlink()
    joint_figures(results, out)
    reports = [write_report(paths.reports_dir() / report_file("08_joint"),
                            joint_report(results, out.written, created, commit))]
    summary = paths.reports_dir() / report_file("summary")
    if summary.is_file():
        text = summary.read_text(encoding="utf-8")
        reports.append(write_report(summary, replace_section(text, JOINT_SECTION, summary_joint_section(results))))
    else:
        log.warning("%s is missing: its Joint evaluation section is not written (run the full report)",
                    paths.rel_to_root(summary))
    log.info("wrote %s and %d joint figure file(s)", ", ".join(paths.rel_to_root(p) for p in reports),
             sum(len(v) for v in out.written.values()))
    changed = None
    if update_readme:
        changed = False
        for lang, name in README_FILES.items():
            with readme_language(lang):
                text = readme_joint_limitation(results)
            if text is None:
                continue
            updated = update_readme_blocks(paths.ROOT / name, {JOINT_README_BLOCK: text})
            log.info("%s joint block %s", name, "updated" if updated else "unchanged")
            changed = changed or updated
    return {"figures": out.written, "reports": reports, "readme_changed": changed}


def main(argv: list[str] | None = None) -> int:
    parser = base_parser("report", "Step reports, figures and the README blocks.")
    parser.add_argument("--update-readme", action="store_true",
                        help="rewrite the generated blocks of README.md and README-日本語.md; refused "
                             "when code_commit is "
                             "unrecorded or the git working tree has uncommitted changes")
    parser.add_argument("--predictions", default=None,
                        help="predict output to summarize (default: predictions/example_predictions.csv)")
    only = parser.add_mutually_exclusive_group()
    only.add_argument("--external-only", action="store_true",
                      help="write only the outputs of the external validation: reports/07_external.md, its "
                           "figures, the External validation section of reports/summary.md and, with "
                           "--update-readme, the external_finding and external_limitation README blocks")
    only.add_argument("--joint-only", action="store_true",
                      help="write only the outputs of the joint evaluation: reports/08_joint.md, figures/08_joint/, "
                           "the Joint evaluation section of reports/summary.md and, with --update-readme, the "
                           "joint_limitation README block")
    args = parser.parse_args(argv)
    setup_logging("report", args.log_level)
    try:
        return _main(args)
    finally:
        close_logging()


def _main(args) -> int:
    try:
        cfg = resolve_config(args.config)
        task_ids = select_tasks(cfg, args.tasks)
    except ConfigError as exc:
        log.error("%s", exc)
        return 2
    try:
        with timed(log, "report"):
            if args.external_only:
                run_external(cfg, task_ids, update_readme=args.update_readme)
            elif args.joint_only:
                run_joint(cfg, task_ids, update_readme=args.update_readme)
            else:
                run(cfg, task_ids, update_readme=args.update_readme, predictions=args.predictions)
    except ReadmeBlockError as exc:
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
