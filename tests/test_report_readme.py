"""README blocks and the checks of `report --update-readme`.

The block updater rewrites only the text between the markers; --update-readme is refused when
the code commit is unrecorded or the git working tree has uncommitted changes, before anything is
written; the Reading notes are descriptive and never change the baseline check.
"""

import re
import shutil
import subprocess
from types import SimpleNamespace

import pandas as pd
import pytest

from mpeaml import paths, report
from mpeaml.config import resolve_config
from mpeaml.fileio import CODE_COMMIT_ENV
from mpeaml.reporting import README_BLOCKS, README_FILES, ReadmeBlockError, Results, TaskResult, update_readme_blocks

README = """# T

intro
<!-- results:start -->
old results
<!-- results:end -->
middle
<!-- figures:start -->
<!-- figures:end -->
end
"""

GIT = shutil.which("git")


def test_update_readme_blocks_rewrites_only_between_the_markers(tmp_path):
    path = tmp_path / "README.md"
    path.write_text(README, encoding="utf-8")
    assert update_readme_blocks(path, {"results": "new table", "figures": "![f](x.png)"})
    text = path.read_text(encoding="utf-8")
    assert "old results" not in text and "new table" in text and "![f](x.png)" in text
    assert text.startswith("# T\n\nintro\n") and "\nmiddle\n" in text and text.endswith("end\n")
    assert not update_readme_blocks(path, {"results": "new table", "figures": "![f](x.png)"})   # unchanged
    assert update_readme_blocks(path, {"figures": ""})                                          # empty block allowed
    assert "<!-- figures:start -->\n<!-- figures:end -->" in path.read_text(encoding="utf-8")
    with pytest.raises(ReadmeBlockError):
        update_readme_blocks(path, {"literature": "x"})                                         # block missing
    path.write_text(README + "<!-- results:start -->\n<!-- results:end -->\n", encoding="utf-8")
    with pytest.raises(ReadmeBlockError):
        update_readme_blocks(path, {"results": "x"})                                            # block twice


def test_committed_readmes_hold_every_generated_block_once():
    """`report --update-readme` stops when a block is missing, so a block removed from the READMEs by hand
    must leave README_BLOCKS too (and the other way round)."""
    files = [p for p in (paths.ROOT / name for name in README_FILES.values()) if p.is_file()]
    if not files:
        pytest.skip("no README in this checkout")
    for path in files:
        text = path.read_text(encoding="utf-8")
        for edge in ("start", "end"):
            assert sorted(re.findall(rf"<!-- (\w+):{edge} -->", text)) == sorted(README_BLOCKS), (path.name, edge)


def _git(root, *args):
    subprocess.run([GIT, "-C", str(root), "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args],
                   check=True, capture_output=True)


def _results(commit):
    return SimpleNamespace(deliverables=None if commit is False else {"code_commit": commit})


def test_update_readme_is_refused_outside_git(tmp_path):
    problems = report.readme_update_problems(tmp_path, _results(False), None)
    assert problems and "unrecorded" in problems[0]


@pytest.mark.skipif(GIT is None, reason="git is not installed")
def test_update_readme_needs_a_clean_tree_and_recorded_results(tmp_path):
    from mpeaml.fileio import code_commit

    _git(tmp_path, "init", "-q")
    (tmp_path / "README.md").write_text(README, encoding="utf-8")
    _git(tmp_path, "add", "README.md")
    _git(tmp_path, "commit", "-q", "-m", "init")
    head = code_commit(tmp_path)
    assert head and not head.endswith("-dirty")
    assert report.readme_update_problems(tmp_path, _results(head), head) == []
    problems = report.readme_update_problems(tmp_path, _results(None), head)
    assert len(problems) == 1 and "unrecorded" in problems[0]                  # results made outside git
    problems = report.readme_update_problems(tmp_path, _results(f"{head}-dirty"), head)
    assert len(problems) == 1 and "uncommitted code" in problems[0]
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")                  # untracked file
    problems = report.readme_update_problems(tmp_path, _results(head), head)
    assert len(problems) == 1 and "uncommitted change" in problems[0] and "notes.txt" in problems[0]


SHA = "0123456789abcdef0123456789abcdef01234567"


def test_code_commit_outside_git_comes_only_from_a_valid_build_argument(tmp_path, monkeypatch):
    from mpeaml.fileio import code_commit, git_code_commit

    monkeypatch.delenv(CODE_COMMIT_ENV, raising=False)
    assert code_commit(tmp_path) is None
    for value in (SHA, f"{SHA}-dirty", f" {SHA}\n"):
        monkeypatch.setenv(CODE_COMMIT_ENV, value)
        assert code_commit(tmp_path) == value.strip() and git_code_commit(tmp_path) is None
    for value in ("", "HEAD", SHA[:7], SHA.upper(), f"{SHA}-modified"):
        monkeypatch.setenv(CODE_COMMIT_ENV, value)
        assert code_commit(tmp_path) is None, value


@pytest.mark.skipif(GIT is None, reason="git is not installed")
def test_git_wins_over_the_build_argument(tmp_path, monkeypatch):
    from mpeaml.fileio import code_commit, git_code_commit

    _git(tmp_path, "init", "-q")
    (tmp_path / "README.md").write_text(README, encoding="utf-8")
    _git(tmp_path, "add", "README.md")
    _git(tmp_path, "commit", "-q", "-m", "init")
    monkeypatch.setenv(CODE_COMMIT_ENV, SHA)
    assert code_commit(tmp_path) == git_code_commit(tmp_path) != SHA


def test_update_readme_is_refused_with_the_build_argument_outside_git(tmp_path, monkeypatch):
    monkeypatch.setenv(CODE_COMMIT_ENV, SHA)
    problems = report.readme_update_problems(tmp_path, _results(SHA), SHA)
    assert len(problems) == 1 and "not a git checkout" in problems[0] and CODE_COMMIT_ENV in problems[0]


def test_run_all_updates_the_readme_only_from_a_git_checkout(monkeypatch):
    from mpeaml import run_all

    planned = []
    monkeypatch.setattr(run_all, "run_steps", lambda steps, root: planned.append(steps) or 0)
    args = SimpleNamespace(config=None, tasks=["e_exp"], log_level="INFO", source="csv", notebooks=False)
    for commit, expected in ((None, False), (SHA, True)):
        monkeypatch.setattr(run_all, "git_code_commit", lambda root, commit=commit: commit)
        assert run_all._main(args) == 0                      # outside git the run still completes
        report_step = next(s for s in planned[-1] if s.name == "report")
        assert ("--update-readme" in report_step.args) is expected


def test_refused_update_writes_nothing(tmp_path, monkeypatch):
    """report.run with update_readme stops before any figure, report or README change."""
    cfg = resolve_config()
    (tmp_path / "README.md").write_text(README, encoding="utf-8")
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    monkeypatch.delenv(CODE_COMMIT_ENV, raising=False)       # set in the Docker image
    with pytest.raises(ReadmeBlockError, match="unrecorded"):
        report.run(cfg, ["e_exp"], update_readme=True)
    assert not (tmp_path / "figures").exists() and not (tmp_path / "reports").exists()
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == README
    monkeypatch.setattr("mpeaml.cli.log_dir", lambda: tmp_path / "logs")
    assert report.main(["--update-readme", "--tasks", "e_exp"]) == 1


def _task(task_id, improvement, usable=True, cv_r2=0.6):
    return TaskResult(
        task_id, task_id, "MPa",
        info={"base_rule": None, "evaluation_scope": "internal_holdout"},
        selection={"floor_control": "Mean", "improvement_vs_floor_pct": improvement,
                   "cv_metrics": {"mae_mean": 1.0, "r2_mean": cv_r2}, "floor_mae": 2.0},
        evaluation={"status": "evaluated", "usable": usable, "test": {"beats_floor": usable},
                    "layer1": {"mae_improvement_vs_floor_pct": improvement, "test_mae": 100.0, "floor_mae_test": 120.0,
                               "mean_mae_test": 100.0 / (1 - improvement / 100)}},
    )


def test_indicative_limitation_follows_the_reading(monkeypatch):
    """The README and summary note on weak tasks comes from the Reading: a small gain over the strongest
    control or a low CV R², never from a separate rule; the check itself is untouched."""
    from mpeaml.reporting import posthoc

    cfg = resolve_config()
    threshold = cfg["report"]["reference_only_below_pct"]
    tasks = {"a": _task("a", threshold - 5), "b": _task("b", threshold + 5), "c": _task("c", threshold - 5, usable=False),
             "d": _task("d", threshold + 5, cv_r2=posthoc.MIN_CV_R2 - 0.1)}
    results = Results(cfg=cfg, task_ids=list(tasks), tasks=tasks, quality=None, manifest=None, sql_checks=None,
                      deliverables=None, predictions=None, predictions_file=None)
    monkeypatch.setattr(posthoc, "test_balance", lambda t: {"largest_share": 0.1})
    assert [posthoc.reading(results, tasks[k])["key"] for k in "abcd"] == ["indicative", "usable", "not_shown",
                                                                           "indicative"]
    (line,) = posthoc.indicative_limitation(results)
    assert line.startswith("- **`a` and `d` are indicative only:**")
    assert f"`a` only +{threshold - 5:.1f}% better than the best simple baseline (mean)" in line
    assert f"`d` CV R² {posthoc.MIN_CV_R2 - 0.1:.2f}" in line
    assert tasks["a"].evaluation["usable"] is True        # the reading never touches the check


def test_literature_rows_name_configured_tasks_and_render_without_results():
    from mpeaml.reporting import LITERATURE, readme_literature_block

    cfg = resolve_config()
    assert "literature" in README_BLOCKS
    assert all(ref["task"] in cfg["tasks"] and ref["doi"].startswith("10.") for ref in LITERATURE)
    results = Results(cfg=cfg, task_ids=[], tasks={}, quality=None, manifest=None, sql_checks=None,
                      deliverables=None, predictions=None, predictions_file=None)
    block = readme_literature_block(results)
    assert all(f"https://doi.org/{ref['doi']}" in block and f"`{ref['task']}` not trained" in block for ref in LITERATURE)
    assert "context, not a ranking" not in block                               # no split ratios, no comparison text


def test_results_table_names_the_property_of_every_configured_task():
    from mpeaml import reporting as rp
    from mpeaml.reporting.readme import PROPERTY_NAMES, README_COLUMNS

    assert set(PROPERTY_NAMES) == set(resolve_config()["tasks"])
    assert [key for key, _ in README_COLUMNS[:2]] == ["property", "task"]
    rows = [{"property": rp.L(*PROPERTY_NAMES["hv"]), "task": "`hv` (HV)"}]
    assert rp.md_table(rows, README_COLUMNS).startswith("| Property | Task (unit) |")
    with rp.readme_language("ja"):
        rows = [{"property": rp.L(*PROPERTY_NAMES["hv"]), "task": "`hv`（HV）"}]
        assert rp.md_table(rows, README_COLUMNS).startswith("| 特性 | タスク（単位） |")
        assert "| ビッカース硬さ | `hv`（HV） |" in rp.md_table(rows, README_COLUMNS)


def test_readme_language_switches_texts_and_headers():
    from mpeaml import reporting as rp

    assert rp.current_language() == "en" and rp.report_file("01_data") == "01_data.md"   # reports are English
    assert rp.README_FILES == {"en": "README.md", "ja": "README-日本語.md"}
    columns = (("a", ("列", "column")), ("b", "b"))
    assert rp.md_table([{"a": 1, "b": 2}], columns).startswith("| column | b |")
    with rp.readme_language("ja"):
        assert rp.L("日本語", "English") == "日本語"
        assert rp.md_table([{"a": 1, "b": 2}], columns).startswith("| 列 | b |")
    assert rp.L("日本語", "English") == "English"
    with pytest.raises(ValueError):
        with rp.readme_language("de"):
            pass


def test_parity_note_names_the_hardest_test_record():
    from mpeaml import reporting as rp
    from mpeaml.reporting.readme import parity_notes
    from mpeaml.reporting.results import BoResult

    row = {"task_id": "hv", "prediction_source": "test", "comp_key": "a", "formula": "Fe1", "processing": "WROUGHT",
           "doi": "10.x/a", "actual": 500.0, "predicted": 480.0}
    hardest = {**row, "comp_key": "b", "formula": "Al1 Co1 Cr1 Ni1", "processing": "CAST",
               "doi": "10.1016/j.jallcom.2018.11.057", "actual": 1183.0, "predicted": 478.2}
    task = TaskResult("hv", "hv", "HV", evaluation={"status": "evaluated", "test": {}})
    results = Results(cfg=resolve_config(), task_ids=["hv"], tasks={"hv": task}, quality=None, manifest=None,
                      sql_checks=None, deliverables=None, predictions=None, predictions_file=None,
                      bo=BoResult("hv", {"status": "completed", "pool": {"y_max": 1183.0}}, []),
                      _cache={"all_predictions": pd.DataFrame([row, hardest])})
    assert parity_notes(results) == [
        "`hv`: the 1183 HV test point (predicted 478) is Al1Co1Cr1Ni1 (CAST, a single record, the hardest of the "
        "selection pool; measured by nanoindentation, not Vickers)."]
    with rp.readme_language("ja"):
        assert parity_notes(results) == [
            "最も硬いテストデータ（`hv`）は、実測 1183 HV に対して予測が 478 HV。鋳造材の Al1Co1Cr1Ni1 で、候補選択の候補プールの中でも"
            "最も硬い。レコードは 1 件だけで、ビッカースではなくナノインデンテーションで測った値である。"]
        results._cache["all_predictions"] = pd.DataFrame([row, row])          # not the hardest of the pool, two records
        assert parity_notes(results) == [
            "最も硬いテストデータ（`hv`）は、実測 500 HV に対して予測が 480 HV。圧延・鍛造材の Fe1 である。レコードは 2 件。"]


def test_bo_finding_is_written_from_the_recorded_bo_result():
    from mpeaml import reporting as rp
    from mpeaml.reporting.bo import readme_bo_finding, summary_bo_lines
    from mpeaml.reporting.results import BoResult

    def strategy(name, found, best):
        return {"strategy": name, "n_top_found_mean": found, "best_so_far_median": best}

    names = ["random", "gp_mean", "gp_qlognei", "rule_al", "rule_low_vec", "et_mean"]
    record = {"status": "completed",
              "config": {"n_seeds": 30, "budget": 50, "top_pct": 5.0, "strategies": names},
              "pool": {"n_candidates": 226, "K_actual": 12, "y_max": 1183.0},
              "explore_vs_exploit": {"qlognei_more": 6, "equal": 7, "gp_mean_more": 17},
              "strategy_summary": [strategy("random", 2.8, 900.0), strategy("gp_mean", 9.333, 1084.0),
                                   strategy("gp_qlognei", 8.5, 1084.0), strategy("rule_al", 6.4, 1183.0),
                                   strategy("rule_low_vec", 0.733, 600.0), strategy("et_mean", 7.167, 1084.0)],
              "publications": {"n_target_publications": 8, "n_targets": 12, "strategies": [
                  {"strategy": "random", "publications_found_mean": 2.5},
                  {"strategy": "gp_mean", "publications_found_mean": 6.133},
                  {"strategy": "gp_qlognei", "publications_found_mean": 4.967},
                  {"strategy": "rule_al", "publications_found_mean": 5.1},
                  {"strategy": "et_mean", "publications_found_mean": 5.5}]}}

    def trajectory(name, reach_at, final):
        best = [900.0 if step < reach_at else final for step in range(1, 51)]
        return pd.DataFrame({"strategy": name, "seed": 0, "step": range(1, 51), "best_so_far": best,
                             "n_top_found": 0})

    tables = {"pool": pd.DataFrame({"y_oracle": [1183.0, 1084.0, 900.0, 500.0]}),
              "trajectories": pd.concat([trajectory("random", 60, 900.0), trajectory("gp_mean", 36, 1084.0),
                                         trajectory("gp_qlognei", 24, 1084.0), trajectory("rule_al", 19, 1183.0),
                                         trajectory("rule_low_vec", 60, 600.0), trajectory("et_mean", 36, 1084.0)])}
    results = Results(cfg=resolve_config(), task_ids=[], tasks={}, quality=None, manifest=None, sql_checks=None,
                      deliverables=None, predictions=None, predictions_file=None,
                      bo=BoResult("hv", record, [], tables))
    text = readme_bo_finding(results)
    head, *points = text.split("\n")
    assert head == ("- **Finding 3: Ranking candidates with a surrogate model beats random picking; counted by source "
                    "publication, its lead over a one-line metallurgical rule is small.** Retrospective simulation on "
                    "cast-alloy hardness: 226 literature compositions, the top 12 as targets, 50 experiments, 30 seeds.")
    assert points == [
        "  - Targets found on average: always testing the GP's highest prediction 9.33, the highest-Al-first rule "
        "6.40, random selection 2.80.",
        "  - By source publication the lead over the Al rule shrinks to 1.0 or less (GP mean 6.13, Al-first rule "
        "5.10, of 8). Judged by the median of the 30 seeds' best values, only the Al rule reached the hardest alloy "
        "(1183 HV), by experiment 19.",
        "  - qLogNEI's exploration added nothing over the plain ranking (8.50 targets), so this supports a small "
        "closed-loop test, not a claim that Bayesian optimization pays off ([figure]("
        "figures/readme/fig3_selection_simulation.png), [details](reports/05_bo.md)).",
    ]
    assert "post-hoc" not in text and "median seed" not in text
    # reports/summary.md carries the same headline and points, without the README links
    lines = summary_bo_lines(results)
    assert lines[0].startswith("Ranking candidates with a surrogate model beats random picking;")
    assert lines[1:3] == [p[len("  - "):] for p in points[:2]]
    assert lines[3].endswith("not a claim that Bayesian optimization pays off.") and "[figure]" not in lines[3]
    with rp.readme_language("ja"):
        ja = readme_bo_finding(results)
        assert ja.startswith("- **発見 3：GP で候補を順位づけるとランダム選択を大きく上回るが、出典文献数で比べると") and "選ぶと 9.33、" in ja
        assert "（文献の実測値を実験結果とみなし、226 組成から最も硬い 12 組成を 50 回の試行で探す。30 シード）" in ja
        assert "事後" not in ja and len(ja.split("\n")) == 4
        assert "最大でも 1.0 件分にとどまる（GP の予測値順 6.13 件、Al 含有量順 5.10 件。上位 12 組成の出典は全 8 文献）" in ja
        assert "「それまでの最良値」の 30 シード中央値で比べると、最も硬い合金（1183 HV）に到達したのは Al 含有量順だけだった（19 回目）。" in ja
    # the hardest value is not a Vickers hardness: the sentence follows the second-highest composition and says why
    tables["pool"] = pd.DataFrame({"y_oracle": [1183.0, 1084.0, 900.0, 500.0], "n_records": [1, 1, 2, 1],
                                   "dois": ["10.1016/j.jallcom.2018.11.057", "10.x/b", "10.x/c", "10.x/d"]})
    text = readme_bo_finding(results)
    assert ("Judged by the median of the 30 seeds' best values, the Al-first rule reached the second-hardest alloy "
            "(1084 HV, a single record) first, by experiment 19 (GP + qLogNEI by experiment 24); the hardest value "
            "(1183 HV) was measured by nanoindentation, not Vickers, so it is left out of this comparison.") in text
    assert "only the Al rule reached the hardest alloy" not in text
    assert summary_bo_lines(results)[2].endswith("so it is left out of this comparison.")
    with rp.readme_language("ja"):
        assert ("「それまでの最良値」の 30 シード中央値で比べると、2 番目に硬い合金（1084 HV、レコード 1 件）に最も早く到達したのは Al 含有量順だった"
                "（19 回目。GP + qLogNEI は 24 回目）。最も硬い 1183 HV はビッカースではなくナノインデンテーションで測った値なので、"
                "ここでは比べない。") in readme_bo_finding(results)
    # the second-highest composition is not a Vickers value either: back to the hardest, with the note
    tables["pool"]["dois"] = ["10.1016/j.jallcom.2018.11.057", "10.1016/j.jallcom.2018.11.057", "10.x/c", "10.x/d"]
    assert "the hardest alloy (1183 HV, a single record, measured by nanoindentation, not Vickers), by experiment 19." \
        in readme_bo_finding(results)
    with rp.readme_language("ja"):
        assert "最も硬い合金（1183 HV、レコード 1 件で、ビッカースではなくナノインデンテーションで測った値）" in readme_bo_finding(results)
    tables["pool"]["dois"] = ["10.x/a", "10.x/b", "10.x/c", "10.x/d"]
    assert "the hardest alloy (1183 HV, a single record), by experiment 19." in readme_bo_finding(results)
    tables["pool"]["n_records"] = [2, 1, 2, 1]
    assert "the hardest alloy (1183 HV), by experiment 19." in readme_bo_finding(results)
    # the surrogates far ahead of the rule in publications: no "small gain" headline
    record["publications"]["strategies"][3]["publications_found_mean"] = 3.0
    text = readme_bo_finding(results)
    assert "beats both random picking and a one-line metallurgical rule" in text
    assert "the surrogates stay ahead" in text
    # the rule ahead in targets: the surrogate does not beat it
    record["publications"]["strategies"][3]["publications_found_mean"] = 5.1
    record["strategy_summary"][3]["n_top_found_mean"] = 9.5
    assert "beats random picking but not a one-line metallurgical rule" in readme_bo_finding(results)
    # exploration ahead of the plain ranking
    record["explore_vs_exploit"] = {"qlognei_more": 17, "equal": 7, "gp_mean_more": 6}
    assert "did at least as well as the plain ranking" in readme_bo_finding(results)
    results.bo = None
    assert "No result" in readme_bo_finding(results)
    assert summary_bo_lines(results)[0].startswith("No BO result")


def test_tuning_clause_says_whether_tuning_lowered_or_raised_the_mae():
    """The recorded improvement is 100 x (untuned - tuned) / untuned: negative means tuning raised the MAE.
    Reasons recorded with the old clause ("changed CV MAE by -3.207%") are shown with the new one."""
    from mpeaml.reporting import selection_reason
    from mpeaml.selection import tuning_text

    assert tuning_text(5.0, 2) == "tuning lowered the CV MAE of LightGBM by 5% versus untuned (more than 2%)"
    assert tuning_text(0.4525, 2) == ("tuning lowered the CV MAE of LightGBM by 0.4525% versus untuned "
                                      "(not more than 2%)")
    assert tuning_text(-3.207, 2) == "tuning raised the CV MAE of LightGBM by 3.207% versus untuned (no improvement)"
    assert "unchanged" in tuning_text(0.0, 2) and "not computed" in tuning_text(None, 2)
    old = ("floor Mean|none|none CV MAE 161; tuning LightGBM changed CV MAE by -3.207% versus untuned "
           "(not more than 2%); locked fold MAE SD 13.97.")
    selection = {"reason": old, "diagnostics": {"tuning_effect": {"improvement_pct": -3.20712}}}
    assert selection_reason(selection) == ("floor Mean|none|none CV MAE 161; tuning raised the CV MAE of LightGBM "
                                           "by 3.207% versus untuned (no improvement); locked fold MAE SD 13.97.")
    new = {"reason": f"best CV MAE 72.03; {tuning_text(-3.207, 2)}.", "diagnostics": {}}
    assert selection_reason(new) == new["reason"]                              # current wording is shown as recorded


def test_counts_importance_noise_and_formulas_are_written_for_reading():
    from mpeaml.reporting import counted
    from mpeaml.reporting.evaluation import importance_value
    from mpeaml.reporting.text import formula_text

    assert [counted(n, "record") for n in (0, 1, 2)] == ["0 records", "1 record", "2 records"]
    assert counted(1, "seed") == "1 seed" and counted(28, "key") == "28 keys"
    assert importance_value(-7.11e-16, 1.59e-15) == "0 ± 0"
    assert importance_value(2.25, 1.73) == "2.25 ± 1.73"
    assert formula_text("Al1 Co1 Cr1 Ni1") == "Al1Co1Cr1Ni1"
