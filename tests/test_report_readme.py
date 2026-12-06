"""README blocks and the checks of `report --update-readme`.

The block updater rewrites only the text between the markers; --update-readme is refused when
the code commit is unrecorded or the git working tree has uncommitted changes, before anything is
written; the reference-only note is descriptive and never changes the baseline check.
"""

import shutil
import subprocess
from types import SimpleNamespace

import pytest

from mpeaml import paths, report
from mpeaml.config import resolve_config
from mpeaml.fileio import CODE_COMMIT_ENV
from mpeaml.reporting import ReadmeBlockError, Results, TaskResult, reference_only, update_readme_blocks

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
        update_readme_blocks(path, {"learned": "x"})                                            # block missing
    path.write_text(README + "<!-- results:start -->\n<!-- results:end -->\n", encoding="utf-8")
    with pytest.raises(ReadmeBlockError):
        update_readme_blocks(path, {"results": "x"})                                            # block twice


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


def _task(task_id, improvement, usable=True):
    return TaskResult(
        task_id, task_id, "MPa",
        info={"base_rule": None, "evaluation_scope": "internal_holdout"},
        selection={"floor_control": "Mean", "improvement_vs_floor_pct": improvement, "cv_metrics": {"mae_mean": 1.0},
                   "floor_mae": 2.0},
        evaluation={"status": "evaluated", "usable": usable, "test": {"beats_floor": usable},
                    "layer1": {"mae_improvement_vs_floor_pct": improvement, "test_mae": 100.0, "floor_mae_test": 120.0}},
    )


def test_reference_only_note_is_descriptive():
    cfg = resolve_config()
    threshold = cfg["report"]["reference_only_below_pct"]
    tasks = {"a": _task("a", threshold - 5), "b": _task("b", threshold + 5), "c": _task("c", threshold - 5, usable=False)}
    results = Results(cfg=cfg, task_ids=list(tasks), tasks=tasks, quality=None, manifest=None, sql_checks=None,
                      deliverables=None, predictions=None, predictions_file=None)
    rows = reference_only(results)
    assert [r["task_id"] for r in rows] == ["a"]          # only usable tasks below the line; c is not usable at all
    assert "does not change the check" in rows[0]["en"] and "判定は変えない" in rows[0]["ja"]
    assert tasks["a"].evaluation["usable"] is True        # the note never touches the check


def test_literature_rows_name_configured_tasks_and_render_without_results():
    from mpeaml.reporting import LITERATURE, README_BLOCKS, readme_literature_block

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


def test_bo_finding_is_written_from_the_recorded_bo_result():
    from mpeaml import reporting as rp
    from mpeaml.reporting.bo import readme_bo_finding
    from mpeaml.reporting.results import BoResult

    def strategy(name, found, d_pos=None, vs_q_neg=None):
        return {"strategy": name, "n_top_found_mean": found, "d_pos": d_pos,
                "vs_gp_qlognei": None if vs_q_neg is None else {"d_neg": vs_q_neg}}

    record = {"status": "completed", "config": {"n_seeds": 30, "budget": 50, "top_pct": 5.0},
              "pool": {"n_candidates": 226}, "explore_vs_exploit": {"qlognei_more": 6, "equal": 7, "gp_mean_more": 17},
              "strategy_summary": [strategy("random", 2.8), strategy("gp_mean", 9.333), strategy("gp_qlognei", 8.5, 29),
                                   strategy("rule_al", 6.4, vs_q_neg=26), strategy("rule_low_vec", 0.733, vs_q_neg=30),
                                   strategy("et_mean", 8.0)],
              "surrogate_comparison": {"mean_diff": -1.3, "et_more": 5, "equal": 9, "gp_mean_more": 16},
              "publications": {"n_target_publications": 8, "n_targets": 12, "strategies": [
                  {"strategy": "random", "publications_found_mean": 2.1, "vs_random": None},
                  {"strategy": "gp_qlognei", "publications_found_mean": 5.2, "vs_random": {"d_pos": 16}}]}}
    results = Results(cfg=resolve_config(), task_ids=[], tasks={}, quality=None, manifest=None, sql_checks=None,
                      deliverables=None, predictions=None, predictions_file=None, bo=BoResult("hv", record))
    text = readme_bo_finding(results)
    assert text.startswith("- **Finding 3: A GP surrogate pays off here; exploration is not shown.**")
    for part in ("226 literature compositions", "8.50 targets within 50 experiments", "9.33 by always picking",
                 "against 2.80 for random selection", "more than random selection for 29",
                 "the Al-first rule found 6.40, and GP + qLogNEI found more than it for 26 seeds",
                 "the low-VEC rule found 0.73, fewer than random selection, so it is no real comparison",
                 "more than qLogNEI for 17 seeds and fewer for 6"):
        assert part in text
    # the two checks of the second review: more than half of the 30 seeds (16) passes, half (15) does not
    assert ("found 8.00 against 9.33 for the GP mean; the GP mean found more for 16 seeds and fewer for 5, so the gain "
            "is specific to the GP.") in text
    assert ("A second check: the 12 targets come from 8 publications: GP + qLogNEI found targets in 5.20 of them on "
            "average, random selection in 2.10, and GP + qLogNEI reached more than random selection for 16 seeds, so "
            "its advantage reaches beyond neighbours from the same publication.") in text
    assert "Added after these results" not in text          # no strategy reached more publications than qLogNEI
    assert "for 30 seeds" not in text                       # a rule below random selection is not counted as beaten
    record["strategy_summary"][4]["n_top_found_mean"] = 3.0          # the same rule above random selection
    assert "the low-VEC rule found 3.00, and GP + qLogNEI found more than it for 30 seeds" in readme_bo_finding(results)
    with rp.readme_language("ja"):
        assert "発見 3" in readme_bo_finding(results) and "9.33 個" in readme_bo_finding(results)
    record["publications"]["strategies"] += [{"strategy": "gp_mean", "publications_found_mean": 6.133},
                                             {"strategy": "rule_al", "publications_found_mean": 5.1},
                                             {"strategy": "et_mean", "publications_found_mean": 5.5},
                                             {"strategy": "rule_low_vec", "publications_found_mean": 0.667}]
    assert (" Added after these results had been seen: GP + qLogNEI reached fewer target publications (5.20 on "
            "average) than GP mean 6.13, Extra Trees mean (post-hoc) 5.50, so this verdict compares it with random "
            "selection only.") in readme_bo_finding(results)            # 5.10 is below 5.20 and not listed
    with rp.readme_language("ja"):
        assert "GP 平均 6.13、Extra Trees 平均（事後） 5.50 より少なく" in readme_bo_finding(results)
    record["surrogate_comparison"]["gp_mean_more"] = 15
    record["publications"]["strategies"][1]["vs_random"]["d_pos"] = 15
    text = readme_bo_finding(results)
    assert text.startswith("- **Finding 3: A surrogate model pays off here, not the GP in particular; exploration is "
                           "not shown.**")
    assert "so the gain is shown for a surrogate model, not for the GP in particular." in text
    assert "so its advantage is not shown beyond neighbours from the same publication." in text
    with rp.readme_language("ja"):
        assert "GP に限らない" in readme_bo_finding(results) and "超えては示されない" in readme_bo_finding(results)
    results.bo = None
    assert "No BO result" in readme_bo_finding(results)
