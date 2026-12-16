"""End-to-end run with configs/fast.yaml in a temporary ROOT (marked slow):
prepare -> train -> evaluate -> predict -> report for e_exp. Checks the pre-save checks of
train, the consistency / reproduction / separate-process load checks of evaluate, that predict
rebuilds the same features as prepare, the append-only prediction log, and that report only
rewrites the README results block. No result value of the real data is fixed here.
"""

import re
import shutil

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.slow

TASK = "e_exp"
README = """# Title

Text before the block.

<!-- results:start -->
old block
<!-- results:end -->

Text between the blocks.

<!-- bo_finding:start -->
old finding
<!-- bo_finding:end -->
<!-- external_finding:start -->
old external finding
<!-- external_finding:end -->

<!-- literature:start -->
old literature
<!-- literature:end -->

<!-- figures:start -->
old figures
<!-- figures:end -->

<!-- learned:start -->
old learned
<!-- learned:end -->

- hand-written limitation
<!-- joint_limitation:start -->
- old joint limitation
<!-- joint_limitation:end -->
<!-- limitations:start -->
old limitation
<!-- limitations:end -->
<!-- external_limitation:start -->
old external limitation
<!-- external_limitation:end -->

Text after the block.
"""


# The committed outputs of the external validation (EV1). It tested the model of spec 2.2, so under 2.3 it is
# archived (report.external_spec): report must leave these files and the two README blocks as they are.
ARCHIVED_EV1 = {
    "reports/07_external.md": b"# 07 External validation (EV1)\n\nkept as committed\n",
    "figures/07_external/parity.png": b"not a real png: kept as committed",
    "figures/readme/fig4_external_validation.png": b"not a real png either",
}


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    """Run the steps once with ROOT in a temporary folder (the repository's data/, runs/,
    models/, predictions/, reports/ and figures/ are not touched)."""
    from mpeaml import evaluate, joint, paths, predict, prepare, report, train
    from mpeaml.config import resolve_config
    from mpeaml.fetch import raw_path

    cfg = resolve_config(paths.ROOT / "configs" / "fast.yaml")
    source = raw_path(cfg)
    example = paths.ROOT / "examples" / "new_alloys.csv"
    if not source.is_file():
        pytest.skip("raw data not fetched (python -m mpeaml.fetch)")
    root = tmp_path_factory.mktemp("fast_root")
    target = root / cfg["data"]["raw_file"]
    target.parent.mkdir(parents=True)
    shutil.copyfile(source, target)
    for name in ("README.md", "README-日本語.md"):
        (root / name).write_text(README, encoding="utf-8", newline="\n")
    for rel, content in ARCHIVED_EV1.items():                  # committed EV1 outputs, archived under 2.3
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(content)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(paths, "ROOT", root)
        prepared = prepare.run(cfg, "csv", [TASK])
        trained = train.run(cfg, [TASK])
        deliverables = evaluate.run(cfg, [TASK])
        output = root / "predictions" / "example_predictions.csv"
        first = predict.run(cfg, example, [TASK], output=output, write_log=True)
        second = predict.run(cfg, example, [TASK], write_log=True)
        joint_record = joint.run(cfg, [TASK])                   # no pair has both tasks: every pair skipped
        # the temporary ROOT is not a git repository: the git checks of --update-readme are tested separately
        reported = report.run(cfg, [TASK], update_readme=True, predictions=output, check_git=False)
        yield {"root": root, "cfg": cfg, "prepared": prepared, "trained": trained, "deliverables": deliverables,
               "first": first, "second": second, "report": reported, "example": example, "joint": joint_record}


def test_train_passes_the_pre_save_checks(pipeline):
    from mpeaml import paths
    from mpeaml.fileio import read_joblib, read_json

    assert pipeline["prepared"][TASK]["modeling_ready"], "e_exp must be ready for the end-to-end test"
    assert pipeline["trained"][TASK]["status"] in ("model_selected", "model_not_better_than_floor", "control_selected")
    folder = paths.run_dir(TASK)
    for name in ("selection.json", "development.joblib", "final_model.joblib", "fold_models.joblib"):
        assert (folder / name).is_file(), name
    checks = read_joblib(folder / "development.joblib")["pre_save_checks"]
    assert len(checks) == 5
    assert all(c["passed"] for c in checks), [c for c in checks if not c["passed"]]
    assert read_json(folder / "selection.json")["config_name"] == "fast"


def test_evaluate_passes_the_reproduction_and_load_checks(pipeline):
    record = pipeline["deliverables"]
    task = record["tasks"][TASK]
    assert task["status"] == "evaluated"
    assert all(status == "passed" for status in task["consistency_checks"].values()), task["consistency_checks"]
    assert task["repro_check"] == "passed"
    assert task["load_check"] == "passed"
    assert record["independent_check"]["status"] == "passed"
    assert record["independent_check"]["isolated_mode"] is True
    assert record["independent_check"]["mpeaml_loaded"] is False


def test_predict_rebuilds_the_features_of_prepare(pipeline):
    """predict on the held-out test records (given as formulas) reproduces evaluate's test
    predictions and prepare's coverage status: the same build_features / coverage_status."""
    from mpeaml import paths
    from mpeaml.export import BUNDLE_FILE
    from mpeaml.fileio import read_csv, read_joblib
    from mpeaml.predict import STATUS_PREDICTED, parse_inputs, predict_task

    cfg = pipeline["cfg"]
    dataset = read_csv(paths.run_dir(TASK) / "dataset.csv")
    test = dataset.loc[dataset["role"].eq("test")].reset_index(drop=True)
    if test.empty:
        pytest.skip("no test records (exploratory_cv)")
    text = pd.DataFrame({        # e_exp has no test_type input, so dataset.csv has no such column
        "alloy_id": test["record_id"], "formula": test["formula"], "processing": test["processing"],
        "test_type": test["test_type"] if "test_type" in test.columns else None,
        "test_temperature": test["test_temperature"].map(lambda v: repr(float(v))), "rt_ys": None,
    }).astype(object).where(lambda f: f.notna(), None)
    alloys = parse_inputs(text, cfg)
    bundle = read_joblib(paths.model_dir(TASK) / BUNDLE_FILE)
    out = predict_task(TASK, bundle, alloys, cfg)
    assert out["status"].eq(STATUS_PREDICTED).all(), out.loc[~out["status"].eq(STATUS_PREDICTED), "reason"].tolist()
    expected = read_csv(paths.run_dir(TASK) / "tables" / "test_predictions.csv")
    assert expected["record_id"].tolist() == test["record_id"].tolist()
    assert np.allclose(out["predicted"].to_numpy(float), expected["predicted"].to_numpy(float), rtol=1e-6, atol=1e-8)
    assert out["coverage_status"].tolist() == test["coverage_status"].tolist()
    assert np.allclose(out["base_y"].to_numpy(float), test["base_y"].to_numpy(float))


def test_predict_output_and_append_only_log(pipeline):
    from mpeaml import paths
    from mpeaml.features import COVERAGE_STATES
    from mpeaml.fileio import read_csv
    from mpeaml.predict import LOG_COLUMNS, LOG_FILE, OUTPUT_COLUMNS, STATUS_PREDICTED, read_input

    first, second = pipeline["first"], pipeline["second"]
    n_alloys = len(read_input(pipeline["example"]))
    table = read_csv(first["output"])
    assert table.columns.tolist() == list(OUTPUT_COLUMNS)
    assert len(table) == n_alloys and table["task_id"].eq(TASK).all()
    done = table["status"].eq(STATUS_PREDICTED)
    assert np.isfinite(table.loc[done, "predicted"]).all()
    assert table.loc[done, "coverage_status"].isin(COVERAGE_STATES).all()
    assert table.loc[~done, "reason"].notna().all()
    usable = pipeline["deliverables"]["tasks"][TASK]["usable"]
    if usable:
        assert done.any()
    else:
        assert not done.any() and table["reason"].str.contains("not usable").all()
    assert second["output"].parent == paths.predictions_dir()
    assert second["output"].name.startswith(f"predictions_{first['run_id']}_")

    log_path = paths.predictions_dir() / LOG_FILE
    if not done.any():                  # no usable model (possible with configs/fast.yaml): nothing is logged
        assert first["logged"] == second["logged"] == 0 and not log_path.exists()
        return
    log = read_csv(log_path)
    assert log.columns.tolist() == list(LOG_COLUMNS)
    assert len(log) == first["logged"] + second["logged"] == 2 * int(done.sum())
    assert log["prediction_id"].is_unique
    assert log[["actual", "actual_date", "abs_error"]].isna().all().all()


def test_report_writes_reports_figures_and_only_the_readme_block(pipeline):
    from mpeaml import paths
    from mpeaml.reporting import README_END, README_FILES, README_START, REPORT_FILES

    root = pipeline["root"]
    japanese = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")        # kana and CJK ideographs
    for name in REPORT_FILES:                     # the reports are English
        if name == "07_external.md":               # archived EV1: kept as committed, checked below
            continue
        text = (paths.reports_dir() / name).read_text(encoding="utf-8")
        assert "`fast`" in text and "must not be committed" in text, name
        assert not japanese.search(text), (name, japanese.search(text))
    assert sorted(p.name for p in paths.reports_dir().glob("*.md")) == sorted(REPORT_FILES)
    assert (paths.figures_dir() / "readme" / "fig1_split_sensitivity.png").is_file()
    assert not (paths.figures_dir() / "readme" / "fig2_outer_fold_mae.png").exists()
    assert (paths.figures_dir() / "01_data" / "a1_target_distributions.png").is_file()
    readme = (root / "README.md").read_text(encoding="utf-8")
    before, rest = readme.split(README_START)
    block, after = rest.split(README_END)
    assert before == README.split(README_START)[0]
    assert "old block" not in block and f"`{TASK}`" in block and "spec_version" in block
    assert "Final model" in block and "Best simple baseline (MAE): CV / test" in block
    assert "Gain over baseline: CV / test" in block and "spec 2.3" in block
    assert "| Verdict |" in block and "docs/development.md#spec_version" in block and "docs/audit.md" in block
    assert "Test R²" not in block.split("\n\n")[0] and "Beats baseline" not in block   # one reading per task
    assert "| Property | Task (unit) |" in block and "| Young's modulus | `e_exp` (GPa) |" in block
    # only the generated blocks change: the text outside every block is the same as before
    block_pattern = re.compile(r"<!-- (\w+):start -->.*?<!-- \1:end -->", re.DOTALL)
    assert block_pattern.sub("", readme) == block_pattern.sub("", README)
    assert "old figures" not in after and "old learned" not in after and "old limitation" not in after
    assert "old finding" not in after and "**Finding 3:" in after                # no BO in this run: says so
    # EV1 is archived (spec 2.3 tests no 2.2 model): its report, figures and README blocks are kept as they are
    assert "<!-- external_finding:start -->\nold external finding\n<!-- external_finding:end -->" in after
    assert "<!-- external_limitation:start -->\nold external limitation\n<!-- external_limitation:end -->" in after
    for rel, content in ARCHIVED_EV1.items():
        assert (root / rel).read_bytes() == content, rel
    assert "Archived: EV1 tested the locked `hv` model of spec_version 2.2" in (
        paths.reports_dir() / "summary.md").read_text(encoding="utf-8")
    assert all(p["skipped"] for p in pipeline["joint"]["pairs"].values())          # e_exp only: no joint pair
    assert "<!-- joint_limitation:start -->\n- old joint limitation\n<!-- joint_limitation:end -->" in after
    assert "Skipped pairs" in (paths.reports_dir() / "08_joint.md").read_text(encoding="utf-8")
    assert "old literature" not in after and "https://doi.org/" in after         # literature block
    assert "figures/readme/fig2_parity.png" in after and "figures/readme/fig1_split_sensitivity.png" in after
    assert (paths.figures_dir() / "readme" / "fig2_parity.png").is_file()
    assert (paths.figures_dir() / "03_evaluation" / "physics_baseline.png").is_file()
    readme_ja = (root / README_FILES["ja"]).read_text(encoding="utf-8")        # the Japanese README
    assert block_pattern.sub("", readme_ja) == block_pattern.sub("", README)
    assert "old block" not in readme_ja and "最終モデル" in readme_ja and "最良の単純予測（MAE）" in readme_ja and "| 判定 |" in readme_ja
    assert "| 特性 | タスク（単位） |" in readme_ja and "| ヤング率 | `e_exp`（GPa） |" in readme_ja
    assert "old literature" not in readme_ja and "old learned" not in readme_ja and "発見 3" in readme_ja
    if pipeline["deliverables"]["tasks"][TASK]["status"] == "evaluated":
        card = paths.reports_dir() / "model_cards" / f"{TASK}.md"
        assert card.read_text(encoding="utf-8") == (
            paths.model_dir(TASK) / "model_card.md").read_text(encoding="utf-8")       # same records as evaluate's card
