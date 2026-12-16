"""Step reports (reports/*.md, English) and the README blocks in English and Japanese
(README.md, README-日本語.md).

Everything is read from the CSV / JSON files written by the steps (data/processed/, runs/,
models/, predictions/); joblib files are not read here, so the notebooks can load the same
results with `load_results` and show the same conclusions. Nothing computes a new analysis
or metric: the tables restate recorded values and every number in the text is formatted
from a variable. The figure-input builders (`*_panels`) feed `mpeaml.plots`.

Language: the reports and notebooks are English. Only the README is written twice; its block
builders wrap their texts in `L(ja, en)`, which returns the language set by `readme_language`
(English by default). Constants may hold a (ja, en) pair, resolved by `tx`.

Modules: `text` (language switch and formatting), `results` (loading), `header`, one module per
report (`data`, `selection`, `evaluation`, `prediction`, `bo`, `posthoc`, `external`, `joint`, `summary`), `readme` (the README
blocks and writing the reports), `figures` (figure inputs) and `notebooks` (notebook input checks).
The names below are the ones used by `mpeaml.report`, `mpeaml.run_all`, the notebooks and the tests.
"""

from __future__ import annotations

from .text import (
    bullets, code, counted, current_language, dec, EXAMPLE_PREDICTIONS, integer, joined, L, md_table, MISSING, missing,
    num, pct, pm, PRODUCTION_CONFIG, README_BLOCKS, README_END, README_FILES, readme_language, README_START, report_file,
    REPORT_FILES, REPORT_STEMS, scheme_text, share,
)
from .results import ExternalResult, JointResult, load_external, load_joint, load_results, Results, TaskResult
from .header import provenance
from .data import (
    conclusions_data, data_report, LEAKAGE_COLUMNS, leakage_rows, TASK_STATUS_COLUMNS, task_status_rows, top_systems,
)
from .selection import (
    conclusions_leakage, conclusions_model_selection, model_selection_report, SELECTION_COLUMNS, selection_reason,
    selection_rows, split_ratios,
)
from .evaluation import (
    conclusions_evaluation, EVALUATION_COLUMNS, evaluation_report, evaluation_rows, IMPORTANCE_FAMILY_COLUMNS,
    IMPORTANCE_FEATURE_COLUMNS, importance_ready, importance_rows, SHAP_COLUMNS, shap_rows, task_interpretation,
)
from .prediction import (
    conclusions_prediction, prediction_report, prediction_rows, PREDICTION_TASK_COLUMNS, prediction_task_rows,
)
from .bo import (
    BO_CHANGE_COLUMNS, bo_change_rows, bo_figure_inputs, BO_LENGTHSCALE_COLUMNS, bo_lengthscale_rows, bo_pool_lines,
    bo_report, bo_setting_lines, bo_strategy_rows, BO_TARGET_COLUMNS, bo_target_rows, bo_unavailable, conclusions_bo,
    init_hit_text,
)
from .posthoc import (
    BALANCE_COLUMNS, balance_rows, posthoc_report, READING_COLUMNS, reading, reading_rows, scaled_reference, test_balance,
)
from .external import (
    EXTERNAL_SECTION, external_figure_inputs, external_report, external_state, README_EXTERNAL_FIGURE,
    readme_external_finding, readme_external_limitation, replace_section, summary_external_section, VERDICT_TEXTS,
)
from .joint import (
    conclusions_joint, JOINT_FIGURE_DIR, JOINT_SECTION, joint_figure_inputs, joint_report, joint_state, link_key,
    link_text, LINK_TEXTS, readme_joint_limitation, summary_joint_section,
)
from .summary import read_bo_identity, summary_report
from .readme import (
    LITERATURE, readme_blocks, readme_commit, readme_literature_block, ReadmeBlockError,
    update_readme_blocks, write_report,
)
from .figures import (
    al_fraction, COMPOSITION_SIZE_COLUMNS, composition_size_rows, final_oof_panels, group_mae_panels, importance_panels,
    learning_curve_panels, locked_floor_panels, outer_fold_panels, parity_panels, phase_map, prediction_panels,
    readme_physics_inputs, readme_split_tables, selection_stability_panels, shap_panels, SPLIT_METHOD_COLUMNS,
    split_method_rows, split_panels, task_frames, tensile_records, tree_panels,
)
from .notebooks import notebook_results, NotebookInputsError
from ..features import COVERAGE_STATES
from ..export import DATA_CITATION

__all__ = [
    "al_fraction", "BALANCE_COLUMNS", "balance_rows", "BO_CHANGE_COLUMNS", "bo_change_rows", "bo_figure_inputs", "BO_LENGTHSCALE_COLUMNS",
    "bo_lengthscale_rows", "bo_pool_lines", "bo_report", "bo_setting_lines", "bo_strategy_rows", "BO_TARGET_COLUMNS",
    "bo_target_rows", "bo_unavailable", "bullets", "code", "COMPOSITION_SIZE_COLUMNS", "composition_size_rows",
    "conclusions_bo", "conclusions_data", "conclusions_evaluation", "conclusions_leakage",
    "conclusions_model_selection", "conclusions_prediction", "counted", "COVERAGE_STATES", "current_language", "DATA_CITATION",
    "data_report", "dec", "EVALUATION_COLUMNS", "evaluation_report", "evaluation_rows", "EXAMPLE_PREDICTIONS",
    "EXTERNAL_SECTION", "external_figure_inputs", "external_report", "external_state", "ExternalResult",
    "final_oof_panels", "group_mae_panels", "IMPORTANCE_FAMILY_COLUMNS", "IMPORTANCE_FEATURE_COLUMNS",
    "importance_panels", "importance_ready", "importance_rows", "init_hit_text", "integer", "joined", "L", "LEAKAGE_COLUMNS",
    "conclusions_joint", "JOINT_FIGURE_DIR", "JOINT_SECTION", "joint_figure_inputs", "joint_report", "joint_state",
    "JointResult", "link_key", "link_text", "LINK_TEXTS", "load_joint", "readme_joint_limitation",
    "summary_joint_section",
    "leakage_rows", "learning_curve_panels", "LITERATURE", "load_external", "load_results", "locked_floor_panels",
    "md_table", "MISSING",
    "missing", "model_selection_report", "notebook_results", "NotebookInputsError", "num", "outer_fold_panels",
    "parity_panels", "pct", "phase_map", "pm", "posthoc_report", "prediction_panels", "prediction_report", "prediction_rows",
    "PREDICTION_TASK_COLUMNS", "prediction_task_rows", "PRODUCTION_CONFIG", "provenance", "read_bo_identity",
    "reading", "READING_COLUMNS", "reading_rows", "README_BLOCKS", "readme_blocks", "readme_commit", "README_END", "README_FILES", "readme_language",
    "README_EXTERNAL_FIGURE", "readme_external_finding", "readme_external_limitation",
    "readme_literature_block", "readme_physics_inputs", "readme_split_tables", "README_START", "ReadmeBlockError",
    "replace_section", "report_file", "REPORT_FILES", "REPORT_STEMS", "Results", "scaled_reference", "scheme_text",
    "SELECTION_COLUMNS", "selection_reason",
    "selection_rows", "selection_stability_panels", "SHAP_COLUMNS", "shap_panels", "shap_rows", "share",
    "SPLIT_METHOD_COLUMNS", "split_method_rows", "split_panels", "split_ratios", "summary_external_section",
    "summary_report", "task_frames",
    "task_interpretation", "TASK_STATUS_COLUMNS", "task_status_rows", "TaskResult", "tensile_records", "test_balance",
    "top_systems",
    "tree_panels", "update_readme_blocks", "VERDICT_TEXTS", "write_report",
]
