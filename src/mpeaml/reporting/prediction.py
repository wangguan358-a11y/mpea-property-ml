"""reports/04_prediction.md: the example predictions and their input-coverage status."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence

from ..features import COVERAGE_STATES
from .text import (
    bullets, code, COVERAGE_ABBR, figure_links, joined, md_table, MISSING, missing, num, report_file, scheme_text, tx,
)
from .results import Results
from .header import header, section


def _cell(row: Mapping) -> str:
    if row["status"] != "predicted":
        return MISSING
    text = num(row["predicted"])
    if not missing(row["predicted_std"]):
        text += f" ± {num(row['predicted_std'])}"
    if not missing(row["base_y"]):
        diff = float(row["predicted"]) - float(row["base_y"])
        sign = "+" if diff >= 0 else ""
        text += f" (reference {num(row['base_y'])}, difference {sign}{num(diff)})"
    return f"{text} [{COVERAGE_ABBR.get(row['coverage_status'], row['coverage_status'])}]"


def prediction_rows(results: Results) -> tuple[list[dict], list[tuple[str, str]]]:
    """Table 1 of 04_prediction.md: one row per alloy, one column per task."""
    table = results.predictions
    if table is None:
        return [], []
    tasks = [t for t in results.task_ids if t in set(table["task_id"])]
    rows = []
    for alloy, part in table.groupby("alloy_id", sort=False):
        first = part.iloc[0]
        temperature = MISSING if missing(first["test_temperature"]) else f"{float(first['test_temperature']):g} °C"
        row = {"alloy": code(alloy), "formula": first["formula"],
               "conditions": f"{first['processing'] or MISSING} / {first['test_type'] or MISSING} / {temperature}"}
        for r in part.to_dict("records"):
            row[r["task_id"]] = _cell(r)
        rows.append(row)
    columns = [("alloy", "alloy_id"), ("formula", "formula"),
               ("conditions", "processing / test / temperature")]
    columns += [(t, f"{t} ({results.tasks[t].unit})") for t in tasks]
    return rows, columns


def _reason_code(reason) -> list[str]:
    if missing(reason):
        return []
    return [part.split(":", 1)[0].strip() for part in str(reason).split(";") if part.strip()]


def prediction_task_rows(results: Results) -> list[dict]:
    """Table 2 of 04_prediction.md: predicted / not predicted counts and reasons per task."""
    table = results.predictions
    if table is None:
        return []
    rows = []
    for task_id, part in table.groupby("task_id", sort=False):
        done = part["status"].eq("predicted")
        reasons = Counter(c for r in part.loc[~done, "reason"] for c in _reason_code(r))
        scheme = part["scheme_id"].dropna()
        rows.append({
            "task_id": code(task_id), "model": scheme_text(scheme.iloc[0]) if len(scheme) else tx(NO_USABLE_MODEL),
            "n_predicted": int(done.sum()), "n_not": int((~done).sum()),
            "coverage": ", ".join(f"{COVERAGE_ABBR[s]} {int(part['coverage_status'].eq(s).sum())}" for s in COVERAGE_STATES),
            "reasons": ", ".join(f"`{k}` {v}" for k, v in reasons.most_common()) or MISSING,
        })
    return rows


NO_USABLE_MODEL = "no model passed the check"
PREDICTION_TASK_COLUMNS = (
    ("task_id", "task_id"), ("model", "model"), ("n_predicted", "alloys predicted"),
    ("n_not", "alloys not predicted"),
    ("coverage", "coverage (In / Partial / Strong)"),
    ("reasons", "reasons for no prediction (count)"),
)


def conclusions_prediction(results: Results) -> list[str]:
    """Conclusions of 04_prediction.md (also shown by notebook 04)."""
    table = results.predictions
    if table is None:
        return ["No predictions. Run `python -m mpeaml.predict --input examples/new_alloys.csv`."]
    out = []
    strong = table.loc[table["coverage_status"].eq("Strong extrapolation")]
    if len(strong):
        grouped = strong.groupby("alloy_id", sort=False)["task_id"].apply(list)
        listed = joined(f"`{a}` ({', '.join(t)})" for a, t in grouped.items())
        out.append(("Strong extrapolation (several inputs outside the development data): " + listed
                     + ". Do not rely on these predictions as they are."))
    else:
        out.append("No prediction was a Strong extrapolation.")
    rows = prediction_task_rows(results)
    skipped = [r for r in rows if r["n_not"]]
    if skipped:
        listed = "; ".join(f"{r['task_id']} {r['n_not']} ({r['reasons']})"
                                   for r in skipped)
        out.append(("Alloy × task pairs not predicted, with reasons: " + listed + ". A task whose required input is "
                     "missing returns an empty prediction with the reason; the reference value never stands in for the "
                     "model's prediction."))
    unusable = [r["task_id"] for r in rows if r["model"] == tx(NO_USABLE_MODEL)]
    if unusable:
        out.append(f"Tasks whose model did not pass the check ({joined(unusable)}) were not predicted.")
    out.append(("Predictions are not measurements. Input coverage is a risk indicator, not a confidence level (element "
                 "combinations and descriptor ranges are not checked). The `rt_ys` of the example is illustrative, not "
                 "measured. Tree models do not extrapolate along a test condition outside the development range: "
                 "they return about their value at the edge of the range, so such a prediction shows the flag, not a "
                 "trend."))
    out.append(("Running `predict` without `--no-log` appends to `predictions/prediction_log.csv`. After the "
                 "experiments, fill in `actual`, `actual_date` and `abs_error` to collect external validation data. New "
                 "experimental data never enter training automatically."))
    return out


def prediction_report(results: Results, figures: Mapping[str, Sequence[str]], created_at: str,
                      report_commit: str | None) -> str:
    lines = header(results, "04 Predictions for new alloys (example)", "prediction",
                   created_at, report_commit)
    rows, columns = prediction_rows(results)
    source = results.predictions_file or "(no prediction file)"
    lines += section("Prediction summary", [
        f"Input: `examples/new_alloys.csv`; output: `{source}`.",
        "",
        md_table(rows, columns) if rows else "_No prediction file._",
        "",
        ("_Cells: prediction (± predictive SD for GP); for tasks with a reference value, the reference and the "
          "difference; [ ] is the input-coverage status; — means not predicted._"),
    ])
    lines += section("Counts and reasons per task",
                     md_table(prediction_task_rows(results), PREDICTION_TASK_COLUMNS))
    lines += section("Main figures", figure_links(figures, (
        ("predictions", "Predictions and reference values per task (marker shape: coverage)"),)))
    lines += section("Conclusions", bullets(conclusions_prediction(results)))
    lines += section("Next steps", bullets([
        (f"Overall summary: `reports/{report_file('summary')}`. The full warnings are in the `warnings` column of the "
          "prediction file."),
        ("To predict alloys with elements outside the dictionary, add them to `elements.extra` and re-run from "
          "`prepare`."),
    ]))
    return "\n".join(lines)
