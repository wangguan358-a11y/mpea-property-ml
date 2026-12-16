"""reports/01_data.md: records, task eligibility, splits and leakage checks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ..export import DATA_CITATION
from .text import bullets, code, dec, figure_links, integer, joined, md_table, MISSING, num, report_file, share
from .results import Results
from .header import header, section
from .posthoc import test_balance


def task_status_rows(results: Results) -> list[dict]:
    """Table 1 of 01_data.md: one row per task, also when the task is not ready."""
    rows = []
    for t in results.selected():
        row = {"task_id": code(t.task_id), "target": code(t.target), "unit": t.unit}
        if t.info is None:
            rows.append({**row, "readiness_reason": "no task.json (prepare has not run)"})
            continue
        split, summary = t.info["split"], t.info["eligibility_summary"]
        base = t.info["base_rule"]
        balance = test_balance(t) or {}
        rows.append({
            **row, "base_rule": code(base["rule"] if base else "null"),
            "n_eligible_records": integer(summary["n_eligible"]), "n_eligible_groups": integer(split["n_eligible_groups"]),
            "n_dev_groups": integer(split["n_dev_groups"]), "n_test_groups": integer(split["n_test_groups"]),
            "test_share": share(balance.get("test_share")), "largest_share": share(balance.get("largest_share")),
            "n_folds": integer(split["n_folds"]), "n_unique_partitions": integer(split["n_unique_partitions"]),
            "evaluation_scope": code(t.scope), "readiness_reason": t.info["readiness_reason"],
        })
    return rows


TASK_STATUS_COLUMNS = (
    ("task_id", "task_id"), ("target", "target"), ("unit", "unit"), ("base_rule", "base_rule"),
    ("n_eligible_records", "n_eligible_records"), ("n_eligible_groups", "n_eligible_groups"),
    ("n_dev_groups", "n_dev_groups"), ("n_test_groups", "n_test_groups"),
    ("test_share", "test records / all records"), ("largest_share", "largest composition group / test records"),
    ("n_folds", "n_folds"),
    ("n_unique_partitions", "n_unique_partitions"), ("evaluation_scope", "evaluation_scope"),
    ("readiness_reason", "readiness_reason"),
)


def _checks(info: Mapping) -> dict:
    return {c["check"]: c for c in info.get("leakage_checks", [])}


def leakage_rows(results: Results) -> list[dict]:
    """Table 2 of 01_data.md: groups, strict groups and the leakage check table per task."""
    rows = []
    for t in results.selected(lambda t: t.prepared):
        checks = _checks(t.info)
        asserts = [c for c in checks.values() if c["method"] == "assert" and c["status"] != "not_applicable"]
        passed = sum(c["status"] == "passed" for c in asserts)
        doi = (checks.get("shared_doi_dev_test") or {}).get("detail") or {}
        system = (checks.get("shared_system_dev_test") or {}).get("detail") or {}
        groups = t.info["groups"]
        rows.append({
            "task_id": code(t.task_id),
            "groups": f"{integer(groups.get('n_groups'))} / {share(groups.get('largest_group_share'))}",
            "strict": f"{integer(groups['strict'].get('n_groups'))} / {share(groups['strict'].get('largest_group_share'))}",
            "asserts": f"{passed}/{len(asserts)}",
            "shared_doi": f"{integer(doi.get('n_test_records'))} records / {integer(doi.get('n_dois'))} publications"
            if doi else MISSING,
            "shared_system": f"{integer(system.get('n_test_records'))} records"
            if system else MISSING,
        })
    return rows


LEAKAGE_COLUMNS = (
    ("task_id", "task_id"), ("groups", "groups / largest group share (comp_key)"),
    ("strict", "strict (comp_key + doi)"), ("asserts", "asserts passed"),
    ("shared_doi", "test records from development publications"),
    ("shared_system", "test records with development element sets"),
)


SHARED_SECTION = "Shared test list (spec 2.3)"
SHARED_COLUMNS = (
    ("task_id", "task_id"), ("scope", "evaluation_scope"), ("test_groups", "test groups"),
    ("test_records", "test records"), ("largest", "largest group / test records"),
    ("previous", "test groups in development under the 2.2 rule"),
)
PAIR_COLUMNS = (("pair", "joint pair"), ("dev", "both in development: compositions (paired records)"),
                ("test", "both in the test set: compositions (paired records)"))


def shared_rows(results: Results) -> list[dict]:
    rows = []
    for t in results.selected(lambda t: t.prepared):
        split, b = t.info["split"], test_balance(t) or {}
        previous = split.get("test_groups_vs_per_task")
        rows.append({
            "task_id": code(t.task_id), "scope": code(t.scope), "test_groups": integer(split["n_test_groups"]),
            "test_records": integer(split["n_test_records"]), "largest": share(b.get("largest_share")),
            "previous": f"{previous['n_dev_under_per_task']} / {previous['n_test_groups']}" if previous else MISSING,
        })
    return rows


def pair_rows(results: Results) -> list[dict]:
    """For each joint pair: compositions with records in both tasks on the same side, and the records
    predicted in both (same record_id and side), from the prepared datasets."""
    rows = []
    for name, pair in results.cfg["joint"]["pairs"].items():
        tasks = [results.tasks.get(task_id) for task_id in pair["tasks"]]
        if any(t is None or not t.prepared or t.dataset() is None for t in tasks):
            continue
        data = [t.dataset() for t in tasks]
        row = {"pair": f"`{name}` ({' + '.join(code(t.task_id) for t in tasks)})"}
        for role in ("dev", "test"):
            parts = [d.loc[d["role"].eq(role)] for d in data]
            groups = set.intersection(*(set(p["group_id"]) for p in parts))
            records = set.intersection(*(set(p["record_id"]) for p in parts))
            row[role] = f"{len(groups)} ({len(records)})"
        rows.append(row)
    return rows


def shared_section(results: Results) -> list[str]:
    """The shared test list of protocol 2.3 (only with split.holdout: shared)."""
    split = results.cfg["split"]
    if split["holdout"] != "shared":
        return []
    cut = split["max_test_group_share"] * split["test_size"]
    return section(SHARED_SECTION, [
        (f"One list of test groups for every task (`data/processed/holdout.csv`), drawn from the record counts of every "
         f"configured task, never from a property value: groups holding more than {cut:.0%} of a task's records stay in "
         f"development; the others, sorted by the tasks they have (rarest first), their largest share and their id, "
         f"give one test group in every {round(1 / split['test_size'])} (seed {split['random_state']}). A task falls "
         f"back to exploratory CV when it has no test group, fewer than 3 development groups, more test than development "
         f"records, or one group above {split['max_test_group_share']:.0%} of its test records."),
        "",
        md_table(shared_rows(results), SHARED_COLUMNS), "",
        md_table(pair_rows(results), PAIR_COLUMNS), "",
        bullets([
            ("The new test set is not new data: most of its compositions were development data under 2.2 (last "
             "column), and the rules and feature hypotheses were written after those results had been seen. The "
             "models are retrained, so nothing leaks directly, but it is not a fresh independent test."),
            ("The most-studied alloys no longer enter the test set, so the test scores describe less-studied alloys."),
            ("Few compositions have both properties of a joint pair on the test side, so the joint evaluation's test "
             "side has wide intervals; its development side stays the main evidence."),
            ("The list separates compositions only: alloys of one publication can still sit on both sides "
             "(test records from development publications: table below)."),
        ]),
    ])


def data_quality_lines(results: Results) -> list[str]:
    q = results.quality
    if q is None:
        return ["_data/processed/quality_report.json is missing (prepare has not run)._"]
    missing_attrs = {k: v for k, v in q["element_dict_missing"].items() if v}
    e_rom = q["e_rom_check"]
    attrs = joined(f"{k} ({', '.join(v)})" for k, v in missing_attrs.items())
    groups, strict = q["groups"], q["groups"]["strict"]
    lines = [
        (f"Raw data {q['raw_rows']} rows × {q['raw_columns']} columns; after removing {q['duplicate_rows_removed']} "
          f"exact duplicate rows, {q['records']} records from {q['sources']} publications."),
        (f"{q['composition_invalid']['n']} records with an invalid composition, {q['numeric_invalid']['n']} with "
          "non-numeric values."),
        (f"{len(q['elements'])} elements (element dictionary: {q['element_dict_source']['source']}). Missing "
          "attributes: " + attrs + " (never filled by guesswork)."),
        (f"Rule-of-mixtures modulus `d_e_rom` against `e_calc_src` of the source data: r = {dec(e_rom['pearson_r'], 3)} "
          f"over {e_rom['n_pairs']} pairs, median absolute difference {num(e_rom['median_abs_diff_gpa'])} GPa "
          "(`e_calc_src` is not used in its place)."),
        (f"Default groups (comp_key): {groups['n_groups']}, largest group share {share(groups['largest_group_share'])}; "
          f"strict version: {strict['n_groups']}, largest {share(strict['largest_group_share'])} (all records)."),
    ]
    if results.sql_checks:
        ok = sum(bool(v.get("match")) for v in results.sql_checks.values())
        lines.append((f"PostgreSQL mode, SQL against pandas: {ok}/{len(results.sql_checks)} checks match "
                       "(`data/processed/sql_checks.json`)."))
    return lines


def top_systems(results: Results, n: int | None = None) -> list[tuple[str, int]]:
    n = int(results.cfg["report"]["highlight_systems"]) if n is None else n
    counts = results.system_counts()
    return [(str(k), int(v)) for k, v in counts.head(n).items()]


def conclusions_data(results: Results) -> list[str]:
    """Conclusions of 01_data.md (also shown by notebook 01)."""
    tasks = results.selected()
    ready = [t for t in tasks if t.ready]
    not_ready = [t for t in tasks if not t.ready]
    out = []
    text = f"{len(ready)}/{len(tasks)} tasks can be modeled (" + joined(f"`{t.task_id}`: {t.scope}" for t in ready) + ")."
    if not_ready:
        reasons = joined(f"`{t.task_id}` ({t.info['readiness_reason'] if t.info else 'prepare has not run'})"
                         for t in not_ready)
        text += " Not modeled: " + reasons + ". Only the data and the status are saved; no placeholder result is made."
    out.append(text)
    prepared = [t for t in tasks if t.prepared and t.info["groups"].get("n_groups")]
    if prepared:
        default = [t.info["groups"]["largest_group_share"] for t in prepared]
        strict = [t.info["groups"]["strict"]["largest_group_share"] for t in prepared]
        out.append((f"With the default composition groups (comp_key), the largest group holds {share(min(default))}–"
            f"{share(max(default))} of a task. The strict version (comp_key + doi) raises this to {share(min(strict))}–"
            f"{share(max(strict))}, because popular compositions link many publications; it cannot give balanced folds, "
            "so it is used only for the split-sensitivity diagnosis."))
    if "ys_ht" in results.tasks and results.tasks["ys_ht"].prepared and results.tasks["ys_ht"].info["base_rule"]:
        counts = results.tasks["ys_ht"].info["base_rule"]["status_counts"]
        out.append((f"The `ys_ht` reference value (room-temperature YS of the same publication, composition, processing and test "
            f"type) is confirmed for {counts['confirmed']} records. The {counts['reference_pending']} reference_pending "
            f"records (several candidate values) and {counts['reference_missing']} reference_missing records (no "
            "candidate) were dropped, not filled with the first value or a mean. Reference and target share a group "
            "(checked by an assert)."))
    if "e_exp" in results.tasks and results.tasks["e_exp"].prepared and results.quality:
        counts = results.tasks["e_exp"].info["base_rule"]["status_counts"]
        e_rom = results.quality["e_rom_check"]
        out.append((f"The `e_exp` reference value is the rule-of-mixtures modulus `d_e_rom`, computable for {counts['computed']} "
            f"records; the {counts['base_missing']} records with an element lacking a modulus are base_missing. "
            f"`d_e_rom` correlates with the source's computed value `e_calc_src` at r = {dec(e_rom['pearson_r'], 3)} "
            f"(median absolute difference {num(e_rom['median_abs_diff_gpa'])} GPa) and does not replace it. Figure B2 "
            "(development records only) shows its relation to the measured values."))
    systems = top_systems(results)
    if systems:
        listed = joined(f"{s} ({n} records)" for s, n in systems)
        out.append(("The alloy systems with most records are " + listed + ". All systems are modeled together, so the "
            "conclusions mainly reflect these; treat predictions for sparse systems (light alloys with Li, Mg or rare "
            "earths, for example) with care."))
    checked = [t for t in ready]
    if checked:
        all_ok = all(c["status"] in ("passed", "not_applicable") for t in checked for c in t.info["leakage_checks"]
                     if c["method"] == "assert")
        shared = [((_checks(t.info).get("shared_doi_dev_test") or {}).get("detail") or {}).get("n_test_records")
                  for t in checked]
        shared = [s for s in shared if s is not None]
        text = ("The leakage asserts (development and test groups apart, every fold apart, set 0 equal to cv_fold, one "
                 f"group per composition) {'all passed' if all_ok else 'did not all pass'} for the {len(checked)} "
                 "prepared tasks.")
        if shared:
            text += (f" The test side holds {min(shared)}–{max(shared)} records from publications also in development, "
                      "which includes interpolation within known laboratory series, so it is an easier test than "
                      "predicting an entirely new system.")
        out.append(text)
    return out


def data_report(results: Results, figures: Mapping[str, Sequence[str]], created_at: str, report_commit: str | None) -> str:
    lines = header(results, "01 Data overview and preprocessing", "data", created_at,
                   report_commit)
    lines += section("Task status", md_table(task_status_rows(results), TASK_STATUS_COLUMNS))
    lines += shared_section(results)
    lines += section("Data quality and leakage checks", [
        bullets(data_quality_lines(results)), "", md_table(leakage_rows(results), LEAKAGE_COLUMNS),
    ])
    lines += section("Main figures", figure_links(figures, (
        ("a1_target_distributions", "A1 Target distributions"),
        ("b1_reference_rt", "B1 ys_ht: non-room-temperature YS against the room-temperature reference (y=x, development only)"),
        ("b2_physics_rom_e", "B2 e_exp: measured against the rule of mixtures (y=x, development only)"),
    )))
    systems = top_systems(results)
    if systems:
        lines += section("Colours in the figures", [
            (f"Only the {len(systems)} alloy systems with most records get their own colour; the rest are grey "
              "`Other systems` (one colour does not mean the same processing or test conditions)."),
            "",
            md_table([{"system": s, "n": n} for s, n in systems], (("system", "system_key"), ("n", "records"))),
        ])
    lines += section("Conclusions", bullets(conclusions_data(results)))
    lines += section("Next steps", bullets([
        (f"Model selection: `reports/{report_file('02_model_selection')}`. All figures are in `figures/01_data/` "
          "(A2–A6, B4)."),
        ("Open decisions: whether records without a test temperature count as room temperature "
          "(`missing_temperature_as_rt`, only after checking the source), and whether to resolve the `ys_ht` "
          "reference_pending records by hand with `reference.by_record`."),
    ]))
    lines += [f"_Data source: {DATA_CITATION} (Apache-2.0). The reports and figures are derived from it._", ""]
    return "\n".join(lines)
