"""reports/06_posthoc.md and the post-hoc parts of the README: the Reading column, the note on test
MAE below CV MAE, the hold-out limitation and the post-hoc block.

Everything here was added on 2026-12-05, after the results of reports 01-05 had been seen; the rules
are in docs/design_decisions.md (Post-hoc additions). Nothing here changes the baseline check or any
recorded result: the Reading is a classification of recorded values, and the scaled reference and the
hv sensitivity are read from runs/posthoc/posthoc.json (written by `python -m mpeaml.posthoc`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ..export import DATA_CITATION
from ..fileio import read_csv
from ..selection import improvement_pct
from ..posthoc import BLANK_TEMPERATURE_FILE, folder as posthoc_folder
from .text import (
    bullets, code, dec, joined, L, md_table, MISSING, missing, num, pct, pm, PROPERTY_NAMES, share, tx,
)
from .results import Results, TaskResult
from .header import header, section
from .bo import (
    bo_unavailable, init_hit_text, publication_conclusion, publication_rows,
    PUBLICATION_COLUMNS, rule_conclusions, surrogate_conclusion,
)

POSTHOC_DATE = "2026-12-05"
CV_ONLY_ABOVE = 0.40          # largest composition group's share of the test records (Reading rule 2)
MIN_CV_R2 = 0.3               # CV R² below this reads "indicative" (Reading rule 3)
READINGS = {"not_shown": ("示さない", "not shown"), "cv_only": ("CV のみ", "CV only"),
            "indicative": ("参考", "indicative"), "usable": ("利用可", "usable")}
SCALED_NAME = ("室温の耐力からの換算値", "scaled reference")


# ------------------------------------------------------------------ inputs


def test_balance(t: TaskResult) -> dict | None:
    """Development and test records and the largest composition group of the test set."""
    data = t.dataset()
    if data is None or "role" not in data.columns:
        return None
    test = data.loc[data["role"].eq("test")]
    n_dev, n_test = int(data["role"].eq("dev").sum()), int(len(test))
    if not n_test:
        return {"n_dev": n_dev, "n_test": 0, "test_share": 0.0, "largest": 0, "largest_share": None, "system": None}
    sizes = test.groupby("group_id").size()
    group = sizes.idxmax()
    return {"n_dev": n_dev, "n_test": n_test, "test_share": n_test / (n_dev + n_test), "largest": int(sizes.max()),
            "largest_share": float(sizes.max() / n_test),
            "system": str(test.loc[test["group_id"].eq(group), "system_key"].iloc[0])}


def scaled_reference(results: Results, task_id: str) -> dict | None:
    return ((results.posthoc or {}).get("scaled_reference") or {}).get(task_id)


def needs_scaled_reference(t: TaskResult) -> bool:
    return ((t.info or {}).get("base_rule") or {}).get("rule") == "reference_rt"


def control_name(t: TaskResult, key: str) -> str:
    from .readme import base_reference

    if key == "mean":
        return L("平均値", "mean")
    if key == "base":
        return base_reference(t) or L("基準値", "reference value")
    return tx(SCALED_NAME)


def test_controls(results: Results, t: TaskResult) -> dict[str, float]:
    """Test MAE of every control of the task: mean, base (with a reference value), scaled reference."""
    l1 = t.evaluation["layer1"]
    out = {"mean": float(l1["mean_mae_test"])}
    if not missing(l1.get("base_mae_test")):
        out["base"] = float(l1["base_mae_test"])
    ref = scaled_reference(results, t.task_id)
    if ref is not None and ref.get("test_mae") is not None:
        out["scaled"] = float(ref["test_mae"])
    return out


def reading(results: Results, t: TaskResult) -> dict:
    """Reading (post-hoc), in order: not_shown (the check was not passed), cv_only (largest test group
    above CV_ONLY_ABOVE of the test records), indicative (test improvement on the strongest control
    below report.reference_only_below_pct, or CV R² below MIN_CV_R2), usable. key None: an input is
    missing (e.g. the scaled reference before `python -m mpeaml.posthoc`)."""
    if not t.evaluated or not t.evaluation["usable"]:
        return {"key": "not_shown"}
    balance = test_balance(t)
    if balance is None or (needs_scaled_reference(t) and scaled_reference(results, t.task_id) is None):
        return {"key": None}
    out = {"balance": balance}
    if balance["largest_share"] is not None and balance["largest_share"] > CV_ONLY_ABOVE:
        return {"key": "cv_only", **out}
    controls = test_controls(results, t)
    strongest = min(controls, key=controls.get)
    test_mae = float(t.evaluation["layer1"]["test_mae"])
    improvement = improvement_pct(controls[strongest], test_mae)
    r2 = t.selection["cv_metrics"].get("r2_mean")
    threshold = float(results.cfg["report"]["reference_only_below_pct"])
    weak = improvement is None or improvement < threshold
    low_r2 = missing(r2) or float(r2) < MIN_CV_R2
    out.update(strongest=strongest, strongest_mae=controls[strongest], improvement=improvement, cv_r2=r2,
               weak=weak, low_r2=low_r2, threshold=threshold)
    return {"key": "indicative" if weak or low_r2 else "usable", **out}


def reading_text(results: Results, t: TaskResult) -> str:
    key = reading(results, t)["key"]
    return MISSING if key is None else L(*READINGS[key])


# --------------------------------------------------------- README pieces


def test_below_cv_note(results: Results) -> str:
    """Why some tasks have a test MAE below their CV MAE, with the recorded numbers."""
    rows = []
    for t in results.evaluated:
        if not t.has_test:
            continue
        l1, s = t.evaluation["layer1"], t.selection
        if float(l1["test_mae"]) < float(s["cv_metrics"]["mae_mean"]):
            rows.append((t, float(l1["test_mae"]), float(s["cv_metrics"]["mae_mean"]), float(l1["floor_mae_test"]),
                         float(s["floor_mae"])))
    if not rows:
        return ""
    listed = L("、", ", ").join(
        L(f"`{t.task_id}`（テスト {num(test)}、CV {num(cv)}；基準の MAE はテスト {num(ft)}、CV {num(fc)}）",
          f"`{t.task_id}` (test {num(test)} vs CV {num(cv)}; baseline MAE {num(ft)} on the test set vs {num(fc)} in CV)")
        for t, test, cv, ft, fc in rows)
    easier = [t for t, _, _, ft, fc in rows if ft < fc]
    k = sorted({t.selection["n_folds"] for t, *_ in rows})
    fraction = " / ".join(f"{n - 1}/{n}" for n in k)
    text = L(f"**テスト MAE が CV MAE より小さいタスク**：{listed}。", f"**Test MAE below CV MAE**: {listed}.")
    if easier:
        names = L("、", ", ").join(f"`{t.task_id}`" for t in easier)
        text += L(f"{names} ではテストセットが基準にとっても易しく（基準の MAE がテストのほうが小さい）、",
                  f" For {names} the test set is easier for the baseline too (its baseline MAE is smaller there), and")
        text += L("また最終モデルは開発データ全体で学習するのに対し、CV の各学習はその "
                  f"{fraction} しか使わない。", f" the final model is trained on all development records, while each CV "
                  f"fit sees {fraction} of them.")
    else:
        text += L(f"最終モデルは開発データ全体で学習するのに対し、CV の各学習はその {fraction} しか使わない。",
                  f" The final model is trained on all development records, while each CV fit sees {fraction} of them.")
    return text


def property_label(task_id: str) -> tuple[str, str]:
    """(property name with the task id, property name alone) in the current README language, e.g.
    ('引張強さ（`uts_t`）', '引張強さ'); a task without a display name shows its id in both."""
    if task_id not in PROPERTY_NAMES:
        return f"`{task_id}`", f"`{task_id}`"
    name = L(*PROPERTY_NAMES[task_id])
    if name.split()[0] not in ("Vickers", "Young's"):      # proper names keep their capital inside a sentence
        name = name[:1].lower() + name[1:]
    return L(f"{name}（`{task_id}`）", f"{name} (`{task_id}`)"), name


def latin_gap(before: str) -> str:
    """The space that Japanese text keeps after Latin text or code: 「`x` は」 but 「伸びは」."""
    return " " if before[-1:].isascii() else ""


def holdout_limitation(results: Results) -> str:
    """The README limitation on the group hold-out, with the numbers of the tasks read "CV only" (property
    name with the task id at the first mention, the name alone after it)."""
    cv_only = [(t, reading(results, t)["balance"]) for t in results.evaluated
               if reading(results, t)["key"] == "cv_only"]
    head = L("- **グループ単位のホールドアウト：** 組成グループの 5 分の 1 をランダムにテストセットにした",
             "- **Group hold-out:** a random fifth of the composition groups form the test set")
    if cv_only:
        parts = []
        for t, b in cv_only:
            label, _ = property_label(t.task_id)
            parts.append(L(
                f"{label}{latin_gap(label)}では {b['largest']} 件のレコードを持つ {b['system']} の 1 グループがテストセットに入った"
                f"ため、{b['n_dev'] + b['n_test']} 件中 {b['n_test']} 件（{share(b['test_share'])}）がテストセットになり（うち "
                f"{share(b['largest_share'])} がこのグループ）、開発データには {b['n_dev']} 件しか残らなかった",
                f"for {label} the hold-out drew one {b['system']} group of {b['largest']} records into the test set, "
                f"which then held {b['n_test']} of the {b['n_dev'] + b['n_test']} records ({share(b['test_share'])}; the "
                f"group fills {share(b['largest_share'])} of them) and left {b['n_dev']} for development"))
        text = L("。", "; ").join(parts)
        names = L("、", ", ").join(property_label(t.task_id)[1] for t, _ in cv_only)
        body = L(f"。{text}。そこで、{names}{latin_gap(names)}は CV の結果だけで評価する",
                 f"; {text}, so {names} is read from CV only")
    else:
        body = ""
    return head + body + L("。", ".")


def indicative_limitation(results: Results) -> list[str]:
    """One README limitation bullet for the tasks read "indicative", each with its reason from the rule.
    The heading names each property with its task id, the reasons use the property name alone."""
    found = []
    for t in results.evaluated:
        r = reading(results, t)
        if r["key"] != "indicative":
            continue
        en = []
        if r["weak"]:
            en.append(f"only {pct(r['improvement'])} better than the best simple baseline "
                      f"({control_name(t, r['strongest'])})")
        if r["low_r2"]:
            en.append(f"CV R² {dec(r['cv_r2'])}")
        weak_ja = f"最良のベースライン（{control_name(t, r['strongest'])}）に対する改善が {pct(r['improvement'])} にとどま" \
            if r["weak"] else ""
        if r["weak"] and r["low_r2"]:
            ja = f"{weak_ja}り、CV の R² も {dec(r['cv_r2'])} と低い"
        elif r["weak"]:
            ja = f"{weak_ja}る"
        else:
            ja = f"CV の R² が {dec(r['cv_r2'])} と低い"
        found.append((*property_label(t.task_id), ", ".join(en), ja))
    if not found:
        return []
    heads = [head for head, _, _, _ in found]
    if len(found) == 1:
        _, _, en, ja = found[0]
        return [L(f"- **{heads[0]}{latin_gap(heads[0])}は参考扱い：** {ja}。",
                  f"- **{heads[0][:1].upper() + heads[0][1:]} is indicative only:** {en}.")]
    names_ja = "、".join(heads[:-1]) + ("、" if heads[-1].startswith("`") else "と") + heads[-1]
    names_en = ", ".join(heads[:-1]) + " and " + heads[-1]
    return [L(f"- **{names_ja}{latin_gap(names_ja)}は参考扱い：** "
              + "。".join(f"{name}{latin_gap(name)}は{latin_gap(ja[0])}{ja}" for _, name, _, ja in found) + "。",
              f"- **{names_en[:1].upper() + names_en[1:]} are indicative only:** "
              + "; ".join(f"{name} {en}" for _, name, en, _ in found) + ".")]


def best_direct(t: TaskResult) -> dict | None:
    table = t.table("physics_base_comparison")
    if table is None or table.empty:
        return None
    row = table.loc[table["role"].eq("best_direct")]
    return None if row.empty else row.iloc[0].to_dict()


# ---------------------------------------------------------------- report


READING_COLUMNS = (
    ("task_id", "task_id"), ("check", "beats baseline (check fixed before testing)"),
    ("largest", "largest test group / test records"), ("strongest", "strongest control (test MAE)"),
    ("test", "test MAE"), ("improvement", "improvement on the strongest control"), ("cv_r2", "CV R²"),
    ("reading", "Reading (post-hoc)"),
)


def reading_rows(results: Results) -> list[dict]:
    rows = []
    for t in results.selected():
        r = reading(results, t)
        b = r.get("balance") or {}
        rows.append({
            "task_id": code(t.task_id),
            "check": MISSING if not t.evaluated else ("yes" if t.evaluation["usable"] else "no"),
            "largest": f"{b['largest']} / {b['n_test']} ({share(b['largest_share'])})" if b else MISSING,
            "strongest": f"{control_name(t, r['strongest'])} {num(r['strongest_mae'])}" if "strongest" in r else MISSING,
            "test": num(t.evaluation["layer1"].get("test_mae")) if t.has_test else MISSING,
            "improvement": pct(r.get("improvement")) if "improvement" in r else MISSING,
            "cv_r2": dec(t.selection["cv_metrics"].get("r2_mean")) if t.trained else MISSING,
            "reading": MISSING if r["key"] is None else READINGS[r["key"]][1],
        })
    return rows


BALANCE_COLUMNS = (
    ("task_id", "task_id"), ("records", "development / test records"), ("test_share", "test share of records"),
    ("largest", "largest test group (records, system)"), ("largest_share", "largest group / test records"),
)


def balance_rows(results: Results) -> list[dict]:
    rows = []
    for t in results.selected(lambda t: t.prepared):
        b = test_balance(t)
        if b is None:
            continue
        rows.append({"task_id": code(t.task_id), "records": f"{b['n_dev']} / {b['n_test']}",
                     "test_share": share(b["test_share"]),
                     "largest": f"{b['largest']} ({b['system']})" if b["n_test"] else MISSING,
                     "largest_share": share(b["largest_share"])})
    return rows


def scaled_reference_rows(results: Results, t: TaskResult) -> list[dict]:
    ref, s, l1 = scaled_reference(results, t.task_id), t.selection, t.evaluation["layer1"]
    table = t.table("physics_base_comparison")
    base = None if table is None else table.loc[table["role"].eq("base_control")]
    rows = []
    if base is not None and not base.empty:
        rows.append({"scheme": f"base control ({control_name(t, 'base')})",
                     "cv": pm(base.iloc[0]["cv_mae_mean"], base.iloc[0]["cv_mae_std"]), "test": num(l1.get("base_mae_test"))})
    rows.append({"scheme": f"scaled reference (× {dec(ref['ratio_dev'], 3)}, post-hoc)",
                 "cv": pm(ref["cv_mae_mean"], ref["cv_mae_std"]), "test": num(ref["test_mae"])})
    direct = best_direct(t)
    if direct:
        rows.append({"scheme": f"best `direct` model: {code(direct['scheme_id'])}",
                     "cv": pm(direct["cv_mae_mean"], direct["cv_mae_std"]), "test": MISSING})
    rows.append({"scheme": f"selected model: {code(s['scheme_id'])}",
                 "cv": pm(s["cv_metrics"]["mae_mean"], s["cv_metrics"]["mae_std"]), "test": num(l1.get("test_mae"))})
    return rows


def blank_temperature_rows(results: Results) -> list[dict]:
    """The excluded records by publication: doi, records, composition examples."""
    path = posthoc_folder() / BLANK_TEMPERATURE_FILE
    if not path.is_file():
        return []
    table = read_csv(path)
    rows = []
    for doi, part in table.groupby("doi", sort=False):
        examples = list(dict.fromkeys(part["formula"].astype(str)))
        shown = joined(f"`{f}`" for f in examples[:3]) + (f" (+{len(examples) - 3})" if len(examples) > 3 else "")
        rows.append({"doi": doi, "n": len(part), "examples": shown})
    return sorted(rows, key=lambda r: (-r["n"], r["doi"]))


def posthoc_report(results: Results, figures: Mapping[str, Sequence[str]], created_at: str,
                   report_commit: str | None) -> str:
    lines = header(results, "06 Post-hoc analyses (added after the first results)", "posthoc", created_at, report_commit)
    lines += [(f"> Added on {POSTHOC_DATE}, with every result of reports 01–05 already seen. The rules "
               "were written into the code and `docs/design_decisions.md` (Post-hoc additions) before these results "
               "were produced. Nothing here changes the test split, the folds, the selection rules, the "
               "hyperparameters, the baseline check or the hypothesis library, and the test set is not used to choose "
               "anything. Every addition, with the commit that fixed its rule and the commit of its results, is listed "
               "in [docs/audit.md](../docs/audit.md)."), ""]
    if results.posthoc is None:
        lines += section("Status", ["No post-hoc result (`runs/posthoc/posthoc.json`). Run `python -m mpeaml.posthoc`, "
                                    "then `python -m mpeaml.report`."])
    threshold = results.cfg["report"]["reference_only_below_pct"]
    note = test_below_cv_note(results)
    lines += section("1. Reading of the results (post-hoc)", [
        bullets([
            "Did not pass the baseline check (fixed before testing) → **not shown**.",
            f"The largest composition group of the test set holds more than {CV_ONLY_ABOVE:.0%} of the test records "
            "→ **CV only**.",
            f"The test MAE improves on the strongest control by less than {threshold:g}% "
            f"(`report.reference_only_below_pct`), or the CV R² is below {MIN_CV_R2:g} → **indicative**.",
            "Otherwise → **usable**.",
            "Strongest control: the smallest test MAE among the mean control, the base control (tasks with a "
            "reference value) and, for tasks with a room-temperature reference, the scaled reference of section 2.",
        ]), "",
        md_table(reading_rows(results), READING_COLUMNS), "",
        *([note.replace("**", ""), ""] if note else []),
    ])
    tasks = [t for t in results.evaluated if scaled_reference(results, t.task_id) is not None and t.has_test]
    for t in tasks:
        ref = scaled_reference(results, t.task_id)
        s, l1 = t.selection, t.evaluation["layer1"]
        lines += section(f"2. Scaled reference for `{t.task_id}`", [
            (f"Prediction = the room-temperature yield strength of the same alloy state × the mean ratio of the "
             f"development records ({dec(ref['ratio_dev'], 4)}). In CV the ratio comes from the training folds only "
             f"({ref['n_reps']} × {ref['n_folds'] // ref['n_reps']} folds of selection); for the test set from "
             "all development records. Not a selection candidate; the base control of the check is unchanged."), "",
            md_table(scaled_reference_rows(results, t), (("scheme", "scheme"), ("cv", f"CV MAE ± SD ({t.unit})"),
                                                         ("test", f"test MAE ({t.unit})"))), "",
            bullets([
                (f"The selected model improves on the scaled reference by "
                 f"{pct(improvement_pct(ref['cv_mae_mean'], s['cv_metrics']['mae_mean']))} in CV and "
                 f"{pct(improvement_pct(ref['test_mae'], l1['test_mae']))} on the test set."),
                ("The best `direct` model predicts the value itself instead of the ratio; the room-temperature value "
                 "is still one of its input columns."),
                (f"`{t.task_id}` needs the measured room-temperature yield strength of the same alloy state as an input. "
                 "It extrapolates a known room-temperature value to high temperature; it is not a design-stage "
                 "prediction."),
            ]),
        ])
    bo_lines = [bo_unavailable(results)] if bo_unavailable(results) else [
        *rule_conclusions(results), *([init_hit_text(results.bo.record)] if init_hit_text(results.bo.record) else [])]
    lines += section("3. Domain-rule baselines in the BO simulation", [
        ("Two strategies added to the retrospective simulation (logged in `bo.change_log`): `rule_al` picks the "
         "remaining candidate with the highest Al atomic fraction (Kao et al. 2009), `rule_low_vec` the one with the "
         "lowest VEC (Guo et al. 2011: low VEC favours BCC). Both share the random initial designs of each seed; ties "
         f"go to the smaller `candidate_id`. Full tables: `reports/05_bo.md`."), "",
        bullets(bo_lines),
    ])
    b = (results.posthoc or {}).get("blank_temperature")
    if b:
        m, s, e = b["main"], b["sensitivity"], b["excluded"]
        lines += section(f"4. `{b['task_id']}` records without a test temperature", [
            (f"{e['n_records']} records from {e['n_dois']} publications are excluded from `{b['task_id']}` only because "
             "their test temperature is blank (`condition_missing`). Listed by publication for checking against the "
             f"sources; {e['n_in_test_compositions']} of them have a composition of an `{b['task_id']}` test group."), "",
            md_table(blank_temperature_rows(results), (("doi", "doi"), ("n", "records"),
                                                        ("examples", "compositions (examples)"))), "",
            (f"Sensitivity: with these records counted as room temperature, after removing those whose composition is "
             f"in a test group, the locked scheme {code(b['scheme_id'])} (same columns and parameters) is scored by "
             f"composition-grouped CV ({s['n_reps']} × {s['n_folds']} folds, drawn by the rule of `prepare`). "
             "No reselection, no test set; the main result and the default `missing_temperature_as_rt: {}` are "
             "unchanged."), "",
            md_table([
                {"run": "main result (selection)", "records": f"{m['n_records']} / {m['n_groups']}",
                 "cv": pm(m["cv_mae_mean"], m["cv_mae_std"])},
                {"run": "blank temperature as room temperature (post-hoc)", "records": f"{s['n_records']} / {s['n_groups']}",
                 "cv": pm(s["cv_mae_mean"], s["cv_mae_std"])},
            ], (("run", "run"), ("records", "development records / groups"), ("cv", f"CV MAE ± SD ({results.tasks[b['task_id']].unit})"))),
            "",
            (f"_{s['n_added']} records added in {s['n_new_groups']} groups; {s['n_main_dev_missing']} development "
             f"records of the main result are not in the sensitivity set ({s['n_main_dev_merged_into_added']} of them "
             "merged into an added record with the same publication, inputs and value). The folds differ from the "
             "main ones because the records differ._"),
        ])
    lines += section("5. Split balance (diagnostic)", [
        md_table(balance_rows(results), BALANCE_COLUMNS), "",
        ("The hold-out takes a fifth of the composition groups, not of the records, by one rule for every task. With "
         "uneven group sizes one group can dominate a small test set. A later protocol version will draw the hold-out "
         "stratified by group size; this version keeps the split as drawn."),
    ])
    if not bo_unavailable(results) and results.bo.record.get("publications"):
        rec = results.bo.record
        lines += section("6. Extra Trees surrogate in the BO simulation (second round)", [
            ("Added later the same day, with every result above already seen; the rule was written "
             "into the code and `docs/design_decisions.md` first. `et_mean` refits the untuned Extra Trees of "
             "`modeling.et_params` at each step on the revealed candidates (random_state = the GP fit seed of the "
             "step) and picks the highest prediction, from the same initial designs as the other strategies. "
             "Reading: the gain is called specific to the GP only if `gp_mean` found more targets than `et_mean` for "
             f"more than half of the seeds. Full tables: `reports/05_bo.md`."), "",
            bullets(surrogate_conclusion(results)),
        ])
        lines += section("7. Target publications found in the BO simulation (second round)", [
            ("Target publications: the DOIs of the target candidates. Per strategy and seed, at the budget: the target "
             "publications with at least one target found (initial design included), and the follow-ups, targets "
             "found in the search phase that share a publication with a target found earlier in the same campaign. "
             "Reading: the advantage of GP + qLogNEI is said to reach beyond same-publication neighbours only if it "
             "found targets in more publications than random selection for more than half of the seeds."), "",
            md_table(publication_rows(rec), PUBLICATION_COLUMNS), "",
            bullets(publication_conclusion(results)),
        ])
    lines += [f"_Data source: {DATA_CITATION} (Apache-2.0)._", ""]
    return "\n".join(lines)
