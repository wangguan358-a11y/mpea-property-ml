"""reports/07_external.md, the External validation section of reports/summary.md and the README parts of
the external validation EV1 (Finding 4 and the external limitation).

Everything is read from runs/external/external.json, its tables and docs/external_registration.json;
nothing here computes a new metric. The verdict sentences (VERDICT_TEXTS) were fixed here, in English
and Japanese, before the registration; the registration records their sha256. The rules are in
docs/design_decisions.md (External validation (EV1)).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from ..external import (
    ALLOYS_FILE, CONTROLS, NOT_EVALUABLE, REGISTRATION_FILE, folder as external_folder, registration_commit,
)
from ..features import COVERAGE_STATES
from ..fileio import read_csv
from .text import bullets, code, counted, dec, figure_links, L, md_table, MISSING, missing, num, pct, README_REPORT, tx
from .results import Results
from .header import header, section

# Fixed wording of the verdicts: (Japanese, English). "{min_effect}" is external.min_effect_pct, e.g. "20%".
VERDICT_TEXTS = {
    "H1": {
        "larger": ("組成でグループ化した CV の誤差より大きい（発見 1 の予想どおり）",
                   "larger than the composition-grouped CV error, as Finding 1 predicts"),
        "smaller": ("組成でグループ化した CV の誤差より小さく、この研究室では発見 1 の上乗せは見られなかった",
                    "smaller than the composition-grouped CV error: Finding 1's penalty did not appear for this laboratory"),
        "indistinguishable": ("組成でグループ化した CV の誤差と区別できない",
                              "not distinguishable from the composition-grouped CV error"),
    },
    "H2": {
        "consistent": ("組成と文献でグループ化した CV から事前に登録した値と矛盾しない",
                       "consistent with the error registered in advance from composition-and-publication grouping"),
        "below": ("組成と文献でグループ化した CV から事前に登録した値より小さい",
                  "below the error registered in advance from composition-and-publication grouping"),
        "above": ("組成と文献でグループ化した CV から事前に登録した値より大きい",
                  "above the error registered in advance from composition-and-publication grouping"),
    },
    "H3": {
        "usable": ("最良の単純予測を {min_effect} 以上改善：この研究室の合金にも使える",
                   "improves on the strongest trivial prediction by at least {min_effect}: usable for this "
                   "laboratory's alloys"),
        "indicative": ("最良の単純予測からの改善が {min_effect} 未満：参考程度",
                       "improves on the strongest trivial prediction by less than {min_effect}: indicative only"),
        "not_better": ("最良の単純予測に勝てない", "does not beat the strongest trivial prediction"),
        "zero": ("（差は 0 と区別できない）", "(the difference is not distinguishable from zero)"),
    },
    "H4": {
        "ranks": ("同じ合金系の中でも順位を当てられる", "ranks alloys within this one family"),
        "does_not_rank": ("同じ合金系の中では順位を当てられない", "does not rank alloys within this one family"),
    },
    "H5": {
        "tracks_error": ("カバレッジ警告は誤差の大きい予測を示していた", "coverage flags marked the larger errors"),
        "inverted": ("警告付きの予測の方が正確だった", "flagged predictions were the more accurate ones"),
        "indistinguishable": ("警告の有無で誤差は区別できなかった", "flagged and unflagged predictions had similar errors"),
    },
    NOT_EVALUABLE: ("件数が少なく判定できない", "too few alloys to judge"),
}
QUESTIONS = {
    "H1": "Is a new laboratory harder than composition-grouped CV (the direction of Finding 1)?",
    "H2": "How much harder (the size of Finding 1)?",
    "H3": "Is the model worth using (strongest trivial prediction, minimum effect size)?",
    "H4": "Does it rank alloys within one family?",
    "H5": "Do the coverage flags go with larger errors?",
}
CONTROL_NAMES = {
    "mean": ("開発データの平均値", "the mean of the development records"),
    "family_mean": ("同じ元素の範囲の鋳造材の平均値", "the mean of the cast development alloys made of the same elements"),
    "nearest_alloy": ("組成が最も近い既知の鋳造合金の値", "the value of the nearest known cast alloy"),
}
H5_DIFFERENCE = {"in_domain_vs_flagged": "MAE flagged − In-domain",   # the H5 statistic: high-risk minus low-risk
                 "partial_vs_strong": "MAE Strong − Partial"}
CONTROL_LABELS = {"model": "locked model", "mean": "mean", "family_mean": "family mean", "nearest_alloy": "nearest alloy"}
SET_NAMES = {"P": "P (new compositions)", "S": "S (need the dictionary extension)", "K": "K (known compositions)"}
DATA_SOURCE = ("Detor, A., Oppenheimer, S., Casey, R., Crawford, C. Refractory high entropy alloy dataset with room "
               "temperature ductility screening. Data in Brief (2022), https://doi.org/10.1016/j.dib.2022.108582; "
               "data file https://doi.org/10.6084/m9.figshare.17032760.v1 (no license stated on Figshare; not "
               "redistributed)")
LAB_CITE = ("Detor ら 2022", "Detor et al. 2022")
README_EXTERNAL_FIGURE = "figures/readme/fig4_external_validation.png"
EXTERNAL_SECTION = "External validation (EV1)"
EXTERNAL_IDENTITY_COLUMNS = (("protocol", "protocol"), ("registration", "registration (sha256)"),
                             ("run_id", "run_id (external)"), ("bundle", "locked model run_id"),
                             ("file", "external file (sha256)"))
CHANGE_COLUMNS = (("date", "date"), ("change", "change"), ("reason", "reason"), ("seen_results", "seen results"))
LARGE_ERROR_COLUMNS = (("formula", "composition"), ("set", "set"), ("coverage", "coverage"), ("y_ext", "measured (HV)"),
                       ("predicted", "predicted (HV)"), ("abs_error", "abs. error (HV)"),
                       ("nearest", "L1 distance to the nearest known cast alloy"))
LIMITATIONS = (
    "One laboratory: the bootstrap intervals reflect the sampling of compositions, not differences between "
    "laboratories; the error at a new laboratory is a single sample.",
    "As-cast refractory alloys and hardness only: the result does not carry over to other alloy families, "
    "processing states or properties.",
    "Microhardness at 500 g may differ systematically from hardness at other loads in the literature; the test "
    "temperature is assumed to be room temperature; GPa is converted to HV.",
    "The registered expectation `strict_mae` is itself a CV estimate with its own spread; the verdict treats it as "
    "fixed.",
    "Predictions for set S rely on the dictionary extension: the new elements enter only through category "
    "fractions and descriptors.",
    "The strongest trivial prediction is chosen on the external data, which is conservative for the model.",
    "This protocol was written after every internal result had been seen; only the external values were unseen.",
    "The external file states no license; it is not redistributed, and no per-alloy table is committed.",
)
READING_GUIDE = (
    "H1 `larger` and H2 `consistent`: the development data's estimate of what a new laboratory costs holds.",
    "H1 `larger` and H2 `above`: a new laboratory costs more than the publication-grouped CV suggests, or refractory "
    "alloys are harder in themselves (see D3).",
    "H1 `smaller` or `indistinguishable`: this laboratory measures close to the literature, or its alloys sit where "
    "the model is familiar (see D4 and the coverage). This is a valid result too, not to be rescued by changing "
    "settings.",
    "H3: only `usable` supports \"useful for a new laboratory's alloys\". When `family_mean` or `nearest_alloy` wins, "
    "looking up the nearest known alloy is enough within this family.",
    "H5: on the internal test set, Partial and In-domain errors were similar; the external data test the coverage "
    "flags more directly.",
)


# --------------------------------------------------------------- inputs


def external_state(results: Results) -> str:
    """disabled / not_registered / no_result / stale / current."""
    ext = results.external
    if ext is None or not ext.enabled:
        return "disabled"
    if not ext.registered:
        return "not_registered"
    if ext.record is None:
        return "no_result"
    return "stale" if ext.stale else "current"


def record_of(results: Results) -> dict | None:
    return results.external.record if external_state(results) == "current" else None


def verdict_text(hypothesis: str, verdict: str, min_effect_pct: float | None = None) -> str:
    """The fixed sentence of a verdict in the current README language."""
    if verdict == NOT_EVALUABLE:
        return tx(VERDICT_TEXTS[NOT_EVALUABLE])
    text = tx(VERDICT_TEXTS[hypothesis][verdict])
    return text.format(min_effect=f"{min_effect_pct:g}%") if "{min_effect}" in text else text


def interval_text(values: Sequence | None, fmt=num) -> str:
    """'low–high', or 'low to high' when a bound is negative, so that a minus sign is not read as the dash;
    in Japanese always 'low〜high'."""
    if not values or missing(values[0]) or missing(values[1]):
        return MISSING
    low, high = fmt(values[0]), fmt(values[1])
    dash = " to " if values[0] < 0 or values[1] < 0 else "–"
    return L(f"{low}〜{high}", f"{low}{dash}{high}")


def gain_interval(values: Sequence | None) -> str:
    if not values or missing(values[0]) or missing(values[1]):
        return MISSING
    return L(f"{pct(values[0])}〜{pct(values[1])}", f"{pct(values[0])} to {pct(values[1])}")


def alloys_table(results: Results):
    """runs/external/external_alloys.csv of the current record (None otherwise)."""
    if record_of(results) is None:
        return None
    return results.external.table("alloys")


def main_label(record: Mapping) -> str:
    return " ∪ ".join(record["main"]["sets"])


def external_figure_inputs(results: Results) -> dict | None:
    """Inputs of the external figures, from the current record and its alloy table."""
    record, alloys = record_of(results), alloys_table(results)
    if record is None or alloys is None:
        return None
    main = record["main"]
    maes = [{"label": CONTROL_LABELS["model"], "mae": main["mae"], "lower": (main.get("mae_ci") or [None, None])[0],
             "upper": (main.get("mae_ci") or [None, None])[1]}]
    for control in CONTROLS:
        entry = (main.get("controls") or {}).get(control)
        if entry:
            maes.append({"label": CONTROL_LABELS[control], "mae": entry["mae"], "lower": entry["mae_ci"][0],
                         "upper": entry["mae_ci"][1]})
    unit = results.cfg["tasks"][results.cfg["external"]["task"]]["unit"]
    return {"alloys": alloys, "main": list(main["sets"]), "maes": maes, "cv_mae": record["references"]["cv_mae"],
            "strict_mae": record["references"]["strict_mae"], "unit": unit}


# ---------------------------------------------------------------- README


def readme_external_finding(results: Results) -> str:
    """Finding 4 (README, both languages): written from the current record whatever the result; empty
    before there is one (the README holds the markers only until the evaluation)."""
    record = record_of(results)
    if record is None:
        return ""
    unit = results.cfg["tasks"][record["locked_model"]["task_id"]]["unit"]
    main, hyp, refs = record["main"], record["hypotheses"], record["references"]
    n = main["n"]
    head = L(f"**発見 4：別の研究室の合金では、誤差が組成グループ CV の {dec(main['mae'] / refs['cv_mae'], 1)} 倍になった"
             "（条件は、数値を見る前にコミットして固定）。**",
             "**Finding 4: An independent laboratory, with the rules committed before the data were read.**")
    first = L(
        f"1 つの研究室（{LAB_CITE[0]}）が測った鋳造ままの高融点合金 {n} 組成を、再学習していない硬さモデルで予測した。"
        f"MAE は {num(main['mae'])} {unit}（95% 信頼区間 {interval_text(main.get('mae_ci'))}）で、組成グループ CV は "
        f"{num(refs['cv_mae'])} {unit} だった。",
        f"{n} as-cast refractory alloys from one laboratory ({LAB_CITE[1]}), predicted by the locked hardness model "
        f"without retraining: MAE {num(main['mae'])} {unit} (95% interval {interval_text(main.get('mae_ci'))}; "
        f"composition-grouped CV {num(refs['cv_mae'])} {unit}).")
    if hyp["H1"]["verdict"] == NOT_EVALUABLE:
        first += L(f" CV の誤差との比較は{verdict_text('H1', NOT_EVALUABLE)}。",
                   f" Against the CV errors: {verdict_text('H1', NOT_EVALUABLE)}.")
    else:
        first += L(f"事前に決めた判定文では、「{verdict_text('H1', hyp['H1']['verdict'])}」と「"
                   f"{verdict_text('H2', hyp['H2']['verdict'])}」に当たる（登録した値は、組成も文献も学習データにない場合の誤差として"
                   f"見込んだ {num(refs['strict_mae'])} {unit}）。",
                   f" The error is {verdict_text('H1', hyp['H1']['verdict'])}; it is "
                   f"{verdict_text('H2', hyp['H2']['verdict'])} ({num(refs['strict_mae'])} {unit}).")
    h3 = hyp["H3"]
    if h3["verdict"] == NOT_EVALUABLE or h3["strongest"] is None:
        second = L(f"最良のベースラインとの比較は{verdict_text('H3', NOT_EVALUABLE)}。",
                   f"Against the strongest trivial prediction: {verdict_text('H3', NOT_EVALUABLE)}.")
    else:
        control = main["controls"][h3["strongest"]]
        zero = tx(VERDICT_TEXTS["H3"]["zero"]) if h3["indistinguishable_from_zero"] else ""
        second = L(
            f"最良のベースライン（{tx(CONTROL_NAMES[h3['strongest']])}、MAE {num(control['mae'])} {unit}）に対するモデルの"
            f"改善は {pct(h3['improvement_pct'])}（95% 信頼区間 {gain_interval(h3['improvement_ci'])}）で、判定は"
            f"「{verdict_text('H3', h3['verdict'], h3['min_effect_pct'])}」{zero}だった（「単純予測」はベースラインのこと）。",
            f"The strongest trivial prediction was {tx(CONTROL_NAMES[h3['strongest']])} (MAE {num(control['mae'])} "
            f"{unit}; model gain {pct(h3['improvement_pct'])}, 95% interval {gain_interval(h3['improvement_ci'])}); "
            f"the model {verdict_text('H3', h3['verdict'], h3['min_effect_pct'])}" + (f" {zero}" if zero else "") + ".")
    h4, h5 = hyp["H4"], hyp["H5"]
    if h4["verdict"] == NOT_EVALUABLE:
        third = L(f"順位は{verdict_text('H4', NOT_EVALUABLE)}。", f"Ranking: {verdict_text('H4', NOT_EVALUABLE)}.")
    else:
        below = (L(f"、内部テストの {dec(h4['test_rho'])} より低い", f"; below the internal test's {dec(h4['test_rho'])}")
                 if h4.get("below_internal") else "")
        third = L(f"順位の判定は「{verdict_text('H4', h4['verdict'])}」だった（Spearman ρ {dec(h4['rho'])}、95% 信頼区間 "
                  f"{interval_text(h4['interval'], dec)}{below}）。",
                  f"The model {verdict_text('H4', h4['verdict'])} (Spearman ρ {dec(h4['rho'])}, 95% interval "
                  f"{interval_text(h4['interval'], dec)}{below}).")
    if h5["verdict"] == NOT_EVALUABLE:
        third += L(f"カバレッジ警告は{verdict_text('H5', NOT_EVALUABLE)}。",
                   f" Coverage flags: {verdict_text('H5', NOT_EVALUABLE)}.")
    else:
        groups = h5_groups_text(h5, unit)
        text = verdict_text("H5", h5["verdict"])
        third += L(f"カバレッジ警告の判定は「{text}」だった（{groups}）。{coverage_note_ja(results, record, unit)}",
                   f" {text[0].upper()}{text[1:]} ({groups}).")
    report = README_REPORT["07_external"]
    links = L(f"[図]({README_EXTERNAL_FIGURE})、[詳細]({report})（英語）。",
              f" [Figure]({README_EXTERNAL_FIGURE}), [details]({report}).")
    return "\n".join([f"- {head} {first}", f"  - {second}", f"  - {third}{links}"])


def coverage_note_ja(results: Results, record: Mapping, unit: str) -> str:
    """Two sentences of the Japanese README after the registered one of H5: what a coverage flag is, and that the
    comparison takes every new composition (P and S), more than the main set."""
    sets, coverage = record["sets"], {row["coverage_status"]: row for row in record["descriptive"]["coverage"]}
    strong = int(results.cfg["evaluation"]["strong_min_flags"])
    partial = "1 つ" if strong == 2 else f"1〜{strong - 1} つ"
    added = ""
    if sets["S"] and "S" not in record["main"]["sets"]:
        added = f"{'、'.join(record['dictionary_extension']['elements'])} を含む {sets['S']} 組成を加えた "
    inside, rest = coverage[COVERAGE_STATES[0]], ""
    if record["hypotheses"]["H5"]["comparison"] == "partial_vs_strong" and inside["n"]:
        rest = f"（残り {inside['n']} 組成は範囲内で {num(inside['mae'])} {unit}）"
    return (f"カバレッジ警告とは、入力した合金が学習データの範囲を外れていることを知らせる表示で、外れた項目が {partial}なら Partial、"
            f"{strong} つ以上なら Strong とする。この比較は、{added}{sum(row['n'] for row in coverage.values())} 組成で行った{rest}。")


def h5_groups_text(h5: Mapping, unit: str) -> str:
    if h5.get("comparison") == "partial_vs_strong":
        low, high = "Partial", "Strong"
    else:
        low, high = "In-domain", L("警告付き", "flagged")
    return L(f"{low} {num(h5['mae_low'])} {unit}・{h5['n_low']} 組成、{high} {num(h5['mae_high'])} {unit}・{h5['n_high']} 組成",
             f"{low} {num(h5['mae_low'])} {unit}, n={h5['n_low']}; {high} {num(h5['mae_high'])} {unit}, "
             f"n={h5['n_high']}")


def readme_external_limitation(results: Results) -> str:
    """The limitation of the external validation (README Limitations), once there is a current result."""
    record = record_of(results)
    if record is None:
        return ""
    sets = record["sets"]
    n = sets["n_compositions"]
    parts = [f"主な評価対象の {sets['n_main']}"]                 # what the compositions are, for the Japanese text
    if sets["S"] and "S" not in sets["main"]:
        parts.append(f"{'、'.join(record['dictionary_extension']['elements'])} を含む {sets['S']}")
    if sets["K"]:
        parts.append(f"学習データに既にある {sets['K']}")
    return L(
        f"- **外部検証は 1 研究室だけ：** 1 つの研究室（{LAB_CITE[0]}）が測った鋳造ままの高融点合金 {n} 組成（{'、'.join(parts)}）の"
        "硬さだけなので、信頼区間は合金の選び方のばらつきを表し、研究室間の違いは表さない。ファイルは Figshare でライセンスが示されていない"
        "ので、ここでは取得してハッシュ値でファイルの同一性を確認するだけで、再配布しない。",
        f"- **External validation, one laboratory:** {n} as-cast refractory alloys and their hardness only, from one "
        f"laboratory ({LAB_CITE[1]}), so the intervals reflect the sampling of alloys, not the spread between "
        "laboratories; the file states no license on Figshare, so it is downloaded and checked by its hash here, not "
        "redistributed.")


# ------------------------------------------------------------- summary.md


def summary_external_lines(results: Results) -> list[str]:
    """1-3 conclusions of the external validation for reports/summary.md (English)."""
    state = external_state(results)
    if state == "disabled":
        return ["Disabled in this config (`external.enabled: false`)."]
    if state == "not_registered":
        return [f"Not registered yet (`{REGISTRATION_FILE}` is missing); see `reports/07_external.md`."]
    if state in ("no_result", "stale"):
        why = "; ".join(results.external.stale) or "no evaluation yet"
        return [f"Registered, no current result ({why}): run `python -m mpeaml.external`."]
    record = record_of(results)
    unit = results.cfg["tasks"][record["locked_model"]["task_id"]]["unit"]
    main, hyp, refs = record["main"], record["hypotheses"], record["references"]
    h3 = hyp["H3"]
    strongest = h3["strongest"]
    lines = [
        (f"Locked `{record['locked_model']['task_id']}` model on {main['n']} compositions of one laboratory (main set "
         f"{main_label(record)}): MAE {num(main['mae'])} {unit} (95% interval {interval_text(main.get('mae_ci'))}) "
         f"against composition-grouped CV {num(refs['cv_mae'])} {unit} (H1 `{hyp['H1']['verdict']}`) and the "
         f"registered expectation {num(refs['strict_mae'])} {unit} (H2 `{hyp['H2']['verdict']}`)."),
        (f"Strongest trivial prediction: {CONTROL_LABELS.get(strongest, MISSING) if strongest else MISSING}"
         + (f" (gain {pct(h3['improvement_pct'])}, 95% interval {gain_interval(h3['improvement_ci'])})" if strongest else "")
         + f", H3 `{h3['verdict']}`; H4 `{hyp['H4']['verdict']}` (ρ {dec(hyp['H4']['rho'])}); "
         f"H5 `{hyp['H5']['verdict']}`."),
        (f"One laboratory, one alloy family, one property; {len(record['change_log'])} change(s) logged after "
         "registration. Details: `reports/07_external.md`."),
    ]
    return lines


def external_identity_rows(results: Results) -> list[dict]:
    ext = results.external
    record = record_of(results) or {}
    return [{"protocol": code(results.cfg["external"]["protocol"]),
             "registration": code((ext.registration_sha256 or "")[:16] or None) if ext else MISSING,
             "run_id": code(record.get("run_id")),
             "bundle": code((record.get("locked_model") or {}).get("bundle_run_id")),
             "file": code(((record.get("source") or {}).get("sha256") or "")[:16] or None)}]


def summary_external_section(results: Results) -> list[str]:
    """The '## External validation (EV1)' section of reports/summary.md (also written on its own by
    `report --external-only`)."""
    record = record_of(results)
    lines = [bullets(summary_external_lines(results)), ""]
    if record is not None:
        lines += [f"_This section: external run `{record['run_id']}` (code `{(record.get('code_commit') or 'unrecorded')[:12]}`), "
                  f"created {record['created_at']}._", ""]
    lines += [md_table(external_identity_rows(results), EXTERNAL_IDENTITY_COLUMNS)]
    return section(EXTERNAL_SECTION, lines)


def replace_section(text: str, title: str, block: Sequence[str], before: str = "Next steps") -> str:
    """`text` (a report) with the '## title' section replaced by `block` (heading included), or inserted
    before the '## before' section when absent (appended when that is absent too)."""
    lines = text.rstrip("\n").split("\n")
    start = next((i for i, line in enumerate(lines) if line == f"## {title}"), None)
    if start is not None:
        end = next((j for j in range(start + 1, len(lines)) if lines[j].startswith("## ")), len(lines))
        lines[start:end] = list(block)
    else:
        at = next((i for i, line in enumerate(lines) if line == f"## {before}"), len(lines))
        lines[at:at] = list(block)
    return "\n".join(lines).rstrip("\n") + "\n"


# ---------------------------------------------------------- 07_external.md


def registration_lines(results: Results) -> list[str]:
    ext = results.external
    reg = ext.registration
    refs, controls, model = reg["references"], reg["controls"], reg["locked_model"]
    commit = registration_commit()
    rows = [
        {"item": "`cv_mae` (composition-grouped CV, H1)", "value": num(refs["cv_mae"])},
        {"item": "`strict_mae` (composition-and-publication CV, the expected value of H2)", "value": num(refs["strict_mae"])},
        {"item": "`test_rho` (internal test Spearman ρ, H4)", "value": dec(refs["test_rho"])},
        {"item": f"`family_oof_mae` (OOF MAE of the {refs['family_oof_n_records']} family records, D3)",
         "value": num(refs["family_oof_mae"])},
        {"item": f"`mean` control ({controls['mean']['n_records']} development records)", "value": num(controls["mean"]["value"])},
        {"item": (f"`family_mean` control ({controls['family_mean']['n_records']} records, "
                  f"{controls['family_mean']['n_compositions']} compositions)"),
         "value": num(controls["family_mean"]["value"])},
        {"item": "`nearest_alloy` candidates (cast development compositions, each valued at the median of its records)",
         "value": str(controls["nearest_alloy"]["n_candidates"])},
    ]
    extension = reg["dictionary"]["extension_elements"]
    return [
        f"Registered {reg['registered_at']} in `{REGISTRATION_FILE}` "
        f"({f'commit {code(commit[:12])}' if commit else 'not committed yet'}), "
        "before any value of the external file was read; the verdict wording was fixed in the code at the same time "
        f"(sha256 `{reg['verdict_texts_sha256'][:16]}…`).",
        "",
        f"Locked model: `{model['task_id']}` {code(model['scheme_id'])}, evaluate run `{model['bundle_run_id']}` "
        f"(task_fingerprint `{model['task_fingerprint'][:16]}…`), not retrained or tuned here.",
        "",
        md_table(rows, (("item", "registered value"), ("value", "value"))),
        "",
        ("Element-dictionary extension (set S only): " + (", ".join(f"`{e}`" for e in extension) if extension else "none")
         + "; existing rows recomputed with the same function must equal the bundle's."),
        "",
    ]


def set_rows(record: Mapping) -> list[dict]:
    rows, sets = record["rows"], record["sets"]
    out = [
        {"item": "rows in the file", "value": rows["n_rows"]},
        {"item": "rows excluded: target_invalid", "value": rows["exclusions"]["target_invalid"]},
        {"item": "rows excluded: composition_invalid", "value": rows["exclusions"]["composition_invalid"]},
        {"item": "rows whose at.% sum differs from 100 by more than 1 (kept, normalized)"
                 + (f": {', '.join(rows['sum_off_ids'])}" if rows["sum_off_ids"] else ""), "value": rows["n_sum_off"]},
        {"item": "rows merged into a composition already listed", "value": sets["n_merged_rows"]},
        {"item": "compositions", "value": sets["n_compositions"]},
        *({"item": SET_NAMES[s], "value": sets[s]} for s in ("P", "S", "K")),
        {"item": f"main analysis set: {main_label(record)}", "value": sets["n_main"]},
        {"item": "compositions not predicted", "value": sets["n_not_predicted"]},
    ]
    return [{"item": r["item"], "value": str(r["value"])} for r in out]


def prediction_rows(record: Mapping) -> list[dict]:
    main = record["main"]
    rows = [{"prediction": CONTROL_LABELS["model"], "mae": f"{num(main['mae'])} ({interval_text(main.get('mae_ci'))})",
             "gain": MISSING, "difference": MISSING}]
    for control in CONTROLS:
        entry = (main.get("controls") or {}).get(control)
        if entry is None:
            rows.append({"prediction": CONTROL_LABELS[control], "mae": MISSING, "gain": MISSING, "difference": MISSING})
            continue
        star = " (strongest)" if main.get("strongest_control") == control else ""
        rows.append({"prediction": CONTROL_LABELS[control] + star,
                     "mae": f"{num(entry['mae'])} ({interval_text(entry['mae_ci'])})",
                     "gain": f"{pct(entry['improvement_pct'])} ({gain_interval(entry['improvement_ci'])})",
                     "difference": f"{num(entry['difference'])} ({interval_text(entry['difference_ci'])})"})
    return rows


def hypothesis_rows(record: Mapping, unit: str) -> list[dict]:
    hyp, main = record["hypotheses"], record["main"]
    h3, h4, h5 = hyp["H3"], hyp["H4"], hyp["H5"]
    zero = " " + VERDICT_TEXTS["H3"]["zero"][1] if h3.get("indistinguishable_from_zero") else ""
    return [
        {"h": "H1", "question": QUESTIONS["H1"], "statistic": f"MAE {num(main['mae'])} ({interval_text(hyp['H1']['interval'])})",
         "reference": f"`cv_mae` {num(hyp['H1']['reference'])} {unit}", "verdict": f"`{hyp['H1']['verdict']}`: "
         + verdict_text("H1", hyp["H1"]["verdict"])},
        {"h": "H2", "question": QUESTIONS["H2"], "statistic": f"MAE {num(main['mae'])} ({interval_text(hyp['H2']['interval'])})",
         "reference": f"`strict_mae` {num(hyp['H2']['reference'])} {unit}", "verdict": f"`{hyp['H2']['verdict']}`: "
         + verdict_text("H2", hyp["H2"]["verdict"])},
        {"h": "H3", "question": QUESTIONS["H3"],
         "statistic": (f"gain over {CONTROL_LABELS.get(h3['strongest'], MISSING) if h3['strongest'] else MISSING} "
                       f"{pct(h3['improvement_pct'])} ({gain_interval(h3['improvement_ci'])}); MAE difference "
                       f"{interval_text(h3['difference_ci'])}"),
         "reference": f"`min_effect_pct` {h3['min_effect_pct']:g}%",
         "verdict": f"`{h3['verdict']}`: " + verdict_text("H3", h3["verdict"], h3["min_effect_pct"]) + zero},
        {"h": "H4", "question": QUESTIONS["H4"], "statistic": f"Spearman ρ {dec(h4['rho'])} ({interval_text(h4['interval'], dec)})",
         "reference": f"> 0; internal test ρ {dec(h4['test_rho'])}",
         "verdict": f"`{h4['verdict']}`: " + verdict_text("H4", h4["verdict"])
         + ("; below the internal test (`below_internal`)" if h4.get("below_internal") else "")},
        {"h": "H5", "question": QUESTIONS["H5"],
         "statistic": (MISSING if h5["verdict"] == NOT_EVALUABLE else
                       f"{H5_DIFFERENCE[h5['comparison']]} {num(h5['difference'])} ({interval_text(h5['interval'])})"),
         "reference": f"each group ≥ `min_group`", "verdict": f"`{h5['verdict']}`: " + verdict_text("H5", h5["verdict"])},
    ]


def descriptive_rows(record: Mapping, unit: str) -> list[dict]:
    d = record["descriptive"]
    return [
        {"item": "D1 same composition, two laboratories: MAE of the external value against the literature median of "
                 f"the cast records ({counted(d['D1']['n_matched'], 'K composition')}); model MAE on K ({d['D1']['n_k']})",
         "value": f"{num(d['D1']['lab_vs_literature_mae'])}; {num(d['D1']['model_mae_k'])} {unit}"},
        {"item": f"D2 repeats within the laboratory: median SD of the {d['D2']['n_replicated']} compositions with two "
                 "rows or more", "value": f"{num(d['D2']['median_sd'])} {unit}"},
        {"item": f"D3 family reference: OOF MAE of the {d['D3']['n_records']} cast family development records",
         "value": f"{num(d['D3']['family_oof_mae'])} {unit}"},
        {"item": f"D4 Spearman ρ of the distance to the nearest known cast alloy and the model's absolute error "
                 f"({d['D4']['n']} new compositions)", "value": dec(d["D4"]["rho"])},
    ]


def short_formula(formula) -> str:
    """The formula without spaces and with each amount rounded to two decimals, for display only
    (Mo33.33333333Ru33.33333333 -> Mo33.33Ru33.33); the analysis uses the exact amounts."""
    def short(match: re.Match) -> str:
        value = float(match.group())
        text = f"{value:.2f}".rstrip("0").rstrip(".")
        return text if float(text) != 0 or value == 0 else f"{value:.2g}"   # a trace stays visible

    return re.sub(r"\d+\.\d+", short, "".join(str(formula).split()))


def large_error_rows(alloys) -> list[dict]:
    if alloys is None or alloys.empty:
        return []
    top = alloys.loc[alloys["abs_error"].notna()].sort_values("abs_error", ascending=False, kind="mergesort").head(5)
    return [{"formula": short_formula(r["formula"]), "set": r["set"], "coverage": r["coverage_status"],
             "y_ext": num(r["y_ext"]), "predicted": num(r["predicted"]), "abs_error": num(r["abs_error"]),
             "nearest": dec(r["nearest_distance"], 3)} for r in top.to_dict("records")]


def conclusions_external(record: Mapping, unit: str) -> list[str]:
    main, hyp, refs = record["main"], record["hypotheses"], record["references"]
    out = [
        (f"The locked model scored MAE {num(main['mae'])} {unit} (95% interval {interval_text(main.get('mae_ci'))}) on "
         f"{main['n']} compositions ({main_label(record)}) of one laboratory; composition-grouped CV gave "
         f"{num(refs['cv_mae'])} {unit} and the registered expectation was {num(refs['strict_mae'])} {unit}. H1: "
         f"{verdict_text('H1', hyp['H1']['verdict'])}. H2: {verdict_text('H2', hyp['H2']['verdict'])}."),
        (f"H3: the model {verdict_text('H3', hyp['H3']['verdict'], hyp['H3']['min_effect_pct'])}"
         + (f" ({VERDICT_TEXTS['H3']['zero'][1]})" if hyp["H3"].get("indistinguishable_from_zero") else "")
         + (f"; the strongest trivial prediction was {CONTROL_LABELS[hyp['H3']['strongest']]}" if hyp["H3"]["strongest"] else "")
         + "."),
        f"H4: the model {verdict_text('H4', hyp['H4']['verdict'])}. H5: {verdict_text('H5', hyp['H5']['verdict'])}.",
    ]
    if not main["judged"]:
        out.append(f"The main set holds fewer than 10 compositions, so H1–H4 are not judged; the numbers are descriptive.")
    out.append(f"One laboratory, one alloy family, one property: no general claim. {len(record['change_log'])} change(s) "
               "were logged after registration.")
    return out


def external_report(results: Results, figures: Mapping[str, Sequence[str]], created_at: str,
                    report_commit: str | None) -> str:
    """reports/07_external.md."""
    lines = header(results, "External validation (EV1)", "external", created_at, report_commit)
    cfg = results.cfg["external"]
    state = external_state(results)
    ext = results.external
    lines += [f"- Protocol: `{cfg['protocol']}` (rules: [design_decisions.md](../docs/design_decisions.md#external-"
              "validation-ev1))",
              f"- Registration: `{REGISTRATION_FILE}`"
              + (f", sha256 `{ext.registration_sha256}`" if ext is not None and ext.registered else " (not registered)"),
              f"- External file sha256: {code(cfg['source']['sha256'])}", ""]
    if state == "disabled":
        lines += ["External validation is disabled in this config (`external.enabled: false`).", ""]
        return "\n".join(lines)
    if state == "not_registered":
        lines += section("Status", [
            "Not registered yet. In order, each step committed on its own: `python -m mpeaml.external --inspect` "
            "(hashes, size, line count, column names and the Figshare license field; no value), pin "
            "`external.source.sha256` and the column names, `python -m mpeaml.external --register`, commit, then "
            "`python -m mpeaml.external` and `python -m mpeaml.report --update-readme` (docs/development.md).",
        ])
        return "\n".join(lines)
    lines += section("What was registered", registration_lines(results))
    if state != "current":
        why = "; ".join(ext.stale) or "`python -m mpeaml.external` has not run since the registration"
        lines += section("Status", [f"No current external result ({why})."])
        return "\n".join(lines)
    record = record_of(results)
    unit = results.cfg["tasks"][record["locked_model"]["task_id"]]["unit"]
    model = record["locked_model"]
    if model["rerun"]:
        lines += [f"> The locked model was produced again by the pipeline (run `{model['bundle_run_id']}`; registered "
                  f"`{model['registered_bundle_run_id']}`): scheme, kept columns, CV MAE and test MAE equal the "
                  "registered ones at full precision.", ""]
    main = record["main"]
    lines += section("Table 1 Data and sets", [
        md_table(set_rows(record), (("item", "item"), ("value", "count"))), "",
        (f"_Sets, in order: S has an element absent from the model's dictionary; K is within `match_tol` "
         f"({results.cfg['external']['match_tol']:g}) of a development composition of the task; P is the rest. "
         f"Main set: {record['sets']['main_reason']}._"),
    ])
    top = main.get("top_share") or {}
    lines += section(f"Table 2 Main result ({main_label(record)}, {main['n']} compositions, {unit})", [
        md_table(prediction_rows(record), (("prediction", "prediction"), ("mae", "MAE (95% interval)"),
                                           ("gain", "model gain over it (95% paired interval)"),
                                           ("difference", "MAE difference to the model (95% paired interval)"))),
        "",
        md_table(hypothesis_rows(record, unit), (("h", ""), ("question", "question"), ("statistic", "statistic"),
                                                 ("reference", "registered reference"), ("verdict", "verdict"))),
        "",
        (f"R² {dec(main['r2'])}, RMSE {num(main['rmse'])} {unit}; screening: {top.get('hits', MISSING)} of the top "
         f"{top.get('k', MISSING)} compositions by prediction are in the top {top.get('k', MISSING)} measured. "
         f"Intervals: bootstrap percentile over compositions ({record['bootstrap']['n']} resamples, seed "
         f"{record['bootstrap']['seed']}); the model and the controls share the resamples."),
    ])
    d = record["descriptive"]
    h5 = record["hypotheses"]["H5"]
    lines += section("Table 3 Errors by coverage (new compositions, P ∪ S)", [
        md_table([{"status": r["coverage_status"], "n": r["n"], "mae": num(r["mae"])} for r in d["coverage"]],
                 (("status", "coverage status"), ("n", "compositions"), ("mae", f"MAE ({unit})"))),
        "",
        md_table([{"flag": f"`{r['flag']}`", "n": r["n"], "mae": num(r["mae"])} for r in d["flags"]],
                 (("flag", "flag raised"), ("n", "compositions"), ("mae", f"MAE ({unit})"))),
        "",
        f"H5 `{h5['verdict']}`: {verdict_text('H5', h5['verdict'])}"
        + ("" if h5["verdict"] == NOT_EVALUABLE else f" ({h5_groups_text(h5, unit)})") + ".",
    ])
    lines += section("Table 4 Descriptive (D1–D4)", [md_table(descriptive_rows(record, unit),
                                                              (("item", "item"), ("value", "value")))])
    by_set = record["by_set"]
    lines += [f"MAE by set: " + "; ".join(f"{s} {num(by_set[s]['mae'])} ({interval_text(by_set[s]['mae_ci'])}, "
                                          f"n={by_set[s]['n']})" for s in ("P", "S", "K")) + ".", ""]
    lines += section("Table 5 Largest absolute errors (5 compositions)", [
        md_table(large_error_rows(alloys_table(results)), LARGE_ERROR_COLUMNS), "",
        f"_Measured values: {DATA_SOURCE}. The per-alloy table stays in `runs/external/{ALLOYS_FILE}` (not committed)._",
    ])
    lines += section("Figures", figure_links(figures, (
        ("external_parity", "Predicted vs measured (filled: main set; hollow: S; crosses: K)"),
        ("external_errors", "Absolute errors by coverage status (new compositions)"),
        ("readme_external", "README figure linked from Finding 4"),
    )))
    lines += section("Conclusions", bullets(conclusions_external(record, unit)))
    changes = [{"date": c["date"], "change": c["change"], "reason": c["reason"],
                "seen_results": "yes" if c["seen_results"] else "no"} for c in record["change_log"]]
    lines += section("Changes after registration (`external.change_log`)",
                     [md_table(changes, CHANGE_COLUMNS) if changes else "None."])
    lines += section("How to read", bullets(READING_GUIDE))
    lines += section("Limitations", bullets(LIMITATIONS))
    return "\n".join(lines)
