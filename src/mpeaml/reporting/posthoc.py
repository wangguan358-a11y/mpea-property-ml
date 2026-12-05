"""reports/06_posthoc.md and the post-hoc parts of the README: the Reading column, the note on test
MAE below CV MAE, the hold-out limitation and the post-hoc block.

Everything here was added on 2026-12-05, after the results of reports 01-05 had been seen; the rules
are in docs/design_decisions.md (Post-hoc additions). Nothing here changes the baseline check or any
recorded result: the Reading is a classification of recorded values, and the scaled reference and the
hv sensitivity are read from runs/posthoc/posthoc.json (written by `python -m mpeaml.posthoc`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ..bo_sim import BASELINE, BO_REFERENCE, ET_STRATEGY, RULE_STRATEGIES
from ..export import DATA_CITATION
from ..fileio import read_csv
from ..selection import improvement_pct
from ..posthoc import BLANK_TEMPERATURE_FILE, folder as posthoc_folder
from .text import (
    bullets, code, current_language, dec, joined, L, md_table, MISSING, missing, num, pct, pm, README_REPORT, share, tx,
)
from .results import Results, TaskResult
from .header import header, section
from .bo import (
    BO_NAMES_EN, BO_NAMES_JA, bo_unavailable, init_hit_text, publication_conclusion, publication_rows,
    PUBLICATION_COLUMNS, rule_conclusions, surrogate_conclusion,
)

POSTHOC_DATE = "2026-12-05"
CV_ONLY_ABOVE = 0.40          # largest composition group's share of the test records (Reading rule 2)
MIN_CV_R2 = 0.3               # CV R² below this reads "indicative" (Reading rule 3)
READINGS = {"not_shown": ("示さない", "not shown"), "cv_only": ("CV のみ", "CV only"),
            "indicative": ("参考", "indicative"), "usable": ("使える", "usable")}
SCALED_NAME = ("比で補正した室温の値", "scaled reference")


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


def holdout_limitation(results: Results) -> str:
    """The README limitation on the group hold-out, with the numbers of the tasks read "CV only"."""
    cv_only = [(t, reading(results, t)["balance"]) for t in results.evaluated
               if reading(results, t)["key"] == "cv_only"]
    head = L("- **レコードではなくグループで保留。** テストセットは組成グループの 5 分の 1 をランダムに取り、全タスクで同じ規則に"
             "よる。グループの大きさは不ぞろいなので、1 つのグループが小さなテストセットの大半を占めることがある。",
             "- **Hold-out by groups, not records.** The test set takes a fifth of the composition groups at random, by "
             "the same rule for every task. Group sizes are uneven, so one group can dominate a small test set. ")
    if cv_only:
        parts = L("。", "; ").join(
            L(f"`{t.task_id}` は開発 {b['n_dev']} 件 / テスト {b['n_test']} 件で、最大の組成グループ（{b['system']}）の "
              f"{b['largest']} 件がテストセットに入り、テストの {share(b['largest_share'])} を占める",
              f"`{t.task_id}` has {b['n_dev']} development / {b['n_test']} test records, and its largest composition "
              f"group ({b['system']}, {b['largest']} records) fell into the test set, {share(b['largest_share'])} of it")
            for t, b in cv_only)
        names = L("、", ", ").join(f"`{t.task_id}`" for t, _ in cv_only)
        body = L(f"{parts}。そのテストの R² は物性よりもそのグループを表すので、{names} は組成グループ CV で読む。",
                 f"{parts}: the test R² there describes that group more than the property, so read {names} from the "
                 "grouped CV.")
    else:
        body = L(f"ここではどのタスクでも、テストの最大グループはテストのレコードの {CV_ONLY_ABOVE:.0%} 以下である。",
                 f"Here no task's largest test group holds more than {CV_ONLY_ABOVE:.0%} of its test records.")
    tail = L("分割はモデルを学習する前に決め、引いたまま残している。以後のプロトコルの版では、グループの大きさで層別して保留を抽出する。",
             " The split was fixed before any model was trained and is left as drawn; a later protocol version will "
             "draw the hold-out stratified by group size.")
    return head + body + tail


def indicative_limitation(results: Results) -> list[str]:
    """README limitation bullets for the tasks read "indicative", with the reason from the rule."""
    out = []
    for t in results.evaluated:
        r = reading(results, t)
        if r["key"] != "indicative":
            continue
        reasons_en, reasons_ja = [], []
        if r["weak"]:
            reasons_en.append(f"its test MAE ({num(t.evaluation['layer1']['test_mae'])} {t.unit}) is only "
                              f"{pct(r['improvement'])} better than the strongest control "
                              f"({control_name(t, r['strongest'])}, {num(r['strongest_mae'])} {t.unit}), short of "
                              f"{r['threshold']:g}%")
            reasons_ja.append(f"テストの MAE（{num(t.evaluation['layer1']['test_mae'])} {t.unit}）が最も強い対照"
                              f"（{control_name(t, r['strongest'])}、{num(r['strongest_mae'])} {t.unit}）より "
                              f"{pct(r['improvement'])} しか良くなく {r['threshold']:g}% に届かない")
        if r["low_r2"]:
            reasons_en.append(f"its CV R² ({dec(r['cv_r2'])}) is below {MIN_CV_R2:g}")
            reasons_ja.append(f"CV の R²（{dec(r['cv_r2'])}）が {MIN_CV_R2:g} 未満")
        out.append(L(f"- **参考扱い（事後の読み方）。** `{t.task_id}` は基準に勝ったが、{'、また '.join(reasons_ja)}。"
                     "予測は参考にとどめる。判定は変えない。",
                     f"- **Indicative (post-hoc reading).** `{t.task_id}` beats its baseline, but "
                     f"{'; and '.join(reasons_en)}: treat its predictions as indicative only. This does not change the "
                     "check."))
    return out


def readme_posthoc_block(results: Results) -> str:
    """The README block on the post-hoc additions, numbers from the recorded results."""
    report = README_REPORT["06_posthoc"]
    lines = [L(f"{POSTHOC_DATE} にレビューを受けて、上の結果をすべて見た後に加えた。規則は "
               "[docs/design_decisions.md](docs/design_decisions.md#post-hoc-additions-2026-12-05) に先に書き、詳細は "
               f"[{report}]({report})（英語）にある。分割・選定・判定はどれも変えていない。",
               f"Added on {POSTHOC_DATE} after a review, with every result above already seen. The rules were written "
               "first in [docs/design_decisions.md](docs/design_decisions.md#post-hoc-additions-2026-12-05); details in "
               f"[{report}]({report}). None of it changes the split, the selection or the check."), ""]
    items = [L(f"**読み方の列。** 判定に通らない → 示さない；テストの最大の組成グループがテストのレコードの "
               f"{CV_ONLY_ABOVE:.0%} 超 → CV のみ；最も強い対照に対するテストの改善が "
               f"{results.cfg['report']['reference_only_below_pct']:g}% 未満、または CV の R² が {MIN_CV_R2:g} 未満 → 参考；"
               "それ以外 → 使える。",
               f"**Reading column.** Did not pass the check → not shown; the largest composition group holds more than "
               f"{CV_ONLY_ABOVE:.0%} of the test records → CV only; the test MAE beats the strongest control by less "
               f"than {results.cfg['report']['reference_only_below_pct']:g}%, or the CV R² is below {MIN_CV_R2:g} → "
               "indicative; otherwise → usable.")]
    items += scaled_reference_lines(results)
    items += bo_rule_lines(results)
    items += bo_check_lines(results)
    items += blank_temperature_lines(results)
    lines.append("\n".join(f"- {item}" for item in items))
    return "\n".join(lines)


def scaled_reference_lines(results: Results) -> list[str]:
    out = []
    for t in results.evaluated:
        ref = scaled_reference(results, t.task_id)
        if ref is None or not t.has_test:
            continue
        s, l1 = t.selection, t.evaluation["layer1"]
        cv_gain = improvement_pct(ref["cv_mae_mean"], s["cv_metrics"]["mae_mean"])
        test_gain = improvement_pct(ref["test_mae"], l1["test_mae"])
        direct = best_direct(t)
        direct_en = (f"; the best `direct` model, which does not learn the ratio (the room-temperature value is still one "
                     f"of its inputs), has CV MAE {pm(direct['cv_mae_mean'], direct['cv_mae_std'])}") if direct else ""
        direct_ja = (f"。比を学ばない最良の `direct` モデル（室温の値は入力の一つとして残る）の CV MAE は "
                     f"{pm(direct['cv_mae_mean'], direct['cv_mae_std'])}") if direct else ""
        out.append(L(
            f"**`{t.task_id}` と比で補正した室温の値。** 室温の値 × 開発データの平均の比（{dec(ref['ratio_dev'], 3)}）は "
            f"CV MAE {pm(ref['cv_mae_mean'], ref['cv_mae_std'])}、テスト MAE {num(ref['test_mae'])} {t.unit}。"
            f"選んだモデルはこれより CV で {pct(cv_gain)}、テストで {pct(test_gain)} 良い{direct_ja}。",
            f"**`{t.task_id}` against a scaled reference.** The room-temperature value × the mean development ratio "
            f"({dec(ref['ratio_dev'], 3)}) gives CV MAE {pm(ref['cv_mae_mean'], ref['cv_mae_std'])} and test MAE "
            f"{num(ref['test_mae'])} {t.unit}; the selected model improves on it by {pct(cv_gain)} in CV and "
            f"{pct(test_gain)} on the test set{direct_en}."))
    return out


def best_direct(t: TaskResult) -> dict | None:
    table = t.table("physics_base_comparison")
    if table is None or table.empty:
        return None
    row = table.loc[table["role"].eq("best_direct")]
    return None if row.empty else row.iloc[0].to_dict()


def bo_rule_lines(results: Results) -> list[str]:
    if bo_unavailable(results) or not any(results.bo.strategy(s) for s in RULE_STRATEGIES):
        return []
    rec = results.bo.record
    names = BO_NAMES_JA if current_language() == "ja" else BO_NAMES_EN
    rules = []
    for name in RULE_STRATEGIES:
        s = results.bo.strategy(name)
        if s is None:
            continue
        d = s[f"vs_{BO_REFERENCE}"]
        rules.append(L(f"{names[name]} − GP + qLogNEI の d > 0 / = 0 / < 0 は {d['d_pos']} / {d['d_zero']} / {d['d_neg']}",
                       f"{names[name]} minus GP + qLogNEI: d > 0 / = 0 / < 0 for {d['d_pos']} / {d['d_zero']} / "
                       f"{d['d_neg']} seeds"))
    k, n = rec.get("init_hit_seeds"), rec["config"]["n_seeds"]
    return [L(f"**ベイズ最適化と領域の経験則。** 同じ初期候補から、Al の原子分率が高い順、VEC が低い順に選ぶ 2 つの規則を加えた。"
              f"見つけた数の平均は上の結果にある。種ごとの対比：{'；'.join(rules)}。初期候補にすでに目標が入っていた種は {k}/{n}。",
              f"**BO against domain rules.** Two rules start from the same initial designs and then pick the highest Al "
              f"atomic fraction or the lowest VEC first; the mean numbers found are in the results above. Paired by "
              f"seed: {'; '.join(rules)}. Seeds whose initial design already held a target: {k}/{n}.")]


def bo_check_lines(results: Results) -> list[str]:
    """The README bullet on the two BO checks of the second review; their verdicts are in Finding 3."""
    if bo_unavailable(results) or not results.bo.record.get("publications"):
        return []
    rec = results.bo.record
    names = BO_NAMES_JA if current_language() == "ja" else BO_NAMES_EN
    follow = {p["strategy"]: p["followups_mean"] for p in rec["publications"]["strategies"]}
    shown = [s for s in (BO_REFERENCE, BASELINE, ET_STRATEGY) if s in follow]
    listed = L("、", ", ").join(f"{names[s]} {dec(follow[s])}" for s in shown)
    return [L(f"**ベイズ最適化の 2 つの確認。** 同じ日の 2 回目のレビューを受けて、同じ初期候補から調整しない Extra Trees を各ステップで"
              "学習し直して予測が最も高いものを選ぶ戦略を加え、各試行で目標を見つけた文献の数も数えた。判定は発見 3 にある。"
              f"すでに目標を見つけた文献から続けて見つけた目標の数（平均）：{listed}。",
              "**Two checks of the BO result.** After a second review the same day, an untuned Extra Trees, refitted at "
              "each step, picks its highest prediction from the same initial designs, and each campaign also counts "
              "the publications in which it found targets; the verdicts are in Finding 3. Targets found from a "
              f"publication in which a target had already been found, on average: {listed}.")]


def blank_temperature_lines(results: Results) -> list[str]:
    b = (results.posthoc or {}).get("blank_temperature")
    if not b:
        return []
    m, s, e = b["main"], b["sensitivity"], b["excluded"]
    return [L(f"**試験温度が空の `{b['task_id']}` のレコード。** {e['n_records']} 件（{e['n_dois']} 文献）が試験温度の欠けだけで"
              f"除かれている。テストグループの組成のものを除いて室温として加えると（{s['n_added']} 件追加）、固定した方式の CV MAE は "
              f"{pm(s['cv_mae_mean'], s['cv_mae_std'])}（主な結果は {pm(m['cv_mae_mean'], m['cv_mae_std'])}）。"
              "既定（`missing_temperature_as_rt: {}`）は原文を確かめるまで変えない。",
              f"**`{b['task_id']}` records without a test temperature.** {e['n_records']} records ({e['n_dois']} "
              f"publications) are excluded only because their test temperature is blank. Added as room temperature "
              f"after removing those whose composition is in a test group ({s['n_added']} added), the locked scheme "
              f"gives CV MAE {pm(s['cv_mae_mean'], s['cv_mae_std'])} (main result "
              f"{pm(m['cv_mae_mean'], m['cv_mae_std'])}). The default (`missing_temperature_as_rt: {{}}`) stays until "
              "the sources are checked.")]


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
    lines = header(results, "06 Post-hoc analyses (added after review)", "posthoc", created_at, report_commit)
    lines += [(f"> Added on {POSTHOC_DATE} after a review, with every result of reports 01–05 already seen. The rules "
               "were written into the code and `docs/design_decisions.md` (Post-hoc additions) before these results "
               "were produced. Nothing here changes the test split, the folds, the selection rules, the "
               "hyperparameters, the baseline check or the hypothesis library, and the test set is not used to choose "
               "anything."), ""]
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
        lines += section("6. Extra Trees surrogate in the BO simulation (second review)", [
            ("Added after a second review the same day, with every result above already seen; the rule was written "
             "into the code and `docs/design_decisions.md` first. `et_mean` refits the untuned Extra Trees of "
             "`modeling.et_params` at each step on the revealed candidates (random_state = the GP fit seed of the "
             "step) and picks the highest prediction, from the same initial designs as the other strategies. "
             "Reading: the gain is called specific to the GP only if `gp_mean` found more targets than `et_mean` for "
             f"more than half of the seeds. Full tables: `reports/05_bo.md`."), "",
            bullets(surrogate_conclusion(results)),
        ])
        lines += section("7. Target publications found in the BO simulation (second review)", [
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
