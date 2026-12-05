"""The generated blocks of README.md and README-日本語.md, and writing the report files."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path

from .. import SPEC_VERSION
from .. import hypotheses as hy
from .text import (
    BASE_REFERENCE_EN, BASE_REFERENCE_LONG_EN, current_language, dec, FAMILY_TEXT, integer, L, md_table, MISSING,
    missing, MODE_TEXT_EN, MODEL_NAMES, MODEL_NAMES_EN, num, pct, pm, PRODUCTION_CONFIG, r2_pm, readme_language,
    README_REPORT, tx,
)
from .results import Results, TaskResult
from .header import unique
from .selection import split_ratios
from .evaluation import importance_ready
from .bo import readme_bo_finding, readme_bo_line
from .posthoc import holdout_limitation, indicative_limitation, readme_posthoc_block, reading_text, test_below_cv_note


PROPERTY_NAMES = {   # first column of the results table: (Japanese, English); other tasks show their id
    "hv": ("ビッカース硬さ", "Vickers hardness"),
    "ys": ("降伏強さ", "Yield strength"),
    "uts_t": ("引張強さ", "Tensile strength"),
    "elong_t": ("伸び", "Elongation"),
    "ys_ht": ("高温降伏強さ", "High-temperature yield strength"),
    "e_exp": ("ヤング率", "Young’s modulus"),
}
BASE_REFERENCE_JA = {"physics_rom_e": "物理基準", "reference_rt": "室温の値"}
BASE_REFERENCE_LONG_JA = {"physics_rom_e": "混合則のヤング率", "reference_rt": "同じ合金状態の室温の耐力"}
MODE_TEXT_JA = {"direct": "直接", "delta": "{ref}からの残差", "ratio": "{ref}との比"}


def base_reference(t: TaskResult, long: bool = False) -> str | None:
    rule = ((t.info or {}).get("base_rule") or {}).get("rule")
    if current_language() == "ja":
        return (BASE_REFERENCE_LONG_JA if long else BASE_REFERENCE_JA).get(rule)
    return (BASE_REFERENCE_LONG_EN if long else BASE_REFERENCE_EN).get(rule)


def final_model_text(t: TaskResult) -> str:
    """'Extra Trees (residual on physics baseline, original features)' (README display)."""
    scheme_id = t.selection["scheme_id"]
    label, mode, version = scheme_id.split("|")
    name = L(MODEL_NAMES.get(label, label), MODEL_NAMES_EN.get(label, label))
    if mode == "none":
        return name
    ref = base_reference(t) or L("基準値", "reference value")
    mode_text = L(MODE_TEXT_JA.get(mode, mode), MODE_TEXT_EN.get(mode, mode)).format(ref=ref)
    return L(f"{name}（{mode_text}、{version} 特徴量）", f"{name} ({mode_text}, {version} features)")


def baseline_text(t: TaskResult) -> str:
    if t.floor_control == "Mean":
        return L("平均値", "mean")
    return base_reference(t) or L("基準値", "reference value")


def readme_rows(results: Results) -> list[dict]:
    rows = []
    for t in results.selected():
        info, s, e = t.info, t.selection, t.evaluation
        l1 = (e or {}).get("layer1") or {}
        task = L(f"`{t.task_id}`（{t.unit}）", f"`{t.task_id}` ({t.unit})")
        prop = L(*PROPERTY_NAMES[t.task_id]) if t.task_id in PROPERTY_NAMES else f"`{t.task_id}`"
        if s is None:
            status = L("モデル化しない", "not ready") if t.prepared and not t.ready else L("未学習", "not trained")
            rows.append({"property": prop, "task": task, "model": status})
            continue
        rows.append({
            "property": prop,
            "task": task,
            "records": f"{integer(info['eligibility_summary']['n_eligible'])} / {integer(info['split']['n_eligible_groups'])}",
            "model": final_model_text(t),
            "cv": pm(s["cv_metrics"]["mae_mean"], s["cv_metrics"]["mae_std"]),
            "cv_r2": r2_pm(s["cv_metrics"]),
            "test": num(l1.get("test_mae")) if t.has_test else L("テストセットなし", "no test set"),
            "test_r2": dec(l1.get("test_r2")) if t.has_test else MISSING,
            "baseline": (L(f"{num(l1.get('floor_mae_test'))}（{baseline_text(t)}）",
                           f"{num(l1.get('floor_mae_test'))} ({baseline_text(t)})") if t.has_test else MISSING),
            "improvement": pct(l1.get("mae_improvement_vs_floor_pct")) if t.has_test else MISSING,
            "passes": MISSING if not t.evaluated else (L("はい", "yes") if e["usable"] else L("いいえ", "no")),
            "reading": reading_text(results, t),
        })
    return rows


CHECK_HEADER = ("基準に勝つ（テスト前に固定した判定）", "Beats baseline (check fixed before testing)")
README_COLUMNS = (
    ("property", ("特性", "Property")), ("task", ("タスク（単位）", "Task (unit)")), ("records", ("レコード / グループ", "Records / groups")),
    ("model", ("最終モデル", "Final model")), ("cv", "CV MAE ± SD"), ("cv_r2", "CV R²"),
    ("test", ("テスト MAE", "Test MAE")), ("test_r2", ("テスト R²", "Test R²")), ("baseline", ("基準の MAE", "Baseline MAE")),
    ("improvement", ("改善率", "Improvement")), ("passes", CHECK_HEADER), ("reading", ("読み方（事後）", "Reading (post-hoc)")),
)


def reference_only(results: Results) -> list[dict]:
    """Descriptive note: tasks that pass the baseline check but whose
    improvement over the baseline is below report.reference_only_below_pct. It never changes the
    check. The improvement is the test one, or the CV one for tasks without a test set. Both
    languages are returned ("en", "ja") for the two READMEs."""
    threshold = results.cfg["report"].get("reference_only_below_pct")
    if threshold is None:
        return []
    out = []
    for t in results.evaluated:
        if not t.evaluation["usable"]:
            continue
        l1 = t.evaluation["layer1"]
        improvement = l1.get("mae_improvement_vs_floor_pct") if t.has_test else t.selection["improvement_vs_floor_pct"]
        if missing(improvement) or float(improvement) >= float(threshold):
            continue
        mae = l1.get("test_mae") if t.has_test else t.selection["cv_metrics"]["mae_mean"]
        base = l1.get("floor_mae_test") if t.has_test else t.selection["floor_mae"]
        where_en, where_ja = ("test", "テスト") if t.has_test else ("CV", "CV")
        with readme_language("en"):
            baseline_en = baseline_text(t)
        out.append({
            "task_id": t.task_id, "improvement": float(improvement), "threshold": float(threshold),
            "en": (f"`{t.task_id}` beats the baseline (check fixed before testing), but its {where_en} MAE ({num(mae)} {t.unit}) is only "
                   f"{pct(improvement)} better than the {baseline_en} baseline ({num(base)} {t.unit}), short of the "
                   f"{threshold:g}% this project asks of a useful model: the error is still large relative to the "
                   "target, so treat its predictions as indicative only. This note does not change the check."),
            "ja": (f"`{t.task_id}` はテスト前に固定した判定で基準に勝ったが、{where_ja}の MAE（{num(mae)} {t.unit}）は基準"
                   f"（{num(base)} {t.unit}）より {pct(improvement)} しか良くなく、有用なモデルの目安とした "
                   f"{threshold:g}% に届かない。目的変数に対して誤差がまだ大きいので、予測は参考にとどめる。"
                   "この注記は説明のためで、判定は変えない。"),
        })
    return out


def _fold_counts(results: Results) -> str:
    counts = sorted({(t.selection["n_reps"], t.selection["n_folds"]) for t in results.trained})
    return " / ".join(L(f"{r} 組 × {k} フォールド", f"{r} repeats × {k} folds") for r, k in counts)


def readme_table_notes(results: Results) -> list[str]:
    tie = results.cfg["modeling"]["simple_tie_pct"]
    references = [L(f"`{t.task_id}` は{base_reference(t, long=True)}", f"{base_reference(t, long=True)} for `{t.task_id}`")
                  for t in results.trained if t.floor_control == "Base" and base_reference(t, long=True)]
    negative = [t for t in results.evaluated if t.has_test and not missing(t.evaluation["layer1"].get("test_r2"))
                and float(t.evaluation["layer1"]["test_r2"]) < 0]
    names = ", ".join(f"`{t.task_id}`" for t in negative)
    text = L(
        "**最終モデル**：テストセットを開く前に、組成でグループ化した CV で決めたモデル・目的変数のモード・特徴量セット。"
        "**基準**：開発側の平均値、または基準値" + (f"（{'；'.join(references)}）" if references else "") + "。"
        f"**CV**：組成でグループ化した外側フォールド（{_fold_counts(results)}）の mean ± SD。R² は記述のためだけで、"
        f"選定には MAE を使う。**{CHECK_HEADER[0]}**：テストの前に決めた規則で、CV で基準より {tie:g}% を超えて良く、"
        "テストの MAE が基準より小さく、再現性のチェックをすべて通過したこと。**読み方（事後）**：結果を見た後の "
        "2026-12-05 に加えた報告の規則で、判定は変えない（下の「事後の追加」）。",
        "**Final model**: model, target mode and feature set fixed by composition-grouped CV before the test set was "
        "opened. **Baseline**: the development mean, or a reference value"
        + (f" ({'; '.join(references)})" if references else "") + ". "
        f"**CV**: mean ± SD over composition-grouped outer folds ({_fold_counts(results)}); R² is descriptive, "
        f"selection uses MAE. **{CHECK_HEADER[1]}**: more than {tie:g}% better than the baseline in CV, test MAE "
        "below the baseline's, every reproducibility check passed. **Reading (post-hoc)**: a report rule added on "
        "2026-12-05 after the results had been seen; it does not change the check (see Post-hoc additions below).")
    if negative:
        text += L(f"テストの R² が負（{names}）なのは、二乗誤差がそのテストセットの値のばらつきより大きいためで、"
                  "MAE では基準を上回っている。",
                  f" A negative test R² ({names}) means the squared error exceeds the spread of that test set's values, "
                  "although the MAE beats the baseline.")
    return [text + L("単位はタスクごとに違う。テストセットは同じデータからの内部の保留評価で一度だけ使い、前向きの検証ではない。",
                     " Units differ by task; the test set is an internal hold-out used once, not prospective validation.")]


SPEC_VERSION_DOC = "docs/development.md#spec_version"   # from the README


def readme_commit(results: Results, report_commit: str | None) -> str | None:
    """The code commit the README block names: evaluate's, else the report run's."""
    return (results.deliverables or {}).get("code_commit") or report_commit


def readme_block(results: Results, created_at: str, report_commit: str | None) -> str:
    """Results table and provenance for the README."""
    d = results.deliverables or {}
    bo_record = (results.bo.record if results.bo is not None and results.bo.completed else None) or {}
    configs = unique([d.get("config_name"), *(t.selection.get("config_name") for t in results.trained),
                       bo_record.get("config_name")])
    commit = readme_commit(results, report_commit)
    unrecorded, none = L("未記録", "unrecorded"), L("なし", "none")
    config = ", ".join(configs) or unrecorded
    run, short = d.get("run_id") or none, commit[:7] if commit else unrecorded
    summary = README_REPORT["summary"]
    below = test_below_cv_note(results)
    lines = [
        md_table(readme_rows(results), README_COLUMNS),
        "",
        *(f"{line}\n" for line in readme_table_notes(results) if results.trained),
        *([f"{below}\n"] if below else []),
        readme_bo_line(results),
        "",
        L(f"_`python -m mpeaml.report --update-readme` で生成（run `{run}`、コード `{short}`、設定 `{config}`、"
          f"[spec_version]({SPEC_VERSION_DOC}) `{SPEC_VERSION}`、{created_at[:10]}）。すべての識別子：[{summary}]({summary})（英語）。_",
          f"_Generated by `python -m mpeaml.report --update-readme` from run `{run}` (code `{short}`, config "
          f"`{config}`, [spec_version]({SPEC_VERSION_DOC}) `{SPEC_VERSION}`), {created_at[:10]}. All identifiers: "
          f"[{summary}]({summary})._"),
    ]
    if any(c != PRODUCTION_CONFIG for c in configs):
        lines += ["", L(f"> **注意：** 本番以外の設定（{', '.join(configs)}）で生成した。コミットしない。",
                        f"> **Note:** generated with a non-production config ({', '.join(configs)}); do not commit.")]
    return "\n".join(lines)


class ReadmeBlockError(ValueError):
    """The README has no single block to rewrite, or may not be updated."""


def readme_markers(name: str) -> tuple[str, str]:
    return f"<!-- {name}:start -->", f"<!-- {name}:end -->"


def update_readme_blocks(path: str | Path, blocks: Mapping[str, str]) -> bool:
    """Replace the text between the markers of each named block of the README;
    nothing else changes. Every block must appear exactly once. Returns True when the file changed."""
    path = Path(path)
    if not path.is_file():
        raise ReadmeBlockError(f"{path} is missing")
    text = original = path.read_text(encoding="utf-8")
    for name, block in blocks.items():
        start, end = readme_markers(name)
        if text.count(start) != 1 or text.count(end) != 1 or text.index(start) > text.index(end):
            raise ReadmeBlockError(f"{path.name}: expected one {start} ... {end} block")
        pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.DOTALL)
        body = block.strip()
        text = pattern.sub(lambda _, s=start, e=end, b=body: f"{s}\n{b}\n{e}" if b else f"{s}\n{e}", text)
    if text == original:
        return False
    path.write_text(text, encoding="utf-8", newline="\n")
    return True


def update_readme_block(path: str | Path, block: str) -> bool:
    """Replace the results block only. Returns True when the file changed."""
    return update_readme_blocks(path, {"results": block})


def readme_figures_block(results: Results, figures: Mapping[str, Sequence[str]]) -> str:
    """The README figures with captions written from the recorded values."""
    def image(key: str, alt: str) -> str:
        rels = figures.get(key) or []
        return f"![{alt}]({rels[0]})" if rels else L("_（図がない：`python -m mpeaml.run_all` を実行する）_",
                                                      "_(figure not generated: run `python -m mpeaml.run_all`)_")

    selection = README_REPORT["02_model_selection"]
    lines = [L("### 1. 予測 vs 実測", "### 1. Predicted vs measured"), "",
             image("readme_fig5", L("6 つの最終モデルの予測 vs 実測", "Predicted vs measured for the six final models")), ""]
    exploratory = ", ".join(f"`{x}`" for x in (t.task_id for t in results.evaluated if not t.has_test))
    lines.append(L(
        "塗りつぶし：保留テストセット。中抜き：開発側の折外予測。破線：y = x。極端な合金は中央に引き寄せられる。"
        + (f"テストセットのないタスク（{exploratory}）は折外の点だけを示す。" if exploratory else ""),
        "Filled points: held-out test set; hollow points: development out-of-fold predictions; dashed line: y = x. "
        "Extreme alloys are pulled towards the middle."
        + (f" Tasks without a test set ({exploratory}) show out-of-fold points only." if exploratory else "")))
    lines += ["", L("### 2. 分割方式で見積もりがどう変わるか", "### 2. How the split choice changes the estimate"), "",
              image("readme_fig1", L("組成グループ CV に対する各分割方式の CV MAE",
                                     "CV MAE of each split method relative to composition-grouped CV")), ""]
    lines.append(split_caption(results))
    lines += ["", L("### 3. 物理基準（ヤング率）", "### 3. Physics baseline (Young's modulus)"), "",
              image("readme_fig3", L("ヤング率：混合則と最終モデル", "Young's modulus: rule of mixtures vs the final model")), "",
              L("`e_exp` のテストレコードを混合則（a）と最終モデル（b）に対して示す。（c）は物理基準、最良の `direct` モデル、"
                "物理基準との残差または比を学ぶ最良のモデルの CV MAE。",
                "`e_exp` test records against the rule of mixtures (a) and the final model (b); (c) CV MAE of the "
                "physics baseline, the best `direct` model and the best models that learn the residual or ratio to it."),
              "", L("### 4. ベイズ最適化の回顧シミュレーション", "### 4. Retrospective Bayesian optimization"), "",
              image("readme_fig4", L("戦略ごとの見つけた目標の数と最良値",
                                     "Targets found and best value so far by selection strategy")), "",
              L("鋳造材の硬さのレコードを固定した候補池とし、同じランダムな初期候補から、ランダム、GP の予測が最も高いもの、"
                "qLogNEI（改善が見込める度合いで選ぶ獲得関数）、または事後に加えた 2 つの経験則（Al の原子分率が高い順、VEC が低い順）の"
                "いずれかで 1 組成ずつ選んで、見つけた最も硬い組成の数（a、破線はランダム選択の解析的な期待値）と"
                "その時点の最良値（b）を数える。",
                "Cast-alloy hardness records as a fixed candidate pool: from the same random start, each campaign picks "
                "one composition at a time — at random, by the highest GP prediction, by qLogNEI (the expected "
                "improvement over the best so far), or by one of two domain rules added post-hoc (highest Al fraction "
                "first, lowest VEC first) — and counts the "
                "hardest compositions found (a; dashed: analytic expectation for random) and the best value so far (b)."),
              "", L(f"比較した全構成の外側フォールド MAE の箱ひげ図：[{selection}]({selection})（英語）。",
                    f"Outer-fold box plots of every compared configuration: [{selection}]({selection}).")]
    return "\n".join(lines)


def split_caption(results: Results) -> str:
    """Caption of the split figure, numbers from the recorded ratios."""
    random, doi, strict = (split_ratios(results, m) for m in ("random", "doi", "comp_key+doi"))
    if not random:
        return L("分割方式の感度は計算していない（`split_sensitivity: false`）。",
                 "Split sensitivity was not computed (`split_sensitivity: false`).")
    ordered = L("、", ", ").join(f"`{k}` {dec(v)}" for k, v in sorted(random.items(), key=lambda kv: kv[1]))
    low, high = dec(min(random.values())), dec(max(random.values()))
    text = L("選定に使った組成グループ CV に対する、各分割方式の CV MAE の比（縦線が 1.0）。同じ組成のレコードを学習と検証の"
             f"両方に置くランダム KFold は {low}–{high} 倍（{ordered}）：漏れによる楽観の大きさはタスクによって違う。",
             "CV MAE of each alternative split divided by that of the composition-grouped CV used for selection "
             "(line at 1.0). Random KFold, which lets records of one composition sit on both sides, gives "
             f"{low}–{high}× ({ordered}): the leak flatters some tasks and hardly others.")
    parts = []
    if doi:
        above = sum(v > 1 for v in doi.values())
        parts.append(L(f"文献単位（`doi`）では {dec(min(doi.values()))}–{dec(max(doi.values()))} 倍（{above}/{len(doi)} タスクで 1 超）",
                       f"by publication (`doi`) {dec(min(doi.values()))}–{dec(max(doi.values()))}× "
                       f"({above} of {len(doi)} tasks above 1)"))
    if strict:
        above = sum(v > 1 for v in strict.values())
        parts.append(L(f"組成と文献の両方（`comp_key+doi`）では {dec(min(strict.values()))}–{dec(max(strict.values()))} 倍"
                       f"（{above}/{len(strict)}）",
                       f"by composition and publication (`comp_key+doi`) {dec(min(strict.values()))}–"
                       f"{dec(max(strict.values()))}× ({above} of {len(strict)})"))
    if parts:
        text += L("見たことのない文献の合金は予測が難しい：" + "；".join(parts) + "。",
                  " Alloys from unseen publications are harder: grouping " + "; ".join(parts) + ".")
    return text + L("ランダム KFold は反例で、選定には使わない。", " Random KFold is a counterexample only, never used for selection.")


def readme_learned_block(results: Results) -> str:
    """'What the models learned': one table row per task with the column families that matter
    and the top columns whose direction matches the expected effect."""
    ready = [t for t in results.evaluated if importance_ready(t)]
    if not ready:
        return L("_置換重要度の結果がない：`python -m mpeaml.evaluate` を実行する。_",
                 "_Permutation importance not available: run `python -m mpeaml.evaluate`._")
    first = ready[0].evaluation["importance"]
    lang = current_language()
    rows = []
    for t in ready:
        families, matched = hy.readme_cells(t.task_id, t.evaluation["importance"], t.table("feature_effects"),
                                            FAMILY_TEXT, max_matched=LEARNED_MAX_MATCHED, lang=lang)
        rows.append({"task": f"`{t.task_id}`", "families": families, "matched": matched})
    evaluation = README_REPORT["03_evaluation"]
    lines = [
        L(f"開発側のフォールドでの置換重要度（列または同じ族の列をまとめて並べ替えたときの MAE の増加。{first['n_folds']} "
          f"フォールド × {first['n_repeats']} 回）と、最終モデルの影響の向き（ALE）。mean − SD > 0 の族と列だけを数え、"
          f"結果を読む前に文献から書き出しておいた予想と向きが一致するときだけ、物理的な理由を示す。",
          "Permutation importance on the development folds (MAE increase when a column or a family of columns is "
          f"shuffled; {first['n_folds']} folds × {first['n_repeats']} shuffles) and effect directions (ALE) of the final "
          "model. Only families and columns with mean − SD > 0 count, and a physical reason is given only when the "
          "direction matches the effect expected from the literature, written down before the results were read."),
        "",
        md_table(rows, LEARNED_COLUMNS),
        "",
        hy.CLOSING[lang] + L(f"値・残りの列・タスクごとの注意：[{evaluation}]({evaluation})（英語）。",
                             f" Values, the remaining columns and the caveats per task: [{evaluation}]({evaluation})."),
    ]
    refs = hy.reference_lines(k for t in ready for k in hy.cited_keys(
        t.task_id, t.evaluation["importance"], t.table("feature_effects"), max_matched=LEARNED_MAX_MATCHED))
    if refs:
        lines += ["", L("文献：", "References: ") + " ".join(f"[{i}] {r}" for i, r in enumerate(refs, 1))]
    return "\n".join(lines)


LEARNED_MAX_MATCHED = 3
LEARNED_COLUMNS = (
    ("task", ("タスク", "Task")), ("families", ("効いている列の族（大きい順）", "Column families that matter, largest first")),
    ("matched", ("予想どおりの向きの上位の列：考えられる理由（仮説）",
                 "Top columns in the expected direction: possible reason (hypothesis)")),
)


# Published results on related data, checked against the papers' full texts (2026-12-02). They are
# context for the README, never a target: data, splits and scope differ. Texts are
# (ja, en) pairs for the two READMEs.
LITERATURE = (
    {
        "task": "hv", "cite": "Berry et al. 2024", "doi": "10.1002/adem.202302064",
        "data": ("Gorsse らの集成、370 合金。欠けた硬さは可能なら耐力から換算し、残りはデータセットの平均値で埋めた",
                 "Gorsse et al. compilation, 370 alloys; missing hardness converted from yield strength where "
                 "possible, the rest set to the dataset mean"),
        "validation": ("ランダム 5 分割 CV", "random 5-fold CV"),
        "reported": ("ランダムフォレスト：MAE 66.1 HV、R² 0.74", "random forest: MAE 66.1 HV, R² 0.74"),
    },
    {
        "task": "ys", "cite": "Giles et al. 2022", "doi": "10.1038/s41524-022-00926-0",
        "data": ("Couzinié らの高融点合金、圧縮のみ：試験温度の違う 284 個の耐力",
                 "Couzinié et al. refractory alloys, compression only: 284 yield strengths across test temperatures"),
        "validation": ("ランダム 5 分割 CV を 1,000 回反復。記述子とハイパーパラメータは同じ CV で選んだ",
                       "random 5-fold CV repeated 1,000×; descriptors and hyperparameters chosen on the same CV"),
        "reported": ("ランダムフォレスト：MAE 118 MPa、R² 0.895", "random forest: MAE 118 MPa, R² 0.895"),
        "subset": ("test_type", "C", ("圧縮のレコードだけ", "compression records only")),
    },
)
LEAK_FLATTERS_BELOW = 0.95   # random-KFold / grouped CV MAE below this reads as "optimistic" (wording only)
LITERATURE_COLUMNS = (
    ("study", ("文献", "Study")), ("data", ("データ", "Data")), ("validation", ("検証", "Validation")),
    ("reported", ("報告値", "Reported")),
    ("ours", ("本プロジェクト、同じ物性（組成グループ CV）", "This project, same property (composition-grouped CV)")),
)


def _oof_subset_mae(results: Results, task_id: str, column: str, value: str) -> tuple[float, int] | None:
    """MAE and count of the development out-of-fold predictions of one task where column == value."""
    table = results.all_predictions()
    if table is None or column not in table.columns:
        return None
    part = table.loc[table["task_id"].eq(task_id) & table["prediction_source"].eq("development_oof")
                     & table[column].astype(str).eq(value)]
    return (float(part["abs_error"].mean()), int(len(part))) if len(part) else None


def readme_literature_block(results: Results) -> str:
    """Published results next to this project's for the same property: the studies'
    own numbers, this project's recorded CV, and the recorded split ratios that show how much a
    random split would flatter each task here."""
    random, doi = split_ratios(results, "random"), split_ratios(results, "doi")
    trained = {t.task_id: t for t in results.trained}
    sep = L("；", "; ")
    rows = []
    for ref in LITERATURE:
        t = trained.get(ref["task"])
        if t is None:
            ours = L(f"`{ref['task']}` 未学習", f"`{ref['task']}` not trained")
        else:
            cv = t.selection["cv_metrics"]
            mae = f"CV MAE {pm(cv['mae_mean'], cv['mae_std'])} {t.unit}"
            ours = L(f"`{t.task_id}`：{mae}、R² {r2_pm(cv)}", f"`{t.task_id}`: {mae}, R² {r2_pm(cv)}")
            if ref.get("subset"):
                column, value, label = ref["subset"]
                sub = _oof_subset_mae(results, t.task_id, column, value)
                if sub is not None:
                    ours += sep + L(f"{tx(label)}：MAE {num(sub[0])} {t.unit}（折外予測 {integer(sub[1])} 件）",
                                    f"{tx(label)}: MAE {num(sub[0])} {t.unit} ({integer(sub[1])} out-of-fold predictions)")
            if t.task_id in random:
                ours += sep + L(f"ランダム KFold ×{dec(random[t.task_id])}", f"random KFold ×{dec(random[t.task_id])}")
        rows.append({"study": f"[{ref['cite']}](https://doi.org/{ref['doi']})", "data": tx(ref["data"]),
                     "validation": tx(ref["validation"]), "reported": tx(ref["reported"]), "ours": ours})
    lines = [md_table(rows, LITERATURE_COLUMNS), ""]
    tasks = [ref["task"] for ref in LITERATURE if ref["task"] in random and ref["task"] in doi]
    if tasks:
        flatter = L("、", ", ").join(f"`{x}` ×{dec(random[x])}" for x in tasks)
        harder = L("、", ", ").join(f"`{x}` ×{dec(doi[x])}" for x in tasks)
        optimistic = L("、", ", ").join(f"`{x}`" for x in tasks if random[x] < LEAK_FLATTERS_BELOW)
        fair = L("、", ", ").join(f"`{x}`" for x in tasks if random[x] >= LEAK_FLATTERS_BELOW)
        verdict = L("、", " and ").join(filter(None, [
            L(f"{optimistic} では楽観的", f"optimistic for {optimistic}") if optimistic else "",
            L(f"{fair} ではほぼ公平", f"close to fair for {fair}") if fair else ""]))
        lines.append(L(
            "データ・範囲・分割が違うので、これは順位づけではなく文脈である。ランダムな分割では、同じ合金のレコード（試験温度の"
            "系列や、複数の文献にある同じ組成）が学習と検証の両方に入る。このデータでは、組成グループ CV に対するランダム KFold "
            f"の CV MAE の比は {flatter} で、文献のランダム分割の誤差は、{verdict}である。どちらの研究も文献単位では保留して"
            f"いない。ここではその比は {harder}（図 2）。",
            "Data, scope and splits differ, so this is context, not a ranking. Random folds put records of one alloy "
            "(a temperature series, or repeats from several papers) on both sides of a split. On this data, the CV MAE "
            f"with random KFold relative to composition-grouped CV is {flatter}, so a published random-split error is "
            f"{verdict}. Neither study held out whole publications; here that ratio is {harder} (Figure 2)."))
    return "\n".join(lines)


def readme_limitations_block(results: Results) -> str:
    """Generated items of the README limitations: the group hold-out with the numbers of the tasks
    read "CV only", and the tasks read "indicative" with their reason (post-hoc Reading)."""
    if not results.evaluated:
        return ""
    return "\n".join([holdout_limitation(results), *indicative_limitation(results)])


def readme_blocks(results: Results, figures: Mapping[str, Sequence[str]], created_at: str,
                  report_commit: str | None) -> dict[str, str]:
    """Every generated block of the README in the current README language."""
    return {
        "results": readme_block(results, created_at, report_commit),
        "bo_finding": readme_bo_finding(results),
        "literature": readme_literature_block(results),
        "figures": readme_figures_block(results, figures),
        "learned": readme_learned_block(results),
        "posthoc": readme_posthoc_block(results),
        "limitations": readme_limitations_block(results),
    }


def write_report(path: str | Path, text: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8", newline="\n")
    return path
