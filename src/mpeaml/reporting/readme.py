"""The generated blocks of README.md and README-日本語.md, and writing the report files."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path

from .. import SPEC_VERSION
from .. import hypotheses as hy
from .text import (
    BASE_REFERENCE_EN, BASE_REFERENCE_LONG_EN, current_language, dec, FAMILY_TEXT, integer, L, md_table, MISSING,
    missing, MODE_TEXT_EN, MODEL_NAMES, MODEL_NAMES_EN, num, pct, pm, PRODUCTION_CONFIG, r2_pm,
    README_REPORT, tx,
)
from .results import Results, TaskResult
from .header import unique
from .selection import split_ratios
from .evaluation import importance_ready
from .bo import readme_bo_finding
from .posthoc import CV_ONLY_ABOVE, holdout_limitation, indicative_limitation, MIN_CV_R2, reading, READINGS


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


MODE_SHORT = {"delta": ("残差", "residual"), "ratio": ("比", "ratio")}
CONTROL_SHORT = {"mean": ("平均値", "mean"), "scaled": ("比で補正した室温の値", "scaled room-temperature value")}
BASE_SHORT = {"physics_rom_e": ("混合則", "rule of mixtures"), "reference_rt": ("室温の値", "room-temperature value")}
BASE_LONG = {"physics_rom_e": ("混合則のヤング率", "the rule-of-mixtures modulus"),
             "reference_rt": ("同じ合金状態の室温の耐力", "the room-temperature yield strength")}
README_READINGS = {"cv_only": ("探索的、CV のみ", "exploratory, CV only")}


def short_model_text(t: TaskResult) -> str:
    """'Extra Trees (ratio)' (README results table; the feature set is in reports/summary.md)."""
    model, mode = t.selection["scheme"]["model"], t.selection["scheme"]["mode"]
    name = L(MODEL_NAMES.get(model, model), MODEL_NAMES_EN.get(model, model))
    if mode not in MODE_SHORT:
        return name
    return L(f"{name}（{MODE_SHORT[mode][0]}）", f"{name} ({MODE_SHORT[mode][1]})")


def _base_rule(t: TaskResult) -> str | None:
    return ((t.info or {}).get("base_rule") or {}).get("rule")


def control_short(t: TaskResult, key: str) -> str:
    if key == "base":
        return L(*BASE_SHORT.get(_base_rule(t), ("基準値", "reference value")))
    return L(*CONTROL_SHORT[key])


def needs_reference_input(t: TaskResult) -> bool:
    """Tasks whose inputs include a measured reference value of the same alloy state (ys_ht)."""
    return _base_rule(t) == "reference_rt"


def readme_rows(results: Results) -> list[dict]:
    """One row per task: CV, test MAE, the strongest control and the gain over it, and the Reading. A task
    read "CV only" shows the CV gain over its control and no test MAE."""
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
        r = reading(results, t) if t.evaluated else {"key": None}
        key = r["key"]
        row = {
            "property": prop, "task": task,
            "records": f"{integer(info['eligibility_summary']['n_eligible'])} / {integer(info['split']['n_eligible_groups'])}",
            "model": short_model_text(t),
            "cv": pm(s["cv_metrics"]["mae_mean"], s["cv_metrics"]["mae_std"]),
            "cv_r2": dec(s["cv_metrics"].get("r2_mean")),
            "test": num(l1.get("test_mae")) if t.has_test and key != "cv_only" else MISSING,
            "control": MISSING, "gain": MISSING,
            "reading": MISSING if key is None else L(*README_READINGS.get(key, READINGS[key])),
        }
        if key == "cv_only" or (t.evaluated and not t.has_test):
            row["control"] = L(f"{control_short(t, 'base' if t.floor_control == 'Base' else 'mean')} "
                               f"{num(s['floor_mae'])}（CV）",
                               f"{control_short(t, 'base' if t.floor_control == 'Base' else 'mean')} "
                               f"{num(s['floor_mae'])} (CV)")
            row["gain"] = f"{pct(s['improvement_vs_floor_pct'])} (CV)"
        elif "strongest" in r:
            row["control"] = f"{control_short(t, r['strongest'])} {num(r['strongest_mae'])}"
            row["gain"] = pct(r["improvement"])
        if key in ("usable", "indicative") and needs_reference_input(t):
            row["reading"] += "*"
        rows.append(row)
    return rows


README_COLUMNS = (
    ("property", ("特性", "Property")), ("task", ("タスク（単位）", "Task (unit)")), ("records", ("レコード / グループ", "Records / groups")),
    ("model", ("最終モデル", "Final model")), ("cv", "CV MAE ± SD"), ("cv_r2", "CV R²"),
    ("test", ("テスト MAE", "Test MAE")), ("control", ("最も強い対照（MAE）", "Strongest control (MAE)")),
    ("gain", ("最も強い対照に対する改善（テスト）", "Gain over strongest control (test)")),
    ("reading", ("読み方", "Reading")),
)


def _fold_counts(results: Results) -> str:
    counts = sorted({(t.selection["n_reps"], t.selection["n_folds"]) for t in results.trained})
    return " / ".join(L(f"{r} 組 × {k} 個の外側フォールド", f"{r} repeat{'s' if r != 1 else ''} × {k} outer folds")
                      for r, k in counts)


def _controls_text(results: Results) -> str:
    """'the development mean, the rule-of-mixtures modulus (`e_exp`), or ... (`ys_ht`)'."""
    parts = [L("開発側の平均値", "the development mean")]
    for t in results.trained:
        rule = _base_rule(t)
        if t.floor_control == "Base" and rule in BASE_LONG and rule != "reference_rt":
            parts.append(L(f"{BASE_LONG[rule][0]}（`{t.task_id}`）", f"{BASE_LONG[rule][1]} (`{t.task_id}`)"))
        if rule == "reference_rt":
            parts.append(L(f"開発データの平均の比で補正した{BASE_LONG[rule][0]}（`{t.task_id}`）",
                           f"{BASE_LONG[rule][1]} scaled by the mean development ratio (`{t.task_id}`)"))
    if len(parts) == 1:
        return parts[0]
    return L("、".join(parts[:-1]) + "、または" + parts[-1], ", ".join(parts[:-1]) + ", or " + parts[-1])


def readme_table_notes(results: Results) -> list[str]:
    """The notes under the results table: how the final model and the strongest control are defined, the
    Reading rule (set after the first results) and the check fixed before testing, and the facts a reader
    would otherwise ask about (negative test R², test MAE below CV MAE)."""
    cfg_report = results.cfg["report"]
    tie = results.cfg["modeling"]["simple_tie_pct"]
    passed = [t for t in results.evaluated if t.evaluation["usable"]]
    readings = {t.task_id: reading(results, t) for t in results.evaluated}
    first = L(
        f"**最終モデル**：テストセットを開く前に、組成でグループ化した CV（{_fold_counts(results)}の "
        "mean ± SD）で決めた。テストセットは同じデータからの内部の保留評価で、一度だけ使った。",
        f"**Final model**: fixed by composition-grouped CV (mean ± SD over {_fold_counts(results)}) before "
        "the test set was opened; the test set is an internal hold-out, used once.")
    second = L(
        f"**最も強い対照**：同じレコードに対する最良の自明な予測。{_controls_text(results)}。"
        f"**読み方**：テストの最大の組成グループがテストのレコードの {CV_ONLY_ABOVE:.0%} を超えると CV のみ；"
        f"最も強い対照に対する改善が {cfg_report['reference_only_below_pct']:g}% 未満か CV の R² が {MIN_CV_R2:g} 未満なら"
        "参考；それ以外は使える。これらの閾値は最初の結果を見た後に決めた。テスト前に固定した判定（CV で平均値または基準値より "
        f"{tie:g}% を超えて良く、テストでも勝つ）は {len(passed)}/{len(results.evaluated)} タスクが通り、区別に使えないほど"
        "緩かった（[監査ログ](docs/audit.md)、英語）。",
        f"**Strongest control**: the best trivial prediction on the same records: {_controls_text(results)}. "
        f"**Reading**: CV only when one composition group holds more than {CV_ONLY_ABOVE:.0%} of the test records; "
        f"indicative when the gain over the strongest control is below {cfg_report['reference_only_below_pct']:g}% or "
        f"the CV R² is below {MIN_CV_R2:g}; usable otherwise. These thresholds were set after the first results. The "
        f"check fixed before testing (more than {tie:g}% better than the mean or the reference value in CV, and better "
        f"on the test set) was passed by {len(passed)} of {len(results.evaluated)} tasks and proved too loose to tell "
        "them apart ([audit log](docs/audit.md)).")
    third = []
    starred = [t for t in passed if needs_reference_input(t)]
    if starred:
        names = L("、", ", ").join(f"`{t.task_id}`" for t in starred)
        third.append(L(f"\\* {names} は同じ合金状態の室温の実測値を入力に使う。",
                       f"\\* {names} needs a measured room-temperature value of the same alloy state."))
    negative = [t for t in results.evaluated if t.has_test and not missing(t.evaluation["layer1"].get("test_r2"))
                and float(t.evaluation["layer1"]["test_r2"]) < 0]
    if negative:
        listed = L("、", ", ").join(f"`{t.task_id}`（{dec(t.evaluation['layer1']['test_r2'])}）" if current_language() == "ja"
                                    else f"`{t.task_id}` ({dec(t.evaluation['layer1']['test_r2'])})" for t in negative)
        third.append(L(f"テストの R² は {listed} で負：二乗誤差がそのテストセットの値のばらつきより大きい。",
                       f"Test R² is negative for {listed}: the squared error exceeds the spread of those test values."))
    below = [t for t in results.evaluated if t.has_test and readings[t.task_id]["key"] in ("usable", "indicative")
             and float(t.evaluation["layer1"]["test_mae"]) < float(t.selection["cv_metrics"]["mae_mean"])]
    if below:
        listed = L("、", ", ").join(f"`{t.task_id}`" for t in below)
        easier = [t for t in below if float(t.evaluation["layer1"]["floor_mae_test"]) < float(t.selection["floor_mae"])]
        k = sorted({t.selection["n_folds"] for t in below})
        fraction = " / ".join(f"{n - 1}/{n}" for n in k)
        text = L(f"テストの MAE が CV より小さい（{listed}）のは、最終モデルが開発データ全体で学習する（CV の各学習はその "
                 f"{fraction}）ため",
                 f"Test MAE is below CV MAE for {listed}: the final model is trained on all development records (each CV "
                 f"fit sees {fraction} of them)")
        if easier:
            names = L("、", ", ").join(f"`{t.task_id}`" for t in easier)
            text += L(f"で、{names} ではテストセットが基準にとっても易しい。",
                      f", and for {names} the test set is easier for the baseline too.")
        else:
            text += L("。", ".")
        third.append(text)
    third.append(L("単位はタスクごとに違う。", "Units differ by task."))
    return [first + L("", " ") + second, L("", " ").join(third)]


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
    lines = [
        md_table(readme_rows(results), README_COLUMNS),
        "",
        *(f"{line}\n" for line in readme_table_notes(results) if results.evaluated),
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


def _test_or_oof(results: Results, t: TaskResult):
    table = results.all_predictions()
    if table is None:
        return None
    part = table.loc[table["task_id"].eq(t.task_id)]
    return part.loc[part["prediction_source"].eq("test" if t.has_test else "development_oof")]


SQUEEZED_BELOW = 0.6     # 5th–95th percentile spread of the predictions / that of the measured values
FAR_BELOW_BASE = 0.5     # measured value below this fraction of the physics baseline


def parity_notes(results: Results) -> list[str]:
    """The patterns of the parity figure a reader sees first, with the recorded values: the hardest test
    record of the simulation's task, the dominant group of a task read from CV only, records far below
    their physics baseline, and predictions squeezed into a band. Descriptions only; the reasons are in
    the author's reading."""
    out = []
    table = results.all_predictions()
    if table is None:
        return out
    bo = results.bo
    bo_task = results.cfg["bo"]["task"]
    y_max = bo.record["pool"]["y_max"] if bo is not None and bo.completed else None
    for t in results.evaluated:
        part = _test_or_oof(results, t)
        if part is None or part.empty:
            continue
        r = reading(results, t)
        if t.task_id == bo_task and t.has_test:
            top = part.loc[part["actual"].idxmax()]
            pool_max = y_max is not None and abs(float(top["actual"]) - float(y_max)) < 1e-6
            n_same = int(table.loc[table["task_id"].eq(t.task_id) & table["comp_key"].eq(top["comp_key"])].shape[0])
            single = L("記録は 1 件", "a single record") if n_same == 1 else L(f"記録は {n_same} 件", f"{n_same} records")
            out.append(L(
                f"`{t.task_id}`：{num(top['actual'])} {t.unit} のテスト点（予測 {num(top['predicted'])}）は "
                f"{top['formula']}（{top['processing']}、{single}）"
                + ("で、候補選択シミュレーションの候補池で最も硬い組成でもある（出典の注記は reports/05_bo.md の表 3）" if pool_max else "")
                + "。",
                f"`{t.task_id}`: the test point at {num(top['actual'])} {t.unit} predicted at {num(top['predicted'])} is "
                f"{top['formula']} ({top['processing']}, {single})"
                + ("; it is also the hardest composition of the candidate-selection pool (source note: reports/05_bo.md, "
                   "Table 3)" if pool_max else "") + "."))
        if r.get("key") == "cv_only":
            b = r["balance"]
            group = part.loc[part["system_key"].astype(str).eq(str(b["system"]))]
            out.append(L(
                f"`{t.task_id}`：{num(group['predicted'].median())} {t.unit} 付近の帯は 1 つの合金系 {b['system']}"
                f"（テスト {b['n_test']} 件中 {b['largest']} 件）で、開発側に同じ組成はない。このタスクは CV だけで読む。",
                f"`{t.task_id}`: the band near {num(group['predicted'].median())} {t.unit} is one alloy system, "
                f"{b['system']} ({b['largest']} of {b['n_test']} test records), a composition never seen in development; "
                "this task is read from CV only."))
        if ((t.info or {}).get("base_rule") or {}).get("rule") == "physics_rom_e" and "base_y" in part:
            low = part.loc[part["actual"].astype(float) < FAR_BELOW_BASE * part["base_y"].astype(float)]
            if len(low):
                out.append(L(
                    f"`{t.task_id}`：実測 {num(low['actual'].min())}–{num(low['actual'].max())} {t.unit}、予測 "
                    f"{num(low['predicted'].median())} 付近の {len(low)} 点は、混合則の値の半分より低く記録されている"
                    "（著者の読みを参照）。",
                    f"`{t.task_id}`: the {len(low)} points measured at {num(low['actual'].min())}–"
                    f"{num(low['actual'].max())} {t.unit} and predicted near {num(low['predicted'].median())} are recorded "
                    "below half the rule-of-mixtures modulus (see the author's reading)."))
        if r.get("key") == "indicative":
            both = table.loc[table["task_id"].eq(t.task_id)]
            pred = both["predicted"].astype(float).quantile([0.05, 0.95]).to_numpy()
            act = both["actual"].astype(float).quantile([0.05, 0.95]).to_numpy()
            if (pred[1] - pred[0]) < SQUEEZED_BELOW * (act[1] - act[0]):
                out.append(L(
                    f"`{t.task_id}`：予測は {num(pred[0])}–{num(pred[1])} {t.unit} に押し込まれ、実測は "
                    f"{num(act[0])}–{num(act[1])}（いずれも 5–95 パーセンタイル）に広がる。",
                    f"`{t.task_id}`: predictions are squeezed into {num(pred[0])}–{num(pred[1])} {t.unit} while measured "
                    f"values span {num(act[0])}–{num(act[1])} (5th–95th percentiles)."))
    return out


def readme_figures_block(results: Results, figures: Mapping[str, Sequence[str]]) -> str:
    """The two README figures (split sensitivity, parity) with captions written from the recorded values."""
    def image(key: str, alt: str) -> str:
        rels = figures.get(key) or []
        return f"![{alt}]({rels[0]})" if rels else L("_（図がない：`python -m mpeaml.run_all` を実行する）_",
                                                      "_(figure not generated: run `python -m mpeaml.run_all`)_")

    lines = [L("### 1. 分割方式で見積もりがどう変わるか", "### 1. How the split choice changes the estimate"), "",
             image("readme_split", L("組成グループ CV に対する各分割方式の CV MAE",
                                     "CV MAE of each split method relative to composition-grouped CV")), "",
             split_caption(results), "",
             L("### 2. 予測 vs 実測", "### 2. Predicted vs measured"), "",
             image("readme_parity", L(f"{len(results.evaluated)} つの最終モデルの予測 vs 実測",
                                      f"Predicted vs measured for the {len(results.evaluated)} final models")), ""]
    exploratory = ", ".join(f"`{x}`" for x in (t.task_id for t in results.evaluated if not t.has_test))
    caption = L("塗りつぶし：保留テストセット。中抜き：開発側の折外予測。破線：y = x。"
                + (f"テストセットのないタスク（{exploratory}）は折外の点だけを示す。" if exploratory else ""),
                "Filled: held-out test set; hollow: development out-of-fold; dashed: y = x."
                + (f" Tasks without a test set ({exploratory}) show out-of-fold points only." if exploratory else ""))
    notes = parity_notes(results)
    if notes:
        caption += L("目立つ点：", " What stands out: ") + L("", " ").join(notes)
    lines.append(caption)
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
        L(f"開発側の {first['n_folds']} フォールドでの置換重要度（族を先に読む）と、最終モデルの ALE による効きの向き。"
          "向きが結果を読む前に文献から書き出しておいた予想と一致するときだけ、物理的な理由を示す。",
          f"Permutation importance on the {first['n_folds']} development folds (families first) and effect directions "
          "(ALE) of the final model; a physical reason is given only where the direction matches the effect expected "
          "from the literature, written down before the results were read."),
        "",
        md_table(rows, LEARNED_COLUMNS),
        "",
        hy.CLOSING[lang] + L(f"値・残りの列・SHAP による照合・タスクごとの注意：[{evaluation}]({evaluation})（英語）。",
                             f" Values, the remaining columns, the SHAP cross-check and the caveats per task: "
                             f"[{evaluation}]({evaluation})."),
    ]
    keys = list(dict.fromkeys(k for t in ready for k in hy.cited_keys(
        t.task_id, t.evaluation["importance"], t.table("feature_effects"), max_matched=LEARNED_MAX_MATCHED)))
    if keys:
        lines += ["", L("文献：", "References: ") + ", ".join(
            f"[{hy.REFERENCES[k]['cite']}](https://doi.org/{hy.REFERENCES[k]['doi']})" for k in keys) + L("。", ".")]
    return "\n".join(lines)


LEARNED_MAX_MATCHED = 3
LEARNED_COLUMNS = (
    ("task", ("タスク", "Task")), ("families", ("効いている列の族（大きい順）", "Column families that matter, largest first")),
    ("matched", ("上位の列とその効き方（予想どおりの向きなら考えられる理由）",
                 "Top columns and their effect (with a possible reason where the direction is as expected)")),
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
            f"データ・範囲・分割が違うので順位づけではなく文脈である。このデータでは、ランダムな分割の誤差は組成グループ CV の "
            f"{flatter} 倍（文献のランダム分割の誤差は {verdict}）、文献ごと保留すると {harder} 倍になる（図 1）。",
            f"Data, scope and splits differ, so this is context, not a ranking: on this data a random split gives {flatter} "
            f"of the composition-grouped CV error (so a published random-split error is {verdict}), and holding out whole "
            f"publications, which neither study did, gives {harder} (Figure 1)."))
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
        "figures": readme_figures_block(results, figures),
        "learned": readme_learned_block(results),
        "literature": readme_literature_block(results),
        "limitations": readme_limitations_block(results),
    }


def write_report(path: str | Path, text: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8", newline="\n")
    return path
