"""Hypothesis library and the rule that matches it to the permutation importance.

Only top single columns whose permutation importance has mean - SD > 0 are interpreted. A
hypothesis is adopted only when the column's effect direction (ALE, or the order of the
categorical levels) agrees with the library. A column without an entry, or with the opposite
direction, gets a confounding explanation from CONFOUNDERS; no new mechanism is written. Every
adopted reason is a hypothesis ("possible reason (hypothesis)"), never a conclusion.

The texts are short restatements of the library; references were checked against
Crossref (authors, year, DOI) before they were added.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import pandas as pd

REFERENCES = {
    "kao2009": {
        "cite": "Kao et al. 2009",
        "text": "Kao, Y.-F., Chen, T.-J., Chen, S.-K., Yeh, J.-W. Microstructure and mechanical property of as-cast, "
                "-homogenized, and -deformed AlxCoCrFeNi (0≤x≤2) high-entropy alloys. J. Alloys Compd. 488, 57–64 (2009).",
        "doi": "10.1016/j.jallcom.2009.08.090",
    },
    "guo2011": {
        "cite": "Guo et al. 2011",
        "text": "Guo, S., Ng, C., Lu, J., Liu, C. T. Effect of valence electron concentration on stability of fcc or bcc "
                "phase in high entropy alloys. J. Appl. Phys. 109, 103505 (2011).",
        "doi": "10.1063/1.3587228",
    },
    "senkov2011": {
        "cite": "Senkov et al. 2011",
        "text": "Senkov, O. N., Wilks, G. B., Scott, J. M., Miracle, D. B. Mechanical properties of Nb25Mo25Ta25W25 and "
                "V20Nb20Mo20Ta20W20 refractory high entropy alloys. Intermetallics 19, 698–706 (2011).",
        "doi": "10.1016/j.intermet.2011.01.004",
    },
    "li2016": {
        "cite": "Li et al. 2016",
        "text": "Li, Z., Pradeep, K. G., Deng, Y., Raabe, D., Tasan, C. C. Metastable high-entropy dual-phase alloys "
                "overcome the strength–ductility trade-off. Nature 534, 227–230 (2016).",
        "doi": "10.1038/nature17981",
    },
}

DIRECTION_WORDS = {"+": "increasing", "-": "decreasing"}
OPPOSITE = {"increasing": "decreasing", "decreasing": "increasing"}


@dataclass(frozen=True)
class Hypothesis:
    """One entry of the library. kind: "direction" (numeric column, expected sign of the effect
    on the prediction), "order" (categorical column, pairs (higher, lower) of levels) or "note"
    (applies whatever the direction: the library explains the column, not its sign)."""

    key: str
    task: str
    features: tuple[str, ...]
    kind: str
    en: str
    expect: str | None = None
    accept_nonmonotonic: bool = False
    order: tuple[tuple[str, str], ...] = ()
    refs: tuple[str, ...] = ()


_WORKED = (("POWDER", "CAST"), ("WROUGHT", "ANNEAL"))

LIBRARY: tuple[Hypothesis, ...] = (
    # ---------------------------------------------------------------- hv
    Hypothesis("hv-al", "hv", ("x_Al", "xcat_sp_metal"), "direction", expect="+", refs=("kao2009",),
               en="Al is a large atom that adds lattice distortion and, in AlxCoCrFeNi, shifts FCC to FCC+BCC/B2 to "
                  "the harder BCC/B2"),
    Hypothesis("hv-vec", "hv", ("d_vec",), "direction", expect="-", refs=("guo2011",),
               en="low VEC favours BCC and high VEC favours FCC (empirical bounds about 6.87 and 8), so VEC stands in "
                  "for the phase the model cannot see"),
    Hypothesis("hv-delta", "hv", ("d_delta",), "direction", expect="+",
               en="a larger atomic-size mismatch gives more solid-solution strengthening and, when very large, σ or "
                  "Laves phases"),
    Hypothesis("hv-dchi", "hv", ("d_dchi",), "direction", expect="+",
               en="a larger electronegativity difference favours ordered phases and intermetallics"),
    Hypothesis("hv-tm", "hv", ("d_tm",), "direction", expect="+",
               en="melting point reflects bond strength, and high-melting refractory systems such as Hf-Nb-Ta-Ti-Zr "
                  "are harder overall"),
    Hypothesis("hv-sigma", "hv", ("x_Mo", "x_Ti", "x_Cr"), "direction", expect="+",
               en="Mo, Ti and Cr promote hard, brittle σ, μ and Laves phases (e.g. σ in annealed CoCrFeNiMo)"),
    Hypothesis("hv-fcc", "hv", ("x_Ni", "x_Co", "x_Cu"), "direction", expect="-",
               en="Ni, Co and Cu stabilise FCC, and Cu tends to segregate into a soft Cu-rich phase"),
    Hypothesis("hv-processing", "hv", ("processing",), "order", order=_WORKED,
               en="cold work raises dislocation density, and powder routes give fine grains and oxide dispersions"),
    # ---------------------------------------------------------------- ys
    Hypothesis("ys-test-type", "ys", ("test_type",), "note",
               en="compression data are mostly refractory BCC alloys (brittle in tension), so test_type mainly carries "
                  "the alloy family, not the test method itself"),
    Hypothesis("ys-refractory", "ys", ("x_W", "x_Mo", "x_Ta", "x_Nb", "x_Hf", "x_Zr", "x_V"), "direction", expect="+",
               refs=("senkov2011",),
               en="refractory elements form BCC solid solutions with a high Peierls stress and strong solid-solution "
                  "strengthening"),
    Hypothesis("ys-al", "ys", ("x_Al",), "direction", expect="+", refs=("kao2009",),
               en="Al promotes BCC/B2 in 3d alloys and B2 ordering in refractory alloys"),
    Hypothesis("ys-fcc", "ys", ("x_Fe", "x_Ni", "x_Co", "x_Mn"), "direction", expect="-",
               en="Cantor-type FCC alloys have a low annealed yield strength (about 200–400 MPa)"),
    Hypothesis("ys-processing", "ys", ("processing",), "order", order=_WORKED,
               en="cold work, fine grains and precipitates raise the yield strength"),
    # Added in protocol 2.3 (audit.md, 2.3 item 2): the entry ys_ht had and ys lacked, noticed after the 2.2 results.
    Hypothesis("ys-temperature", "ys", ("d_homologous_t", "test_temperature"), "direction", expect="-",
               en="a higher homologous temperature helps thermally activated dislocation motion, and above about "
                  "0.5–0.6 Tm diffusion, recovery and grain-boundary sliding set in"),
    # ------------------------------------------------------------- uts_t
    Hypothesis("uts-mnco", "uts_t", ("x_Mn", "x_Co"), "direction", expect="+", refs=("li2016",),
               en="low stacking-fault energy allows twinning (TWIP) or transformation (TRIP) and more work hardening, "
                  "as in Fe50Mn30Co10Cr10"),
    Hypothesis("uts-alti", "uts_t", ("x_Al", "x_Ti"), "direction", expect="+",
               en="Al and Ti bring BCC/B2 second phases or L1₂ precipitates"),
    Hypothesis("uts-processing", "uts_t", ("processing",), "order", order=(("WROUGHT", "ANNEAL"),),
               en="cold-worked material has a high UTS and recrystallised material a lower one"),
    # ----------------------------------------------------------- elong_t
    Hypothesis("elong-vec", "elong_t", ("d_vec",), "direction", expect="+",
               en="FCC has many slip systems, whereas BCC/B2 and intermetallics tend to fracture early in tension"),
    Hypothesis("elong-al", "elong_t", ("x_Al",), "direction", expect="-", accept_nonmonotonic=True,
               en="past the FCC to BCC/B2 transition the elongation drops sharply (possibly as a step)"),
    Hypothesis("elong-strength", "elong_t", ("d_delta", "d_dchi"), "direction", expect="-",
               en="features that raise strength lower ductility (strength–ductility trade-off)"),
    Hypothesis("elong-processing", "elong_t", ("processing",), "order", order=(("ANNEAL", "WROUGHT"), ("ANNEAL", "CAST")),
               en="recrystallised material is ductile, while cold work, segregation and shrinkage porosity lower elongation"),
    # ------------------------------------------------------------- ys_ht
    Hypothesis("ysht-temperature", "ys_ht", ("d_homologous_t", "test_temperature"), "direction", expect="-",
               en="a higher homologous temperature helps thermally activated dislocation motion, and above about "
                  "0.5–0.6 Tm diffusion, recovery and grain-boundary sliding set in"),
    Hypothesis("ysht-tm", "ys_ht", ("d_tm", "xcat_tm_4d5d"), "direction", expect="+", refs=("senkov2011",),
               en="refractory systems melt higher, so the same test temperature is a lower homologous temperature "
                  "(NbMoTaW keeps about 400 MPa at 1600 °C)"),
    Hypothesis("ysht-base", "ys_ht", ("base_y",), "direction", expect="-",
               en="strength from fine grains or a high dislocation density is lost at temperature through recovery, "
                  "recrystallisation and grain-boundary sliding"),
    Hypothesis("ysht-processing", "ys_ht", ("processing",), "order", order=(("CAST", "WROUGHT"), ("CAST", "POWDER")),
               en="cold-worked and fine-grained states lose more strength at temperature"),
    # ------------------------------------------------------------- e_exp
    Hypothesis("eexp-group4", "e_exp", ("x_Ti", "x_Zr", "x_Hf"), "direction", expect="-",
               en="the group-4 elements are HCP as pure metals and have a low shear stability (small C′) in BCC "
                  "solid solutions, so the modulus falls below the rule of mixtures"),
    Hypothesis("eexp-nial", "e_exp", ("x_Al", "x_Ni"), "direction", expect="+",
               en="strong Ni–Al bonding and B2 ordering can push the modulus above the rule of mixtures (pure Al is "
                  "only about 70 GPa)"),
    Hypothesis("eexp-mncr", "e_exp", ("x_Mn", "x_Cr"), "note",
               en="the elemental moduli of Mn (complex α-Mn) and Cr (BCC) do not represent their state in the alloy"),
    Hypothesis("eexp-processing", "e_exp", ("processing",), "note",
               en="processing can bring texture (elastic anisotropy) and porosity from powder or additive routes"),
)

# A few words per library entry for the compact README table; the full texts
# above stay in the reports. Same keys as LIBRARY (checked by the tests).
SHORT = {
    "hv-al": "lattice distortion; FCC → BCC/B2",
    "hv-vec": "VEC stands in for FCC vs BCC",
    "hv-delta": "solid-solution strengthening; σ / Laves at large δ",
    "hv-dchi": "ordered phases and intermetallics",
    "hv-tm": "bond strength of refractory systems",
    "hv-sigma": "hard σ, μ and Laves phases",
    "hv-fcc": "FCC stabilisers; soft Cu-rich phase",
    "hv-processing": "cold work, fine grains, oxide dispersions",
    "ys-test-type": "marks the refractory BCC family, not the test method",
    "ys-refractory": "high Peierls stress of BCC solid solutions",
    "ys-al": "BCC/B2 formation and B2 ordering",
    "ys-fcc": "low annealed yield strength of Cantor-type FCC",
    "ys-processing": "cold work, fine grains, precipitates",
    "ys-temperature": "thermally activated glide; diffusion above about 0.5 Tm",
    "uts-mnco": "low stacking-fault energy: TWIP / TRIP hardening",
    "uts-alti": "BCC/B2 second phases, L1₂ precipitates",
    "uts-processing": "cold work vs recrystallisation",
    "elong-vec": "many FCC slip systems vs brittle BCC/B2",
    "elong-al": "FCC → BCC/B2 transition",
    "elong-strength": "strength–ductility trade-off",
    "elong-processing": "recrystallisation vs cold work and casting defects",
    "ysht-temperature": "thermally activated glide; diffusion above about 0.5 Tm",
    "ysht-tm": "higher Tm, so a lower homologous temperature",
    "ysht-base": "grain-size and dislocation strength lost to recovery",
    "ysht-processing": "cold-worked and fine-grained states soften more",
    "eexp-group4": "low shear stability (C′) with Ti, Zr, Hf",
    "eexp-nial": "Ni–Al bonding and B2 ordering",
    "eexp-mncr": "elemental Mn and Cr moduli are unrepresentative",
    "eexp-processing": "texture and porosity",
}

# The same short reasons, and the Japanese words below, are only for README-日本語.md.
SHORT_JA = {
    "hv-al": "格子ひずみ。FCC → BCC/B2",
    "hv-vec": "VEC が FCC と BCC の代わりになる",
    "hv-delta": "固溶強化。δ が大きいと σ・Laves",
    "hv-dchi": "規則相と金属間化合物",
    "hv-tm": "高融点系の結合の強さ",
    "hv-sigma": "硬い σ・μ・Laves 相",
    "hv-fcc": "FCC 安定化元素。軟らかい Cu リッチ相",
    "hv-processing": "冷間加工、細粒、酸化物分散",
    "ys-test-type": "試験方法ではなく高融点 BCC 系の目印",
    "ys-refractory": "BCC 固溶体の高い Peierls 応力",
    "ys-al": "BCC/B2 の形成と B2 規則化",
    "ys-fcc": "焼なまし Cantor 系 FCC の低い耐力",
    "ys-processing": "冷間加工、細粒、析出",
    "ys-temperature": "熱活性化によるすべり。約 0.5 Tm を超えると拡散",
    "uts-mnco": "低い積層欠陥エネルギー：TWIP / TRIP による加工硬化",
    "uts-alti": "BCC/B2 の第二相、L1₂ の析出",
    "uts-processing": "冷間加工と再結晶",
    "elong-vec": "FCC の多いすべり系と脆い BCC/B2",
    "elong-al": "FCC → BCC/B2 の転移",
    "elong-strength": "強度と延性のトレードオフ",
    "elong-processing": "再結晶と、冷間加工・鋳造欠陥",
    "ysht-temperature": "熱活性化によるすべり。約 0.5 Tm を超えると拡散",
    "ysht-tm": "融点が高く、相同温度が低い",
    "ysht-base": "結晶粒・転位による強度が回復で失われる",
    "ysht-processing": "冷間加工材・細粒材ほど軟化が大きい",
    "eexp-group4": "Ti・Zr・Hf でせん断安定性（C′）が低い",
    "eexp-nial": "Ni–Al の結合と B2 規則化",
    "eexp-mncr": "Mn・Cr の単体のヤング率は代表的でない",
    "eexp-processing": "集合組織と気孔",
}

TASK_NOTES = {
    "uts_t": "UTS depends on grain size, annealing temperature and time and precipitation state, none of which are "
             "inputs, which is why the model improves on the baseline by only {improvement}",
    "elong_t": "elongation is sensitive to defects and specimen geometry and differs between laboratories, one source "
               "of the large error",
    "e_exp": "with {n_records} records in {n_groups} groups (largest group {largest}) the ranking is unstable, and the "
             "measurement method (tensile slope, ultrasonic, nanoindentation), which is not in the data, can also "
             "end up in the residual",
}

CONFOUNDERS = {   # used instead of a mechanism; "{cols}" is one or more column labels
    "composition": "{cols}: more likely a marker of the alloy family or of the few laboratories that report it than "
                   "an effect of the column itself",
    "test_type": "{cols}: confounded with the alloy family (refractory alloys are mostly compression-tested)",
    "d_smix": "{cols}: more likely the number of components or the alloy family than strengthening by entropy",
    "other": "{cols}: no entry in the hypothesis library for this task, so no mechanism is proposed (correlated "
             "columns may share the importance)",
}
NOT_ADOPTED = {
    "non_monotonic": "{cols}: non-monotonic, so the library direction is not adopted",
    "flat": "{cols}: no effect along the column, so nothing is adopted",
    "not_checkable": "{cols}: the levels named by the library are not both present, so nothing is adopted",
}
CONTRARY_MARK = {"en": "opposite to the library", "ja": "仮説と逆向き"}

CLOSING = {
    "en": "All reasons are hypotheses, not conclusions; testing them would need phase or microstructure data, or "
          "experiments.",
    "ja": "いずれも考えられる理由（仮説）であり結論ではない。確かめるには相組成や組織のデータ、または実験が必要である。",
}
REASON_LABEL = "possible reason (hypothesis)"
STATUS_TEXT = {
    "matched": "agrees with the library", "contrary": "opposite to the library", "non_monotonic": "non-monotonic",
    "flat": "no effect", "not_checkable": "levels not comparable", "no_entry": "no library entry",
    "not_interpreted": "mean − SD ≤ 0",
}
DIRECTION_TEXT = {
    "increasing": {"en": "↑", "ja": "増加"}, "decreasing": {"en": "↓", "ja": "減少"},
    "non-monotonic": {"en": "non-monotonic", "ja": "非単調"}, "flat": {"en": "flat", "ja": "平坦"},
    "categorical": {"en": "by level", "ja": "水準ごと"},
}


def hypotheses_for(task_id: str, feature: str) -> list[Hypothesis]:
    return [h for h in LIBRARY if h.task == task_id and feature in h.features]


def _check(h: Hypothesis, direction: str | None, levels: Mapping[str, float]) -> str:
    if h.kind == "note":
        return "matched"
    if h.kind == "order":
        pairs = [(hi, lo) for hi, lo in h.order if hi in levels and lo in levels]
        if not pairs:
            return "not_checkable"
        return "matched" if all(levels[hi] > levels[lo] for hi, lo in pairs) else "contrary"
    expected = DIRECTION_WORDS[h.expect]
    if direction == expected:
        return "matched"
    if direction == "non-monotonic":
        return "matched" if h.accept_nonmonotonic else "non_monotonic"
    if direction == OPPOSITE[expected]:
        return "contrary"
    return "flat" if direction == "flat" else "non_monotonic"


def classify(task_id: str, feature: str, direction: str | None, levels: Mapping[str, float]) -> tuple[str, Hypothesis | None]:
    """Status of one interpreted column against the library and the hypothesis it refers to."""
    found = hypotheses_for(task_id, feature)
    if not found:
        return "no_entry", None
    results = [(_check(h, direction, levels), h) for h in found]
    for status, h in results:
        if status == "matched":
            return status, h
    return results[0]


def confounder(feature: str) -> str:
    if feature == "test_type":
        return "test_type"
    if feature == "d_smix":
        return "d_smix"
    if feature.startswith("x_") or feature.startswith("xcat_"):
        return "composition"
    return "other"


# --------------------------------------------------------- per-task reading


@dataclass
class Item:
    feature: str
    rank: int
    mean: float
    sd: float
    positive: bool
    direction: str | None
    status: str
    hypothesis: Hypothesis | None = None
    peak: float | None = None
    levels: dict = field(default_factory=dict)


def _levels(effects: pd.DataFrame | None, feature: str) -> dict[str, float]:
    if effects is None or effects.empty:
        return {}
    part = effects.loc[effects["feature"].eq(feature) & effects["method"].eq("level_pd")]
    return {str(level): float(e) for level, e in zip(part["level"], part["effect"], strict=True)}


def _peak(effects: pd.DataFrame | None, feature: str) -> float | None:
    if effects is None or effects.empty:
        return None
    part = effects.loc[effects["feature"].eq(feature) & effects["method"].eq("ale")]
    if part.empty:
        return None
    return float(part["x"].to_numpy(dtype=float)[int(part["effect"].to_numpy(dtype=float).argmax())])


def read_task(task_id: str, summary: Mapping, effects: pd.DataFrame | None) -> list[Item]:
    """The top columns (with an effect direction) and their status against the library.
    Columns with mean - SD <= 0 are kept with status 'not_interpreted'."""
    items = []
    for row in summary.get("top_features") or []:
        feature, direction = row["name"], row.get("direction")
        levels = _levels(effects, feature)
        if not row.get("positive"):
            status, h = "not_interpreted", None
        else:
            status, h = classify(task_id, feature, direction, levels)
        items.append(Item(feature, int(row["rank"]), float(row["mean"]), float(row["sd"] or 0.0), bool(row.get("positive")),
                          direction, status, h,
                          peak=_peak(effects, feature) if direction == "non-monotonic" else None, levels=levels))
    return items


def _upper_first(text: str) -> str:
    return text[:1].upper() + text[1:]


def _fmt(value: float) -> str:
    a = abs(value)
    return f"{value:.0f}" if a >= 100 else f"{value:.1f}" if a >= 10 else f"{value:.2f}" if a >= 1 else f"{value:.2g}"


def _join(parts: Sequence[str]) -> str:
    parts = list(parts)
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _family_part(summary: Mapping, unit: str, labels: Mapping[str, Mapping[str, str]]) -> str:
    rows = sorted(summary.get("families") or [], key=lambda r: -r["mean"])
    positive = [r for r in rows if r.get("positive")]
    rest = [labels[r["name"]]["en"] for r in rows if not r.get("positive")]
    values = [f"{labels[r['name']]['en']} (+{_fmt(r['mean'])} ± {_fmt(r['sd'])} {unit})" for r in positive]
    if not positive:
        return "No family of columns clears mean − SD > 0 when shuffled, so nothing is interpreted."
    text = "Shuffling a whole family raises the fold MAE for " + _join(values)
    if rest:
        text += f"; for {_join(rest)} the increase stays within one SD of zero"
    return text + "."


def _feature_label(item: Item, lang: str, *, short: bool = False) -> str:
    if item.direction == "categorical":
        order = " > ".join(sorted(item.levels, key=lambda k: -item.levels[k]))
        word = order
    elif item.direction == "non-monotonic" and short:
        word = (f"highest near {_fmt(item.peak)}" if lang == "en" else f"{_fmt(item.peak)} 付近で最大") \
            if item.peak is not None else ""
    else:
        word = DIRECTION_TEXT.get(item.direction or "", {}).get(lang, item.direction or "?")
        if item.direction == "non-monotonic" and item.peak is not None:
            word += f", highest near {_fmt(item.peak)}" if lang == "en" else f"、{_fmt(item.peak)} 付近で最大"
    if item.status == "contrary":
        word = f"{word}, {CONTRARY_MARK[lang]}" if lang == "en" else f"{word}、{CONTRARY_MARK[lang]}"
    if not word:
        return f"`{item.feature}`"
    return f"`{item.feature}` ({word})" if lang == "en" else f"`{item.feature}`（{word}）"


def _cites(hs: Iterable[Hypothesis]) -> str:
    keys = list(dict.fromkeys(k for h in hs for k in h.refs))
    return "; ".join(REFERENCES[k]["cite"] for k in keys)


def _unadopted_clauses(items: Sequence[Item]) -> list[str]:
    """One clause per reason group for the interpreted columns that adopt no hypothesis."""
    groups: dict[tuple[str, str], list[Item]] = {}
    for i in items:
        key = ("confounder", confounder(i.feature)) if i.status in ("contrary", "no_entry") else ("not_adopted", i.status)
        groups.setdefault(key, []).append(i)
    clauses = []
    for (kind, name), members in groups.items():
        cols = _join([_feature_label(i, "en", short=(name == "non_monotonic")) for i in members])
        template = CONFOUNDERS[name] if kind == "confounder" else NOT_ADOPTED[name]
        clauses.append(template.format(cols=cols))
    return clauses


def interpret(task_id: str, unit: str, summary: Mapping, effects: pd.DataFrame | None, labels: Mapping,
              *, context: Mapping | None = None, max_matched: int | None = None,
              max_others: int | None = None) -> list[str]:
    """Two or three sentences for one task: (1) the families, (2) the top columns whose direction
    agrees with the library, with their hypotheses (and task-level data checks), (3) the other
    interpreted columns with a confounding explanation or the reason no hypothesis is adopted, and
    the task's caveat. Only columns with mean - SD > 0 are interpreted."""
    context = dict(context or {})
    items = read_task(task_id, summary, effects)
    interpreted = [i for i in items if i.positive]
    matched = [i for i in interpreted if i.status == "matched"]
    shown = matched if max_matched is None else matched[:max_matched]
    others = [i for i in interpreted if i.status != "matched"]
    others = others if max_others is None else others[:max_others]
    support, caveats = _task_notes(task_id, items, context)
    sentences = [_family_part(summary, unit, labels)]
    second = []
    if shown:
        hs = list(dict.fromkeys(i.hypothesis for i in shown))
        reasons = "; ".join(h.en for h in hs)
        cites = _cites(hs)
        cols = _join([_feature_label(i, "en") for i in shown])
        verb = "matches" if len(shown) == 1 else "match"
        second.append(f"Of the top single columns, {cols} {verb} the hypothesis library — "
                      f"{REASON_LABEL}: {reasons}" + (f" ({cites})" if cites else ""))
    elif interpreted:
        second.append("No top single column with mean − SD > 0 matches the hypothesis library")
    else:
        second.append("No top single column clears mean − SD > 0, so no single column is interpreted")
    second += support
    sentences.append(_upper_first("; ".join(second)) + ".")
    third = _unadopted_clauses(others) + caveats
    if third:
        sentences.append(_upper_first("; ".join(third)) + ".")
    return sentences


def _task_notes(task_id: str, items: Sequence[Item], context: Mapping) -> tuple[list[str], list[str]]:
    """(support, caveats): data checks that back a library hypothesis, and the task's caveat."""
    support, caveats = [], []
    if task_id == "e_exp":
        gap = context.get("base_gap") or {}
        hf = context.get("group4_gap")
        if gap.get("mean_diff") is not None and gap["mean_diff"] < 0:
            extra = (f", {hf['system_key']} family {hf['mean_diff']:+.1f} GPa over {hf['n_records']} records"
                     if hf else "")
            support.append(
                f"on the development records the measured modulus lies below the rule of mixtures on average "
                f"({gap['mean_diff']:+.1f} GPa, {100 * gap['share_below_base']:.0f}% of records below{extra}) — "
                f"{REASON_LABEL}: the atom-fraction-weighted (Voigt-type) rule overestimates the modulus")
    if task_id == "elong_t":
        tradeoff = {"x_Al": "decreasing", "d_vec": "increasing", "d_delta": "decreasing", "d_dchi": "decreasing"}
        seen = [i for i in items if i.positive and i.feature in tradeoff]
        if len(seen) >= 2 and all(i.direction == tradeoff[i.feature] for i in seen):
            cols = _join([f"`{i.feature}`" for i in seen])
            support.append(f"the directions of {cols} are what the strength–ductility trade-off predicts, so the "
                           "model appears to have learned it")
    note = TASK_NOTES.get(task_id)
    if note is not None:
        try:
            caveats.append(note.format(**context))
        except KeyError:
            pass
    return support, caveats


# Why the column ranked first adopts no hypothesis, as a short note in the README table (`_top_label`).
# The sentence templates of the reports for the same reasons are NOT_ADOPTED above.
TOP_NOTE = {
    "non_monotonic": {"en": "non-monotonic; library direction not adopted", "ja": "非単調。仮説の向きは採らない"},
    "contrary": {"en": "opposite to the library; not adopted", "ja": "仮説と逆向き。採らない"},
    "no_entry": {"en": "no library entry", "ja": "仮説なし"},
    "flat": {"en": "flat", "ja": "平坦"},
    "not_checkable": {"en": "levels not comparable", "ja": "水準を比べられない"},
}


def _top_label(item: Item, lang: str) -> str:
    """'`d_vec` (peak near 6.26, non-monotonic; library direction not adopted)': the top column when its
    direction is not one the library expects."""
    if item.direction == "non-monotonic" and item.peak is not None:
        word = f"peak near {_fmt(item.peak)}" if lang == "en" else f"{_fmt(item.peak)} 付近で最大"
    elif item.direction == "categorical":
        word = " > ".join(sorted(item.levels, key=lambda k: -item.levels[k]))
    else:
        word = DIRECTION_TEXT.get(item.direction or "", {}).get(lang, item.direction or "?")
    note = TOP_NOTE.get(item.status, {}).get(lang, item.status)
    return f"`{item.feature}` ({word}, {note})" if lang == "en" else f"`{item.feature}`（{word}、{note}）"


def readme_cells(task_id: str, summary: Mapping, effects: pd.DataFrame | None, labels: Mapping,
                 max_matched: int = 3, lang: str = "en") -> tuple[str, str]:
    """Two cells of the compact README table for one task: the column families with mean - SD > 0,
    largest first, and the top columns with their effect: the column ranked first always (with why its
    direction is not adopted when it does not match the library), then the top columns whose direction
    agrees with the library, each with its short reason and citation. Interpretation rules are those of
    `interpret`."""
    families = sorted((r for r in summary.get("families") or [] if r.get("positive")), key=lambda r: -r["mean"])
    family_text = " > ".join(labels[r["name"]][lang] for r in families) or (
        "mean − SD > 0 の族なし" if lang == "ja" else "none clears mean − SD > 0")
    items = [i for i in read_task(task_id, summary, effects) if i.positive]
    lead = items[0] if items and items[0].status != "matched" else None
    matched = [i for i in items if i.status == "matched"][:max_matched]
    by_hypothesis: dict[str, list[Item]] = {}
    for i in matched:                                   # columns sharing one hypothesis share one reason
        by_hypothesis.setdefault(i.hypothesis.key, []).append(i)
    short, colon, sep = (SHORT_JA, "：", "；") if lang == "ja" else (SHORT, ": ", "; ")
    parts = [] if lead is None else [_top_label(lead, lang)]
    for members in by_hypothesis.values():
        h = members[0].hypothesis
        cites = _cites([h])
        parts.append(("、" if lang == "ja" else ", ").join(_feature_label(i, lang) for i in members) + f"{colon}{short[h.key]}"
                     + ((f"（{cites}）" if lang == "ja" else f" ({cites})") if cites else ""))
    return family_text, sep.join(parts) or ("上位の列にはない" if lang == "ja" else "none of the top columns")


def cited_keys(task_id: str, summary: Mapping, effects: pd.DataFrame | None, max_matched: int | None = None) -> list[str]:
    """Reference keys cited by `interpret` for one task (the adopted hypotheses only)."""
    matched = [i for i in read_task(task_id, summary, effects) if i.positive and i.status == "matched"]
    shown = matched if max_matched is None else matched[:max_matched]
    return list(dict.fromkeys(k for i in shown for k in i.hypothesis.refs))


def reference_lines(keys: Iterable[str]) -> list[str]:
    """Full references (with DOI links) for the given keys, in first-cited order."""
    return [f"{REFERENCES[k]['text']} https://doi.org/{REFERENCES[k]['doi']}" for k in dict.fromkeys(keys)]
