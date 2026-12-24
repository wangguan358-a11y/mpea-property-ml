"""reports/08_joint.md, the Joint evaluation section of reports/summary.md and the README joint_limitation
block (joint evaluation of two properties; descriptive only, spec_version 2.2).

Everything is read from runs/joint/joint.json and joint_pairs.csv (written by `python -m mpeaml.joint`);
nothing here computes a new metric. The wording of the README block (LINK_TEXTS and the sentence in
readme_joint_limitation) and the limitations were fixed here, in English and Japanese, before the first
production run of the step; the Japanese sentence was reworded on 2026-12-24 to read more easily, with the
same content (docs/audit.md). The rules are in docs/design_decisions.md (Joint evaluation (descriptive)).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ..joint import PAIRS_FILE, SIDES
from .text import bullets, dec, figure_links, L, md_table, MISSING, missing, num, share
from .results import Results
from .header import header, section

JOINT_SECTION = "Joint evaluation (descriptive)"
JOINT_FIGURE_DIR = "08_joint"
README_PAIR = "yield_elongation"            # the pair of {n}, {link}, {rho}, {product}, {observed}
ORDERED_PAIR = "yield_tensile"              # the pair of {v}, {m}
# {link} by the interval of rho_residual: (Japanese, English)
LINK_TEXTS = {
    "opposite": ("は逆向きに連動する", "move in opposite directions"),
    "together": ("は同じ向きに連動する", "move together"),
    "none": ("にはっきりした連動は見られない", "show no clear link"),
}
TABLE1_COLUMNS = (("pair", "pair"), ("side", "side"), ("n", "records / compositions"), ("rho_actual", "ρ measured"),
                  ("rho_predicted", "ρ predicted"), ("rho_residual", "ρ residual (95% interval)"),
                  ("violations", "predicted first > second (measured)"))
TABLE2_COLUMNS = (("pair", "pair"), ("side", "side"), ("limits", "limits (medians)"),
                  ("observed", "both reached: measured"), ("product", "product (difference, pp)"),
                  ("paired", "paired (difference, pp)"), ("brier", "Brier product / paired"),
                  ("rank", "rank agreement"))
CHANGE_COLUMNS = (("date", "date"), ("change", "change"), ("reason", "reason"), ("seen_results", "seen results"))
READING_GUIDE = (
    "`share_product` away from the measured share while `share_paired` is closer: the errors of the two "
    "properties are linked. To give the chance that both reach a level, use the paired calculation.",
    "`rank_agreement` close to 1: the order in which alloys would be tried does not change, so the separate "
    "models can still be used for ranking.",
    "When `share_paired` is still off, read it only as closer than the product, not as an accurate probability.",
    "Where the predicted yield strength is above the predicted tensile strength, use neither prediction of that "
    "record.",
)
LIMITATIONS = (
    "The rules were written after a trial run on the development side had been seen; descriptive only, with no "
    "pass or fail.",
    "The `uts_t` and `elong_t` models are weak in themselves (CV R² 0.18 and 0.16), so most of the link stays in "
    "the errors.",
    "The three tensile properties of a pair come from the same test. Unrecorded heat treatment and grain size "
    "probably move them together, and the present inputs cannot separate that.",
    "The limits are medians; with real specification values the shares would change.",
    "The residual pool comes from the main-fold development OOF predictions (each model trained on 4/5 of the "
    "development groups), while the test predictions come from the final model fitted on every development "
    "record; test errors are generally smaller than CV errors, so part of any test-side difference comes from "
    "this.",
)


# --------------------------------------------------------------- inputs


def joint_state(results: Results) -> str:
    """no_result / stale / current."""
    joint = results.joint
    if joint is None or joint.record is None:
        return "no_result"
    return "stale" if joint.stale else "current"


def link_key(ci: Sequence[float] | None) -> str | None:
    """'opposite' when the interval of rho_residual is below 0, 'together' when above 0, 'none' when it holds
    0; None without an interval."""
    if not ci:
        return None
    return "opposite" if ci[1] < 0 else "together" if ci[0] > 0 else "none"


def link_text(ci: Sequence[float] | None) -> str:
    key = link_key(ci)
    return MISSING if key is None else L(*LINK_TEXTS[key])


def pp(value) -> str:
    """A share difference in percentage points: 0.119 -> '+11.9'."""
    return MISSING if missing(value) else f"{100 * float(value):+.1f}"


def pp_interval(ci: Sequence[float] | None) -> str:
    return MISSING if not ci else f"[{pp(ci[0])}, {pp(ci[1])}]"


def rho_interval(ci: Sequence[float] | None) -> str:
    return MISSING if not ci else f"[{dec(ci[0])}, {dec(ci[1])}]"


def side_of(results: Results, pair: str, side: str = "development") -> dict | None:
    """The metrics of one side of an evaluated pair of the current record; None when the pair was skipped or
    the side has counts only."""
    entry = results.joint.pair(pair) if results.joint is not None else None
    m = (entry or {}).get("sides", {}).get(side)
    return None if not m or m.get("counts_only") else m


def joint_figure_inputs(results: Results) -> list[dict] | None:
    """Panels of plots.fig_joint_residuals (one per evaluated pair); None without a current result."""
    if joint_state(results) != "current":
        return None
    table = results.joint.pairs()
    panels = []
    for name, entry in results.joint.record["pairs"].items():
        if entry.get("skipped") or table is None:
            continue
        panels.append({"pair": name, "tasks": entry["tasks"], "units": entry["units"],
                       "rows": table.loc[table["pair"].eq(name)]})
    return panels


# ------------------------------------------------------------------ README


def readme_joint_limitation(results: Results) -> str | None:
    """The 'One model per property' limitation in the current README language, from the development side of
    yield_elongation ({n}, {link}, {rho}, {product}, {observed}) and yield_tensile ({v}, {m}). None when
    there is no current joint result with both, and the block is then left as it is."""
    a, b = side_of(results, README_PAIR), side_of(results, ORDERED_PAIR)
    if a is None or b is None or "n_order_violations" not in b:
        return None
    n, rho, link = a["n_groups"], dec(a["rho_residual"]), link_text(a.get("rho_residual_ci"))
    product, observed = share(a["share_product"]), share(a["share_observed"])
    v, m = b["n_order_violations"], b["n_records"]
    return L(
        f"- **特性ごとに別のモデル：** 予測は特性ごとに別々のモデルで出しており、特性どうしの関係は考慮していない。耐力と伸びの予測誤差{link}"
        f"（開発データの {n} 組成で Spearman ρ {rho}）。2 つの予測を独立とみなし、それぞれが中央値以上になる確率を掛け合わせると "
        f"{product} になるが、実際に両方が中央値以上だったのは {observed} だった。また、耐力の予測値が引張強さの予測値を上回る"
        f"（物理的にありえない）ケースが、{m} レコード中 {v} 件あった（[reports/08_joint.md](reports/08_joint.md)、英語）。",
        f"- **One model per property:** the predictions for one alloy are made separately. On {n} development "
        f"compositions the errors of yield strength and elongation {link} (Spearman ρ {rho}): multiplying the two "
        f"probabilities puts the chance of both reaching their medians at {product}; {observed} did. In {v} of {m} "
        "pairs the predicted yield strength is above the predicted tensile strength, which is physically impossible "
        "([reports/08_joint.md](reports/08_joint.md)).")


# ------------------------------------------------------------ summary.md


def summary_joint_lines(results: Results) -> list[str]:
    """1-3 lines for reports/summary.md (English)."""
    state = joint_state(results)
    if state == "no_result":
        return ["No result yet: run `python -m mpeaml.joint`."]
    if state == "stale":
        return [f"No current result ({'; '.join(results.joint.stale)}): run `python -m mpeaml.joint`."]
    lines = []
    for name, entry in results.joint.record["pairs"].items():
        if entry.get("skipped"):
            lines.append(f"`{name}` skipped: {entry['skipped']}.")
            continue
        m = side_of(results, name)
        if m is None:
            d = entry["sides"]["development"]
            lines.append(f"`{name}`: {d['n_records']} paired development records, {d['n_groups']} compositions "
                         "(counts only).")
            continue
        text = (f"`{name}` ({' & '.join(entry['tasks'])}), {m['n_groups']} development compositions: residual ρ "
                f"{dec(m['rho_residual'])} {rho_interval(m.get('rho_residual_ci'))}; both reached the medians "
                f"{share(m['share_observed'])}, product {share(m['share_product'])}, paired "
                f"{share(m['share_paired'])}; rank agreement {dec(m['rank_agreement'])}")
        if "n_order_violations" in m:
            text += f"; predicted {entry['tasks'][0]} > {entry['tasks'][1]} in {m['n_order_violations']} of {m['n_records']}"
        lines.append(text + ".")
    lines.append("Descriptive only; nothing here selects or changes a model. Details: `reports/08_joint.md`.")
    return lines


def summary_joint_section(results: Results) -> list[str]:
    """The '## Joint evaluation (descriptive)' section of reports/summary.md (also written on its own by
    `report --joint-only`)."""
    lines = [bullets(summary_joint_lines(results)), ""]
    record = (results.joint.record if results.joint is not None else None) if joint_state(results) == "current" else None
    if record is not None:
        lines += [f"_This section: joint run `{record['run_id']}` from evaluate run `{record['evaluate_run_id']}` (code "
                  f"`{(record.get('code_commit') or 'unrecorded')[:12]}`), created {record['created_at']}._", ""]
    return section(JOINT_SECTION, lines)


# ----------------------------------------------------------- 08_joint.md


def _rows(record: Mapping) -> list[tuple[str, dict, str, dict]]:
    out = []
    for name, entry in record["pairs"].items():
        if entry.get("skipped"):
            continue
        for side in SIDES:
            out.append((name, entry, side, entry["sides"][side]))
    return out


def table1_rows(record: Mapping) -> list[dict]:
    rows = []
    for name, entry, side, m in _rows(record):
        row = {"pair": f"`{name}`", "side": side, "n": f"{m['n_records']} / {m['n_groups']}"}
        if m.get("counts_only"):
            row.update({k: MISSING for k in ("rho_actual", "rho_predicted", "rho_residual", "violations")})
        else:
            row.update({"rho_actual": dec(m["rho_actual"]), "rho_predicted": dec(m["rho_predicted"]),
                        "rho_residual": f"{dec(m['rho_residual'])} {rho_interval(m.get('rho_residual_ci'))}",
                        "violations": (f"{m['n_order_violations']} ({m['n_order_violations_actual']})"
                                       if "n_order_violations" in m else MISSING)})
        rows.append(row)
    return rows


def table2_rows(record: Mapping) -> list[dict]:
    rows = []
    for name, entry, side, m in _rows(record):
        units = entry["units"]
        limits = " / ".join(f"{num(v)} {u}" for v, u in zip(entry["limits"], units, strict=True))
        row = {"pair": f"`{name}`", "side": side, "limits": limits}
        if m.get("counts_only"):
            row.update({k: MISSING for k in ("observed", "product", "paired", "brier", "rank")})
        else:
            row.update({
                "observed": share(m["share_observed"]),
                "product": f"{share(m['share_product'])} ({pp(m['diff_product'])} {pp_interval(m.get('diff_product_ci'))})",
                "paired": f"{share(m['share_paired'])} ({pp(m['diff_paired'])} {pp_interval(m.get('diff_paired_ci'))})",
                "brier": f"{dec(m['brier_product'], 3)} / {dec(m['brier_paired'], 3)}",
                "rank": dec(m["rank_agreement"]),
            })
        rows.append(row)
    return rows


def conclusions_joint(record: Mapping) -> list[str]:
    """3-5 conclusions, every number from joint.json."""
    out = []
    dev = [(name, entry, m) for name, entry, side, m in _rows(record) if side == "development" and not m.get("counts_only")]
    for name, entry, m in dev:
        key = link_key(m.get("rho_residual_ci"))
        words = MISSING if key is None else LINK_TEXTS[key][1]
        out.append(f"`{name}`: on {m['n_groups']} development compositions the errors of `{entry['tasks'][0]}` and "
                   f"`{entry['tasks'][1]}` {words} (residual ρ {dec(m['rho_residual'])}, 95% interval "
                   f"{rho_interval(m.get('rho_residual_ci'))}). Multiplying the two probabilities gives "
                   f"{share(m['share_product'])} for both reaching the medians ({pp(m['diff_product'])} pp against "
                   f"the measured {share(m['share_observed'])}); the paired calculation gives "
                   f"{share(m['share_paired'])} ({pp(m['diff_paired'])} pp).")
    if dev:
        out.append("Rank agreement of the two calculations: "
                   + "; ".join(f"`{name}` {dec(m['rank_agreement'])}" for name, _, m in dev) + ".")
    for name, entry, m in dev:
        if "n_order_violations" in m:
            out.append(f"`{name}`: in {m['n_order_violations']} of {m['n_records']} paired development records the "
                       f"predicted `{entry['tasks'][0]}` is above the predicted `{entry['tasks'][1]}`, which is "
                       f"physically impossible (measured: {m['n_order_violations_actual']}).")
    short = [f"`{name}` {side} ({m['n_groups']} compositions)" for name, entry, side, m in _rows(record)
             if m.get("counts_only")]
    if short:
        out.append(f"Counts only, fewer than {record['settings']['min_groups']} compositions: {', '.join(short)}.")
    if not out:
        out.append("No pair was evaluated.")
    return out


def joint_report(results: Results, figures: Mapping[str, Sequence[str]], created_at: str,
                 report_commit: str | None) -> str:
    """reports/08_joint.md."""
    lines = header(results, "Joint evaluation (descriptive)", "joint", created_at, report_commit)
    cfg = results.cfg["joint"]
    pairs = ", ".join(f"`{name}` ({' & '.join(p['tasks'])}{', ordered' if p['ordered'] else ''})"
                      for name, p in cfg["pairs"].items())
    lines += [f"- Rules: [design_decisions.md](../docs/design_decisions.md#joint-evaluation-descriptive)",
              f"- Pairs: {pairs}",
              f"- Settings: limits = medians of the paired development records; min_groups {cfg['min_groups']}; "
              f"bootstrap {cfg['bootstrap']['n']} resamples of compositions, seed {cfg['bootstrap']['seed']}, level "
              f"{cfg['bootstrap']['level']:g}", ""]
    lines += ["Every property has its own model. This report reads the saved predictions of two properties for the "
              "same records together and measures what the separate models miss; it fits no model, and nothing "
              "here selects or changes a result.", ""]
    state = joint_state(results)
    if state != "current":
        why = "no `runs/joint/joint.json`" if state == "no_result" else "; ".join(results.joint.stale)
        lines += section("Status", [f"No current result ({why}): run `python -m mpeaml.joint`."])
        lines += section("Limitations", bullets(LIMITATIONS))
        return "\n".join(lines)
    record = results.joint.record
    lines += [f"_Read from evaluate run `{record['evaluate_run_id']}` (`runs/all_targets/predictions.csv`, sha256 "
              f"`{record['predictions_sha256'][:16]}`); joint run `{record['run_id']}`._", ""]
    skipped = [f"`{name}`: {entry['skipped']}" for name, entry in record["pairs"].items() if entry.get("skipped")]
    if skipped:
        lines += section("Skipped pairs", bullets(skipped))
    lines += section("Table 1 Counts and rank correlations", [
        md_table(table1_rows(record), TABLE1_COLUMNS), "",
        ("_Pairs: the same record predicted in both tasks with the same source (both development OOF, or both "
         "test). ρ: Spearman. Interval: bootstrap percentile over compositions. The last column only for ordered "
         "pairs._"),
    ])
    lines += section("Table 2 Both properties at or above their medians", [
        md_table(table2_rows(record), TABLE2_COLUMNS), "",
        ("_Product: the two single-property chances multiplied (errors treated as independent). Paired: the share "
         "of development residual pairs, other compositions only, that reach both limits at once. Differences in "
         "percentage points against the measured share, with 95% intervals. Brier: mean squared difference "
         "between the probability and the measured 0 or 1 (smaller is better). Rank agreement: Spearman ρ of "
         "the two probabilities._"),
    ])
    lines += section("Figure", figure_links(figures, (
        ("joint_residuals", "Residual pairs (filled: development OOF; hollow: test)"),)))
    lines += section("Conclusions", bullets(conclusions_joint(record)))
    changes = [{"date": c["date"], "change": c["change"], "reason": c["reason"],
                "seen_results": "yes" if c["seen_results"] else "no"} for c in record.get("change_log", [])]
    lines += section("Changes after the first production run (`joint.change_log`)",
                     [md_table(changes, CHANGE_COLUMNS) if changes else "None."])
    lines += section("How to read", bullets(READING_GUIDE))
    lines += section("Limitations", bullets(LIMITATIONS))
    lines += [f"_Per-record rows: `runs/joint/{PAIRS_FILE}` (not committed)._", ""]
    return "\n".join(lines)

