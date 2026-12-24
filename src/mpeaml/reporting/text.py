"""Shared text helpers: the README language switch, display names, and number and Markdown formatting."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
import pandas as pd



README_START = "<!-- results:start -->"
README_END = "<!-- results:end -->"
# Blocks of the READMEs written only by `report --update-readme`, in document order.
README_BLOCKS = ("results", "bo_finding", "external_finding", "figures", "literature", "limitations",
                 "external_limitation", "joint_limitation")
# The README in each language (ROOT-relative); README.md is the one GitHub shows.
README_FILES = {"en": "README.md", "ja": "README-日本語.md"}
REPORT_STEMS = ("01_data", "02_model_selection", "03_evaluation", "04_prediction", "05_bo", "06_posthoc", "07_external",
                "08_joint", "summary")
_LANG: ContextVar[str] = ContextVar("readme_language", default="en")


@contextmanager
def readme_language(lang: str):
    """Write the README blocks in `lang` ("en" or "ja") inside the block."""
    if lang not in README_FILES:
        raise ValueError(f"unknown README language {lang!r}; expected one of {sorted(README_FILES)}")
    token = _LANG.set(lang)
    try:
        yield
    finally:
        _LANG.reset(token)


def current_language() -> str:
    return _LANG.get()


def L(ja: str, en: str) -> str:  # noqa: N802 (short on purpose: it wraps every README text)
    """The text of the current README language."""
    return ja if _LANG.get() == "ja" else en


def tx(value) -> str:
    """A constant that is plain text or a (ja, en) pair, in the current README language."""
    return L(*value) if isinstance(value, tuple) else value


def report_file(stem: str) -> str:
    """'01_data' -> '01_data.md'."""
    return f"{stem}.md"


REPORT_FILES = tuple(report_file(stem) for stem in REPORT_STEMS)
README_REPORT = {stem: f"reports/{report_file(stem)}" for stem in REPORT_STEMS}   # ROOT-relative links
EXAMPLE_PREDICTIONS = "example_predictions.csv"
PRODUCTION_CONFIG = "default"
MISSING = "—"
COVERAGE_ABBR = {"In-domain": "In", "Partial extrapolation": "Partial", "Strong extrapolation": "Strong"}
MODEL_NAMES = {"LightGBM_tuned": "LightGBM（チューニングあり）", "LightGBM": "LightGBM（チューニングなし）",
               "ExtraTrees": "Extra Trees", "LinearRegression": "LinearRegression", "Mean": "平均値対照",
               "Base": "基準値対照"}
MODEL_NAMES_EN = {"LightGBM_tuned": "LightGBM tuned", "LightGBM": "LightGBM untuned", "ExtraTrees": "Extra Trees",
                  "Mean": "Mean control", "Base": "Base control"}
# Display names for the README and figures. Identifiers (mode names, task ids, keys) are unchanged.
PROPERTY_NAMES = {   # README: (Japanese, English); other tasks show their id
    "hv": ("ビッカース硬さ", "Vickers hardness"),
    "ys": ("耐力", "Yield strength"),
    "uts_t": ("引張強さ", "Tensile strength"),
    "elong_t": ("伸び", "Elongation"),
    "ys_ht": ("高温耐力", "High-temperature yield strength"),
    "e_exp": ("ヤング率", "Young's modulus"),
}
BASE_REFERENCE_EN = {"physics_rom_e": "physics baseline", "reference_rt": "room-temperature value"}
BASE_REFERENCE_LONG_EN = {"physics_rom_e": "the rule-of-mixtures modulus",
                          "reference_rt": "the room-temperature yield strength of the same alloy state"}
MODE_TEXT_EN = {"direct": "direct", "delta": "residual on {ref}", "ratio": "ratio to {ref}"}
FAMILY_TEXT = {
    "x": {"en": "element fractions", "ja": "元素の分率 x_*"},
    "xcat": {"en": "category fractions", "ja": "カテゴリの分率 xcat_*"},
    "d": {"en": "descriptors", "ja": "記述子 d_*"},
    "processing": {"en": "processing", "ja": "製造プロセス"},
    "test_conditions": {"en": "test conditions", "ja": "試験条件"},
    "base_y": {"en": "the reference value base_y", "ja": "基準値 base_y"},
}
STATUS_TEXT = {
    "model_selected": "model selected",
    "model_not_better_than_floor": "not better than the floor",
    "control_selected": "control selected",
}


def missing(value) -> bool:
    if value is None or value is pd.NA:
        return True
    try:
        return bool(isinstance(value, (float, np.floating)) and math.isnan(value))
    except TypeError:
        return False


def num(value) -> str:
    """A number with precision by size (no thousands separators)."""
    if missing(value):
        return MISSING
    v = float(value)
    a = abs(v)
    if a >= 100:
        return f"{v:.0f}"
    if a >= 10:
        return f"{v:.1f}"
    if a >= 1:
        return f"{v:.2f}"
    return "0" if v == 0 else f"{v:.3g}"


def pct(value) -> str:
    return MISSING if missing(value) else f"{float(value):+.1f}%"


def share(value) -> str:
    return MISSING if missing(value) else f"{100 * float(value):.1f}%"


def dec(value, digits: int = 2) -> str:
    return MISSING if missing(value) else f"{float(value):.{digits}f}"


def integer(value) -> str:
    return MISSING if missing(value) else str(int(value))


def pm(mean, sd) -> str:
    return f"{num(mean)} ± {num(sd)}"


def code(value) -> str:
    return MISSING if missing(value) else f"`{value}`"


def formula_text(formula) -> str:
    """A dataset formula as prose writes it: 'Al1 Co1 Cr1 Ni1' -> 'Al1Co1Cr1Ni1'."""
    return MISSING if missing(formula) else "".join(str(formula).split())


def counted(n, noun: str, plural: str | None = None) -> str:
    """'1 record', '3 records'; `plural` for an irregular noun. A missing count shows as MISSING."""
    if missing(n):
        return f"{MISSING} {plural or noun + 's'}"
    return f"{int(n)} {noun if int(n) == 1 else (plural or noun + 's')}"


def joined(values: Iterable, empty: str | None = None) -> str:
    """Values joined with the list separator of the report language; `empty` (default 'none'
    in that language) when there are none."""
    values = [str(v) for v in values]
    if not values:
        return "none" if empty is None else empty
    return ", ".join(values)


def md_table(rows: Sequence[Mapping], columns: Sequence[tuple[str, object]]) -> str:
    """Markdown table of `rows` with (key, header) columns, the header plain text or a (ja, en)
    pair; '|' in cells is escaped."""
    if not rows:
        return "_(none)_"
    head = "| " + " | ".join(tx(h) for _, h in columns) + " |"
    rule = "|" + "|".join("---" for _ in columns) + "|"
    body = ["| " + " | ".join(str(r.get(k, MISSING)).replace("|", "\\|").replace("\n", " ") for k, _ in columns) + " |"
            for r in rows]
    return "\n".join([head, rule, *body])


def scheme_text(scheme_id: str | None, english: bool = False) -> str:
    """'LightGBM tuned (delta, original)' from a scheme id 'label|mode|version' (Japanese names
    while the Japanese README is written, unless `english`)."""
    if not scheme_id:
        return MISSING
    label, mode, version = scheme_id.split("|")
    names = MODEL_NAMES_EN if english or current_language() == "en" else MODEL_NAMES
    name = names.get(label, label)
    return name if mode == "none" else f"{name} ({mode}, {version})"


def bullets(lines: Iterable[str]) -> str:
    return "\n".join(f"- {line}" for line in lines)


def figure_links(figures: Mapping[str, Sequence[str]], keys: Sequence[tuple[str, str]]) -> list[str]:
    """Markdown image links (paths relative to reports/) for the figure keys that were written."""
    out = []
    for key, caption in keys:
        for i, rel in enumerate(figures.get(key, []), 1):
            pages = len(figures[key])
            suffix = f" ({i}/{pages})" if pages > 1 else ""
            out += [f"![{tx(caption)}{suffix}](../{rel})", ""]
    return out or ["_(no figure has been made yet)_", ""]


def r2_pm(cv: Mapping) -> str:
    """CV R²: mean ± SD of the R² computed in each outer fold (recorded by train)."""
    return f"{dec(cv.get('r2_mean'))} ± {dec(cv.get('r2_std'))}" if not missing(cv.get("r2_mean")) else MISSING
