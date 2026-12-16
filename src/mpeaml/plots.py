"""All figures. Text inside figures is English.

Every `fig_*` function takes tables already computed by the pipeline steps (read from CSV /
JSON by `reporting` or a notebook) and returns a matplotlib Figure, or a list of Figures for
multi-task figures (at most `per_page` tasks per page, unused panels hidden). Nothing here
fits a model or computes a new metric. Figures are created without pyplot, so drawing many
of them does not keep global state; in a notebook, `display(fig)` shows one.

Rules: y = x on scatter plots of the same quantity and unit; titles give n as the
number of records and groups= separately; alloy systems are colored by system_key for at most
`highlight_systems` systems, the rest in grey as "Other systems"; EDA part B figures take
development records only (role == "dev").
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

DPI = 150
PANEL = (4.3, 3.5)                       # inches per panel
GREY = "#9a9a9a"
LIGHT_GREY = "#d0d0d0"
FLOOR_COLOR = "#8c8c8c"
LOCKED_COLOR = "#d62728"
MODEL_COLOR = "#1f77b4"
OTHER_SYSTEMS = "Other systems"
SYSTEM_COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22")
CATEGORY_COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf")
COVERAGE_MARKERS = {"In-domain": "o", "Partial extrapolation": "^", "Strong extrapolation": "X"}
SPLIT_MARKERS = {   # README figure 1
    "random": ("o", "none", "random KFold (leaky, reference only)"),
    "doi": ("s", "#2ca02c", "doi groups"),
    "comp_key+doi": ("D", "#9467bd", "comp_key+doi groups (strict)"),
}
PHASE_NOTE = "phase_class is a measured outcome, not a model input (colors are descriptive only)"
MODEL_LABELS = {"LightGBM_tuned": "LightGBM tuned", "ExtraTrees": "Extra Trees", "LinearRegression": "Linear"}
# Display names only: identifiers such as mode names stay unchanged in code and files.
CONTROL_LABELS = {"Mean": "mean baseline", "Base": "reference baseline"}
MODE_LABELS = {"direct": "direct", "delta": "residual", "ratio": "ratio"}
FINAL_MARK_NOTE = "* = final model"


# ------------------------------------------------------------------ helpers


def save_figure(fig: Figure, path: str | Path) -> Path:
    """Write a figure as PNG (folders are created)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    return path


def chunks(items: Sequence, size: int) -> list[list]:
    """`items` split into pages of at most `size`."""
    size = max(int(size), 1)
    return [list(items[i:i + size]) for i in range(0, len(items), size)]


def grid(n: int, ncols: int, panel: tuple[float, float] = PANEL, sharex: bool = False) -> tuple[Figure, list]:
    """Figure with n panels in rows of ncols; extra axes are hidden. Returns the visible axes."""
    ncols = max(1, min(ncols, n)) if n else 1
    nrows = max(1, math.ceil(n / ncols))
    fig = Figure(figsize=(panel[0] * ncols, panel[1] * nrows), layout="constrained")
    axes = np.atleast_1d(fig.subplots(nrows, ncols, squeeze=False, sharex=sharex)).ravel().tolist()
    for ax in axes[n:]:
        ax.set_visible(False)
    return fig, axes[:n]


def flag(series: pd.Series) -> pd.Series:
    """Boolean view of a column read from CSV (True / False / 'True' / 'False' / empty)."""
    return series.map(lambda v: v is True or (isinstance(v, (bool, np.bool_)) and bool(v)) or str(v) == "True")


def title_text(task_id: str, unit: str | None, n: int | None = None, groups: int | None = None,
               extra: str | None = None) -> str:
    """'task (unit) | n=..., groups=...' (n is always a record count)."""
    head = f"{task_id} ({unit})" if unit else task_id
    counts = ", ".join(p for p in (None if n is None else f"n={n}",
                                   None if groups is None else f"groups={groups}") if p)
    if not counts:
        text = head
    else:
        text = f"{head} | {counts}" if len(head) + len(counts) <= 48 else f"{head}\n{counts}"
    return f"{text}\n{extra}" if extra else text


def identity_line(ax, *arrays) -> None:
    """y = x across the joint range of the given arrays."""
    values = np.concatenate([np.asarray(a, dtype=float).ravel() for a in arrays])
    values = values[np.isfinite(values)]
    if not values.size:
        return
    low, high = float(values.min()), float(values.max())
    pad = 0.04 * (high - low or abs(high) or 1.0)
    ax.plot([low - pad, high + pad], [low - pad, high + pad], color="black", lw=0.8, ls="--", label="y = x", zorder=1)
    ax.set_xlim(low - pad, high + pad)
    ax.set_ylim(low - pad, high + pad)


def empty_panel(ax, text: str) -> None:
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes, fontsize=9, color="#555555", wrap=True)
    ax.set_xticks([])
    ax.set_yticks([])


def system_palette(system_counts: Mapping[str, int] | pd.Series, n: int) -> dict[str, str]:
    """Colors for the n alloy systems with the most records; others are grey."""
    counts = pd.Series(system_counts, dtype=float).sort_values(ascending=False, kind="mergesort")
    top = sorted(counts.index[:n], key=lambda s: (-counts[s], s))
    return {system: SYSTEM_COLORS[i % len(SYSTEM_COLORS)] for i, system in enumerate(top)}


def system_color_list(systems: pd.Series, palette: Mapping[str, str]) -> list[str]:
    return [palette.get(s, LIGHT_GREY) for s in systems]


def system_legend(fig: Figure, palette: Mapping[str, str], present: set[str] | None = None) -> None:
    handles = [Line2D([], [], ls="", marker="o", color=c, label=s) for s, c in palette.items()
               if present is None or s in present]
    handles.append(Line2D([], [], ls="", marker="o", color=LIGHT_GREY, label=OTHER_SYSTEMS))
    fig.legend(handles=handles, loc="outside lower center", ncols=min(4, len(handles)), fontsize=8, frameon=False)


def _scatter_systems(ax, x, y, systems: pd.Series, palette: Mapping[str, str], size: float = 14) -> None:
    """Grey 'Other systems' first, highlighted systems on top."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    highlighted = systems.isin(list(palette)).to_numpy()
    ax.scatter(x[~highlighted], y[~highlighted], s=size, color=LIGHT_GREY, alpha=0.8, lw=0, zorder=2)
    ax.scatter(x[highlighted], y[highlighted], s=size, c=system_color_list(systems[highlighted], palette),
               alpha=0.85, lw=0, zorder=3)


def _categorical_scatter(ax, x, y, labels: pd.Series, order: Sequence[str] | None = None, size: float = 14) -> list:
    order = list(order) if order is not None else sorted(labels.dropna().unique())
    handles = []
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    for i, value in enumerate(order):
        mask = labels.eq(value).to_numpy()
        if not mask.any():
            continue
        ax.scatter(x[mask], y[mask], s=size, color=CATEGORY_COLORS[i % len(CATEGORY_COLORS)], alpha=0.8, lw=0,
                   label=f"{value} (n={int(mask.sum())})")
        handles.append(value)
    rest = ~labels.isin(order).to_numpy()
    if rest.any():
        ax.scatter(x[rest], y[rest], s=size, color=LIGHT_GREY, lw=0, label=f"missing (n={int(rest.sum())})")
    return handles


def scheme_label(model: str, mode: str, version: str, locked: bool = False) -> str:
    """Readable name of a model configuration (display only); the final (locked) one gets '*'.
    Modes are shown as direct / residual (delta) / ratio."""
    name = MODEL_LABELS.get(model, model)
    text = CONTROL_LABELS[model] if model in CONTROL_LABELS else f"{name} ({MODE_LABELS.get(mode, mode)}, {version})"
    return f"{text} *" if locked else text


def _floor_id(floor_control: str) -> str:
    return f"{floor_control}|none|none"


# ================================================== 00 leakage demo


def composition_sizes(frame: pd.DataFrame) -> pd.Series:
    """Records per composition (comp_key), largest first (ties by comp_key)."""
    sizes = frame.groupby("comp_key").size()
    return sizes.sort_index().sort_values(ascending=False, kind="mergesort")


def fig_records_per_composition(datasets: Mapping[str, pd.DataFrame], units: Mapping[str, str], cap: int = 10,
                                per_page: int = 3) -> list[Figure]:
    """Records by the number of records their composition has (1, 2, ..., >= cap). Records of
    a composition with siblings can fall on both sides of a random KFold split."""
    figs = []
    for page in chunks(list(datasets), per_page):
        fig, axes = grid(len(page), 3)
        for ax, task_id in zip(axes, page, strict=True):
            frame = datasets[task_id]
            sizes = composition_sizes(frame)
            if not len(sizes):
                empty_panel(ax, f"{task_id}: no eligible records")
                continue
            bucket = sizes.clip(upper=cap)
            records = bucket.groupby(bucket).sum().reindex(range(1, cap + 1), fill_value=0)
            colors = [LIGHT_GREY if m == 1 else MODEL_COLOR for m in records.index]
            ax.bar(records.index, records.to_numpy(), color=colors)
            ax.set_xticks(list(records.index), [str(m) if m < cap else f">={cap}" for m in records.index], fontsize=7)
            ax.set_xlabel("records of the same composition", fontsize=8)
            ax.set_ylabel("records", fontsize=8)
            ax.set_title(title_text(task_id, units[task_id], len(frame), int(sizes.size),
                                    "grey: unique composition; blue: shared with other records"), fontsize=8)
        fig.suptitle("Records per composition (comp_key): shared compositions can leak under random KFold",
                     fontsize=10)
        figs.append(fig)
    return figs


# ===================================================== 01 data: EDA part A


def fig_target_distributions(datasets: Mapping[str, pd.DataFrame], units: Mapping[str, str],
                             ncols: int = 3) -> Figure:
    """A1: distribution of each task's target over its eligible records (2 x 3 panels)."""
    tasks = list(datasets)
    fig, axes = grid(len(tasks), ncols)
    for ax, task_id in zip(axes, tasks, strict=True):
        frame = datasets[task_id]
        y = frame["y"].to_numpy(dtype=float)
        if not len(y):
            empty_panel(ax, f"{task_id}: no eligible records")
            continue
        ax.hist(y, bins=30, color=MODEL_COLOR, alpha=0.85)
        ax.set_title(title_text(task_id, units[task_id], len(y), int(frame["group_id"].nunique())), fontsize=9)
        ax.set_xlabel(f"target ({units[task_id]})")
        ax.set_ylabel("records")
    fig.suptitle("A1 Target distributions (eligible records, all roles)", fontsize=11)
    return fig


def fig_condition_scatter(datasets: Mapping[str, pd.DataFrame], units: Mapping[str, str]) -> Figure:
    """A2: target vs test temperature by processing route (tasks with a temperature input)."""
    tasks = [t for t, f in datasets.items() if "test_temperature" in f.columns]
    fig, axes = grid(max(len(tasks), 1), 3)
    if not tasks:
        empty_panel(axes[0], "no task with a test_temperature input")
        return fig
    for ax, task_id in zip(axes, tasks, strict=True):
        frame = datasets[task_id]
        _categorical_scatter(ax, frame["test_temperature"], frame["y"], frame["processing"])
        ax.set_title(title_text(task_id, units[task_id], len(frame), int(frame["group_id"].nunique())), fontsize=9)
        ax.set_xlabel("test temperature (°C)")
        ax.set_ylabel(f"target ({units[task_id]})")
        ax.legend(fontsize=7, title="processing", title_fontsize=7)
    fig.suptitle("A2 Target vs test temperature by processing route", fontsize=11)
    return fig


def top_by_compositions(frame: pd.DataFrame, prefix: str, n: int) -> list[str]:
    """Composition columns used by the most distinct compositions (comp_key), not by correlation."""
    columns = [c for c in frame.columns if c.startswith(prefix)]
    counts = {c: int(frame.loc[frame[c].to_numpy(dtype=float) > 0, "comp_key"].nunique()) for c in columns}
    return sorted((c for c in counts if counts[c] > 0), key=lambda c: (-counts[c], c))[:n]


def fig_composition_vs_target(datasets: Mapping[str, pd.DataFrame], units: Mapping[str, str],
                              palette: Mapping[str, str], n_elements: int = 3, n_categories: int = 2,
                              per_page: int = 3) -> list[Figure]:
    """A3: target vs the fractions of the most used elements and categories (chosen by the
    number of compositions using them). Records without the element are grey at 0."""
    figs = []
    for page in chunks(list(datasets), per_page):
        ncols = n_elements + n_categories
        fig, axes = grid(len(page) * ncols, ncols, panel=(3.2, 2.8))
        for r, task_id in enumerate(page):
            frame = datasets[task_id]
            columns = top_by_compositions(frame, "x_", n_elements) + top_by_compositions(frame, "xcat_", n_categories)
            for c in range(ncols):
                ax = axes[r * ncols + c]
                if c >= len(columns):
                    ax.set_visible(False)
                    continue
                column = columns[c]
                x = frame[column].to_numpy(dtype=float)
                used = x > 0
                ax.scatter(x[~used], frame["y"].to_numpy(float)[~used], s=8, color=LIGHT_GREY, lw=0)
                _scatter_systems(ax, x[used], frame["y"].to_numpy(float)[used], frame["system_key"][used], palette, 10)
                n_comp = int(frame.loc[used, "comp_key"].nunique())
                ax.set_title(f"{task_id}: {column}\nn={int(used.sum())} with it, compositions={n_comp}", fontsize=8)
                ax.set_xlabel(f"{column} (atomic fraction)", fontsize=8)
                ax.set_ylabel(f"target ({units[task_id]})", fontsize=8)
        system_legend(fig, palette)
        fig.suptitle("A3 Target vs main element / category fractions (chosen by compositions using them)", fontsize=10)
        figs.append(fig)
    return figs


def fig_descriptors_vs_target(hv: pd.DataFrame | None, ys: pd.DataFrame | None, phase: pd.Series,
                              rt_range: Sequence[float], units: Mapping[str, str]) -> Figure:
    """A4: d_vec vs hv, d_delta vs ys (room temperature), d_homologous_t vs ys, colored by
    phase_class (descriptive only; phase_class is a measured outcome and not an input)."""
    panels = []
    if hv is not None:
        panels.append((hv, "d_vec", "hv", "hv"))
    if ys is not None:
        rt = ys.loc[ys["test_temperature"].between(*rt_range)]
        panels.append((rt, "d_delta", "ys", "ys (room temperature)"))
        panels.append((ys, "d_homologous_t", "ys", "ys (all temperatures)"))
    fig, axes = grid(max(len(panels), 1), 3)
    for ax, (frame, x, task_id, label) in zip(axes, panels, strict=True):
        if x not in frame.columns:
            empty_panel(ax, f"{x} is not available for {task_id}")
            continue
        labels = frame["record_id"].map(phase)
        _categorical_scatter(ax, frame[x], frame["y"], labels)
        ax.set_title(title_text(label, units[task_id], len(frame), int(frame["group_id"].nunique())), fontsize=9)
        ax.set_xlabel(x)
        ax.set_ylabel(f"{task_id} ({units[task_id]})")
        ax.legend(fontsize=7, title="phase_class", title_fontsize=7)
    fig.suptitle("A4 Descriptors vs target", fontsize=11)
    fig.text(0.5, -0.02, PHASE_NOTE, ha="center", fontsize=8, style="italic")
    return fig


def fig_al_fraction(hv: pd.DataFrame | None, ys: pd.DataFrame | None, al: Mapping[str, float],
                    rt_range: Sequence[float], units: Mapping[str, str]) -> Figure:
    """A5: Al fraction vs hv (by processing) and vs room-temperature ys (by test type).
    `al` maps record_id to the Al fraction (0 without Al)."""
    panels = []
    if hv is not None:
        panels.append((hv, "hv", "processing", "hv"))
    if ys is not None:
        panels.append((ys.loc[ys["test_temperature"].between(*rt_range)], "ys", "test_type", "ys (room temperature)"))
    fig, axes = grid(max(len(panels), 1), 2)
    for ax, (frame, task_id, color_by, label) in zip(axes, panels, strict=True):
        x = frame["record_id"].map(al).fillna(0.0)
        _categorical_scatter(ax, x, frame["y"], frame[color_by])
        ax.set_title(title_text(label, units[task_id], len(frame), int(frame["group_id"].nunique())), fontsize=9)
        ax.set_xlabel("Al atomic fraction")
        ax.set_ylabel(f"{task_id} ({units[task_id]})")
        ax.legend(fontsize=7, title=color_by, title_fontsize=7)
    fig.suptitle("A5 Al fraction vs target", fontsize=11)
    return fig


def fig_ys_vs_elongation(tensile: pd.DataFrame) -> Figure:
    """A6: ys vs elongation of the same tensile records (different quantities: no y = x)."""
    fig, axes = grid(1, 1, panel=(5.0, 3.8))
    ax = axes[0]
    if tensile.empty:
        empty_panel(ax, "no tensile record with both ys and elongation")
        return fig
    _categorical_scatter(ax, tensile["ys"], tensile["elongation"], tensile["processing"])
    ax.set_title(f"A6 Tensile records: ys vs elongation | n={len(tensile)}, compositions={tensile['comp_key'].nunique()}",
                 fontsize=9)
    ax.set_xlabel("ys (MPa)")
    ax.set_ylabel("elongation (%)")
    ax.legend(fontsize=7, title="processing", title_fontsize=7)
    return fig


# ===================================================== 01 data: EDA part B


def _require_dev(frame: pd.DataFrame) -> pd.DataFrame:
    """EDA part B takes development records only."""
    if "role" in frame.columns and not frame["role"].eq("dev").all():
        raise ValueError("EDA part B figures take development records only (role == 'dev')")
    return frame


def fig_reference_rt(dev: pd.DataFrame | None, unit: str = "MPa") -> Figure:
    """B1: ys_ht non-room-temperature ys vs its room-temperature reference (y = x) and the
    ratio y / base_y vs test temperature. Development records only."""
    fig, axes = grid(2, 2)
    if dev is None or dev.empty:
        for ax in axes:
            empty_panel(ax, "ys_ht has no development records")
        return fig
    dev = _require_dev(dev)
    n, groups = len(dev), int(dev["group_id"].nunique())
    ax = axes[0]
    ax.scatter(dev["base_y"], dev["y"], s=14, color=MODEL_COLOR, alpha=0.8, lw=0, zorder=2)
    identity_line(ax, dev["base_y"], dev["y"])
    ax.set_title(title_text("ys_ht: ys vs room-temperature base_y", unit, n, groups), fontsize=9)
    ax.set_xlabel(f"room-temperature ys, base_y ({unit})")
    ax.set_ylabel(f"ys at test temperature ({unit})")
    ax.legend(fontsize=7)
    ax = axes[1]
    _categorical_scatter(ax, dev["test_temperature"], dev["y"] / dev["base_y"], dev["test_type"])
    ax.axhline(1.0, color="black", lw=0.8, ls="--")
    ax.set_title(title_text("ys_ht: y / base_y vs test temperature", None, n, groups), fontsize=9)
    ax.set_xlabel("test temperature (°C)")
    ax.set_ylabel("y / base_y")
    ax.legend(fontsize=7, title="test_type", title_fontsize=7)
    fig.suptitle("B1 ys_ht reference values (development records only)", fontsize=11)
    return fig


def fig_physics_rom(dev: pd.DataFrame | None, unit: str = "GPa") -> Figure:
    """B2: e_exp measured vs rule-of-mixtures modulus (y = x). Development records only."""
    fig, axes = grid(1, 1, panel=(4.8, 4.2))
    ax = axes[0]
    if dev is None or dev.empty:
        empty_panel(ax, "e_exp has no development records")
        return fig
    dev = _require_dev(dev)
    ax.scatter(dev["base_y"], dev["y"], s=16, color=MODEL_COLOR, alpha=0.8, lw=0, zorder=2)
    identity_line(ax, dev["base_y"], dev["y"])
    ax.set_title(title_text("e_exp: measured vs rule of mixtures", unit, len(dev), int(dev["group_id"].nunique())),
                 fontsize=9)
    ax.set_xlabel(f"d_e_rom, base_y ({unit})")
    ax.set_ylabel(f"measured E ({unit})")
    ax.legend(fontsize=7)
    fig.suptitle("B2 e_exp physics baseline (development records only)", fontsize=11)
    return fig


def fig_dev_relations(dev: Mapping[str, pd.DataFrame], units: Mapping[str, str], palette: Mapping[str, str],
                      per_page: int = 3) -> list[Figure]:
    """B4: main relations on the development side: target vs d_vec, d_delta and test temperature
    (d_tm for tasks without a temperature input), colored by alloy system."""
    figs = []
    for page in chunks(list(dev), per_page):
        fig, axes = grid(len(page) * 3, 3, panel=(3.6, 3.0))
        for r, task_id in enumerate(page):
            frame = _require_dev(dev[task_id])
            third = "test_temperature" if "test_temperature" in frame.columns else "d_tm"
            for c, column in enumerate(("d_vec", "d_delta", third)):
                ax = axes[3 * r + c]
                if column not in frame.columns:
                    empty_panel(ax, f"{task_id}: {column} not available")
                    continue
                _scatter_systems(ax, frame[column], frame["y"], frame["system_key"], palette, 10)
                ax.set_title(title_text(task_id, units[task_id], len(frame), int(frame["group_id"].nunique())), fontsize=8)
                ax.set_xlabel(column, fontsize=8)
                ax.set_ylabel(f"target ({units[task_id]})", fontsize=8)
        system_legend(fig, palette)
        fig.suptitle("B4 Development records: target vs descriptors and conditions", fontsize=10)
        figs.append(fig)
    return figs


# ================================================ 02 model selection


def outer_fold_table(fold_records: pd.DataFrame, floor_control: str) -> pd.DataFrame:
    """Rows of the compared schemes (participates) with is_floor / is_locked as booleans."""
    frame = fold_records.loc[flag(fold_records["participates"])].copy()
    frame["is_locked"] = flag(frame["is_locked"])
    frame["is_floor"] = frame["scheme_id"].eq(_floor_id(floor_control))
    return frame


def _horizontal(ax) -> dict:
    """Keyword for horizontal box plots: `orientation` (matplotlib >= 3.10) or the older `vert`."""
    return {"orientation": "horizontal"} if "orientation" in inspect.signature(ax.boxplot).parameters else {"vert": False}


def _fold_box_panel(ax, frame: pd.DataFrame, unit: str, title: str) -> None:
    order = frame.groupby("scheme_id")["mae"].mean().sort_values(ascending=False, kind="mergesort").index.tolist()
    data, labels, colors = [], [], []
    floor_median = None
    for sid in order:
        part = frame.loc[frame["scheme_id"].eq(sid)]
        row = part.iloc[0]
        data.append(part["mae"].to_numpy(float))
        labels.append(scheme_label(row["model"], row["mode"], row["feature_version"], bool(row["is_locked"])))
        if row["is_floor"]:
            colors.append(FLOOR_COLOR)
            floor_median = float(part["mae"].median())
        else:
            colors.append(LOCKED_COLOR if row["is_locked"] else MODEL_COLOR)
    boxes = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                       medianprops={"color": "black", "lw": 1}, **_horizontal(ax))
    for patch, color in zip(boxes["boxes"], colors, strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
    rng = np.random.default_rng(0)
    for i, values in enumerate(data, 1):
        ax.scatter(values, i + rng.uniform(-0.15, 0.15, len(values)), s=9, color=colors[i - 1], lw=0, zorder=3)
        ax.scatter([values.mean()], [i], marker="D", s=30, color="black", zorder=4)
    if floor_median is not None:
        ax.axvline(floor_median, color=FLOOR_COLOR, lw=1, ls="--", zorder=1)
    ax.set_yticks(range(1, len(labels) + 1), labels, fontsize=7)
    ax.set_xlabel(f"outer-fold MAE ({unit})", fontsize=8)
    ax.set_title(title, fontsize=9)


def fig_outer_fold_mae(panels: Sequence[Mapping], per_page: int = 3, ncols: int = 1,
                       suptitle: str | None = None) -> list[Figure]:
    """Outer-fold MAE of every compared scheme (best per model + the locked scheme): boxes for
    the quartiles, a point per fold, a diamond for the CV MAE mean; the floor box is grey with
    a dashed line at its median; the locked scheme has '*'. All schemes share the folds.

    Each panel: task_id, unit, fold_records (tables/fold_records.csv), floor_control,
    n_dev_records, n_dev_groups.
    """
    figs = []
    for page in chunks(panels, per_page):
        fig, axes = grid(len(page), ncols, panel=(5.6, 3.6))
        for ax, p in zip(axes, page, strict=True):
            frame = outer_fold_table(p["fold_records"], p["floor_control"])
            n_folds = int(frame.groupby("scheme_id").size().max()) if len(frame) else 0
            title = title_text(p["task_id"], p["unit"], p.get("n_dev_records"), p.get("n_dev_groups"),
                               f"{n_folds} outer folds; grey = baseline ({CONTROL_LABELS.get(p['floor_control'], p['floor_control'])}); "
                               f"{FINAL_MARK_NOTE}")
            _fold_box_panel(ax, frame, p["unit"], title)
        fig.suptitle(suptitle or "Outer-fold MAE of compared model configurations vs the baseline", fontsize=11)
        figs.append(fig)
    return figs


def fig_tree_comparison(panels: Sequence[Mapping], per_page: int = 3) -> list[Figure]:
    """Per-fold MAE difference (%) of Extra Trees and LightGBM (untuned / tuned) against RF on
    the same folds. Descriptive only (folds share training data).

    Each panel: task_id, unit, fold_records, tree_comparison (tables/tree_comparison.csv).
    """
    figs = []
    for page in chunks(panels, per_page):
        fig, axes = grid(len(page), 3)
        for ax, p in zip(axes, page, strict=True):
            trees, records = p["tree_comparison"], p["fold_records"]
            rf = trees.loc[trees["model"].eq("RF")]
            if rf.empty:
                empty_panel(ax, f"{p['task_id']}: no RF result")
                continue
            base = records.loc[records["scheme_id"].eq(rf["scheme_id"].iloc[0])].set_index(["rep", "fold"])["mae"]
            others = trees.loc[~trees["model"].eq("RF")]
            data, labels = [], []
            for row in others.itertuples():
                mae = records.loc[records["scheme_id"].eq(row.scheme_id)].set_index(["rep", "fold"])["mae"]
                data.append((100.0 * (mae - base.loc[mae.index]) / base.loc[mae.index]).to_numpy(float))
                labels.append(f"{MODEL_LABELS.get(row.model, row.model)}\n({row.mode}, {row.feature_version})\n{row.verdict}")
            ax.boxplot(data, widths=0.5, showfliers=False)
            rng = np.random.default_rng(0)
            for i, values in enumerate(data, 1):
                ax.scatter(i + rng.uniform(-0.12, 0.12, len(values)), values, s=10, color=MODEL_COLOR, lw=0, zorder=3)
            ax.axhline(0.0, color="black", lw=0.8, ls="--")
            ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=7)
            ax.set_ylabel("MAE difference vs RF (%)", fontsize=8)
            ax.set_title(title_text(p["task_id"], p["unit"], extra=f"RF: {rf['mode'].iloc[0]}, "
                                    f"{rf['feature_version'].iloc[0]}; below 0 = better than RF"), fontsize=9)
        fig.suptitle("Tree models vs RF, fold by fold (descriptive)", fontsize=11)
        figs.append(fig)
    return figs


def fig_selection_stability(panels: Sequence[Mapping], per_page: int = 3) -> list[Figure]:
    """Mean MAE of each partition for its top-5 schemes and the floor (tables/selection_stability.csv).

    Each panel: task_id, unit, selection_stability.
    """
    figs = []
    for page in chunks(panels, per_page):
        fig, axes = grid(len(page), 3)
        for ax, p in zip(axes, page, strict=True):
            table = p["selection_stability"].copy()
            table["is_floor"], table["is_locked"] = flag(table["is_floor"]), flag(table["is_locked"])
            table["is_rep_choice"] = flag(table["is_rep_choice"])
            reps = sorted(table["rep"].unique())
            for sid, part in table.groupby("scheme_id", sort=False):
                part = part.sort_values("rep")
                row = part.iloc[0]
                color = FLOOR_COLOR if row["is_floor"] else (LOCKED_COLOR if row["is_locked"] else None)
                ax.plot(part["rep"], part["rep_mae_mean"], marker="o", ms=4, lw=1, color=color,
                        label=scheme_label(row["model"], row["mode"], row["feature_version"], bool(row["is_locked"])))
                chosen = part.loc[part["is_rep_choice"]]
                ax.scatter(chosen["rep"], chosen["rep_mae_mean"], s=70, facecolor="none", edgecolor="black", zorder=4)
            ax.set_xticks(reps)
            ax.set_xlabel("partition (rep)", fontsize=8)
            ax.set_ylabel(f"mean fold MAE ({p['unit']})", fontsize=8)
            ax.set_title(title_text(p["task_id"], p["unit"], extra="open circle = that partition's own choice"),
                         fontsize=9)
            ax.legend(fontsize=6)
        fig.suptitle("Selection stability across partitions (top 5 and the baseline)", fontsize=11)
        figs.append(fig)
    return figs


def fig_tuning_trials(panels: Sequence[Mapping], per_page: int = 3) -> list[Figure]:
    """LightGBM tuning on the main folds: mean inner MAE per trial, the running best, the 1-SE
    threshold and the chosen trial.

    Each panel: task_id, unit, scheme_id, trials (number, mean_mae, within_one_se, is_best,
    is_chosen), threshold.
    """
    figs = []
    for page in chunks(panels, per_page):
        fig, axes = grid(len(page), 3)
        for ax, p in zip(axes, page, strict=True):
            trials = p["trials"]
            if trials is None or trials.empty:
                empty_panel(ax, f"{p['task_id']}: no tuning trials")
                continue
            trials = trials.sort_values("number")
            within = flag(trials["within_one_se"]).to_numpy()
            ax.scatter(trials["number"][~within], trials["mean_mae"][~within], s=14, color=LIGHT_GREY, lw=0,
                       label="outside 1-SE")
            ax.scatter(trials["number"][within], trials["mean_mae"][within], s=14, color=MODEL_COLOR, lw=0,
                       label="within 1-SE")
            ax.plot(trials["number"], trials["mean_mae"].cummin(), color="black", lw=1, label="running best")
            if p.get("threshold") is not None:
                ax.axhline(p["threshold"], color=GREY, ls="--", lw=1, label="best + 1 SE")
            chosen = trials.loc[flag(trials["is_chosen"])]
            ax.scatter(chosen["number"], chosen["mean_mae"], s=80, marker="*", color=LOCKED_COLOR, zorder=4,
                       label="chosen (1-SE rule)")
            ax.set_xlabel("trial", fontsize=8)
            ax.set_ylabel(f"mean inner-fold MAE ({p['unit']})", fontsize=8)
            ax.set_title(title_text(p["task_id"], p["unit"], extra=p["scheme_id"]), fontsize=9)
            ax.legend(fontsize=6)
        fig.suptitle("LightGBM tuning on the main folds (Optuna TPE, 1-SE rule)", fontsize=11)
        figs.append(fig)
    return figs


def fig_param_error(panels: Sequence[Mapping], params: Sequence[str], per_page: int = 3) -> list[Figure]:
    """Parameter vs mean inner MAE over the tuning trials (one row per task, one column per
    tuned parameter); the chosen trial is a star.

    Each panel: task_id, unit, trials, log_params (parameters on a log scale).
    """
    figs = []
    for page in chunks(panels, per_page):
        fig, axes = grid(len(page) * len(params), len(params), panel=(2.8, 2.5))
        for r, p in enumerate(page):
            trials = p["trials"]
            for c, param in enumerate(params):
                ax = axes[r * len(params) + c]
                if trials is None or trials.empty or param not in trials.columns:
                    empty_panel(ax, f"{p['task_id']}: no {param}")
                    continue
                ax.scatter(trials[param], trials["mean_mae"], s=12, color=MODEL_COLOR, lw=0)
                chosen = trials.loc[flag(trials["is_chosen"])]
                ax.scatter(chosen[param], chosen["mean_mae"], s=70, marker="*", color=LOCKED_COLOR, zorder=4)
                if param in p.get("log_params", ()):
                    ax.set_xscale("log")
                ax.set_xlabel(param, fontsize=8)
                ax.set_ylabel(f"MAE ({p['unit']})", fontsize=7)
                ax.set_title(p["task_id"], fontsize=8)
        fig.suptitle("Parameter vs inner-fold MAE (tuning trials; star = chosen)", fontsize=10)
        figs.append(fig)
    return figs


def fig_learning_curve(panels: Sequence[Mapping], per_page: int = 3) -> list[Figure]:
    """Validation MAE vs the number of training groups on the main folds (mean ± SD over folds
    and draws), with the floor MAE as a horizontal line.

    Each panel: task_id, unit, learning_curve (tables/learning_curve.csv), status, note.
    """
    figs = []
    for page in chunks(panels, per_page):
        fig, axes = grid(len(page), 3)
        for ax, p in zip(axes, page, strict=True):
            curve = p["learning_curve"]
            if curve is None or curve.empty:
                empty_panel(ax, f"{p['task_id']}: learning curve {p.get('status') or 'not available'}")
                continue
            for fold, part in curve.groupby("fold"):
                means = part.groupby("g")["mae"].mean()
                ax.plot(means.index, means.to_numpy(), color=LIGHT_GREY, lw=0.8)
            stats = curve.groupby("g")["mae"].agg(["mean", "std"]).fillna(0.0)
            ax.errorbar(stats.index, stats["mean"], yerr=stats["std"], color=MODEL_COLOR, marker="o", ms=4, capsize=3,
                        label="mean ± SD")
            ax.axhline(float(curve["floor_mae"].iloc[0]), color=FLOOR_COLOR, ls="--", lw=1, label="baseline MAE")
            ax.set_xlabel("training groups g", fontsize=8)
            ax.set_ylabel(f"validation MAE ({p['unit']})", fontsize=8)
            extra = f"{curve['scheme_id'].iloc[0]}; {p.get('status')}"
            if p.get("note"):
                extra += "\n(final model is a baseline: best non-baseline shown)"
            ax.set_title(title_text(p["task_id"], p["unit"], extra=extra), fontsize=8)
            ax.legend(fontsize=7)
        fig.suptitle("Learning curves on the main folds (grey: single folds)", fontsize=11)
        figs.append(fig)
    return figs


def fig_final_oof(panels: Sequence[Mapping], palette: Mapping[str, str], per_page: int = 3) -> list[Figure]:
    """final_oof: main-fold out-of-fold prediction vs actual of the locked scheme (y = x).
    Its parameters were chosen on the same folds, so it is optimistic (a diagnostic only).

    Each panel: task_id, unit, final_oof (tables/final_oof.csv), systems (record_id -> system_key),
    mae (final_oof_mae of metrics_layer2, optional).
    """
    figs = []
    for page in chunks(panels, per_page):
        fig, axes = grid(len(page), 3)
        present: set[str] = set()
        for ax, p in zip(axes, page, strict=True):
            oof = p["final_oof"]
            systems = oof["record_id"].map(p["systems"]).fillna("")
            present |= set(systems)
            _scatter_systems(ax, oof["y"], oof["pred"], systems, palette, 12)
            identity_line(ax, oof["y"], oof["pred"])
            mae = "" if p.get("mae") is None else f"; MAE {p['mae']:.3g}"
            ax.set_title(title_text(p["task_id"], p["unit"], len(oof), int(oof["group_id"].nunique()),
                                    f"{oof['scheme_id'].iloc[0]}{mae} (optimistic)"), fontsize=8)
            ax.set_xlabel(f"actual ({p['unit']})", fontsize=8)
            ax.set_ylabel(f"final_oof prediction ({p['unit']})", fontsize=8)
        system_legend(fig, palette, present)
        fig.suptitle("final_oof: predicted vs actual (development, main folds)", fontsize=11)
        figs.append(fig)
    return figs


def fig_group_mae(panels: Sequence[Mapping], per_page: int = 3) -> list[Figure]:
    """Per development group: model MAE (final_oof) vs floor MAE on the main folds (y = x);
    points below the line are groups where the model beats the floor.

    Each panel: task_id, unit, group_mae (tables/group_mae.csv), floor_control, n_improved
    (development_groups.n_groups_improved of evaluation.json, optional).
    """
    figs = []
    for page in chunks(panels, per_page):
        fig, axes = grid(len(page), 3)
        for ax, p in zip(axes, page, strict=True):
            table = p["group_mae"]
            size = 8 + 4 * np.sqrt(table["n_records"].to_numpy(float))
            ax.scatter(table["floor_mae"], table["model_mae"], s=size, color=MODEL_COLOR, alpha=0.6, lw=0, zorder=2)
            identity_line(ax, table["floor_mae"], table["model_mae"])
            extra = None if p.get("n_improved") is None else f"model better in {p['n_improved']}/{len(table)} groups"
            ax.set_title(title_text(p["task_id"], p["unit"], int(table["n_records"].sum()), len(table), extra),
                         fontsize=8)
            ax.set_xlabel(f"baseline ({CONTROL_LABELS.get(p['floor_control'], p['floor_control'])}) MAE ({p['unit']})",
                          fontsize=8)
            ax.set_ylabel(f"model MAE ({p['unit']})", fontsize=8)
        fig.suptitle("Group MAE on the main folds (point size ~ records)", fontsize=11)
        figs.append(fig)
    return figs


def fig_split_mae(panels: Sequence[Mapping], per_page: int = 3) -> list[Figure]:
    """CV MAE of one fixed scheme under the four split methods; random KFold is the explicit
    leaky counterexample (hollow bar), never used for selection.

    Each panel: task_id, unit, split_sensitivity (tables/split_sensitivity.csv).
    """
    figs = []
    for page in chunks(panels, per_page):
        fig, axes = grid(len(page), 3)
        for ax, p in zip(axes, page, strict=True):
            table = p["split_sensitivity"]
            if table is None or table.empty:
                empty_panel(ax, f"{p['task_id']}: split sensitivity disabled")
                continue
            done = table.loc[table["status"].eq("done")]
            x = np.arange(len(done))
            random = done["method"].eq("random").to_numpy()
            bars = ax.bar(x, done["mae"], color=[("white" if r else MODEL_COLOR) for r in random],
                          edgecolor=MODEL_COLOR, hatch=None)
            for bar, r in zip(bars, random, strict=True):
                if r:
                    bar.set_hatch("//")
            ax.set_xticks(x, [m if m != "random" else "random\n(leaky)" for m in done["method"]], fontsize=7)
            ax.set_ylabel(f"CV MAE ({p['unit']})", fontsize=8)
            skipped = table.loc[~table["status"].eq("done"), "method"].tolist()
            extra = f"{table['scheme_id'].iloc[0]}" + (f"; skipped: {', '.join(skipped)}" if skipped else "")
            ax.set_title(title_text(p["task_id"], p["unit"], extra=extra), fontsize=8)
        fig.suptitle("Split-method sensitivity (fixed final parameters; descriptive)", fontsize=11)
        figs.append(fig)
    return figs


# ================================================== 03 evaluation


def _coverage_scatter(ax, x, y, status: pd.Series, color: str = MODEL_COLOR) -> None:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    for state, marker in COVERAGE_MARKERS.items():
        mask = status.eq(state).to_numpy()
        if mask.any():
            ax.scatter(x[mask], y[mask], s=22, marker=marker, color=color, alpha=0.75, lw=0,
                       label=f"{state} (n={int(mask.sum())})", zorder=3)


def _source_note(source: str) -> str:
    return "held-out test set" if source == "test" else "development OOF (exploratory_cv: not an independent test)"


def fig_pred_vs_actual(panels: Sequence[Mapping], per_page: int = 3) -> list[Figure]:
    """Predicted vs actual (y = x), marker by input coverage status. Tasks without a test set
    show the development out-of-fold predictions, labeled as such.

    Each panel: task_id, unit, predictions (rows of runs/all_targets/predictions.csv), source,
    mae (test_mae, or final_oof_mae without a test set; optional).
    """
    figs = []
    for page in chunks(panels, per_page):
        fig, axes = grid(len(page), 3)
        for ax, p in zip(axes, page, strict=True):
            frame = p["predictions"]
            _coverage_scatter(ax, frame["actual"], frame["predicted"], frame["coverage_status"])
            identity_line(ax, frame["actual"], frame["predicted"])
            mae = "" if p.get("mae") is None else f"; MAE {p['mae']:.3g}"
            ax.set_title(title_text(p["task_id"], p["unit"], len(frame), int(frame["group_id"].nunique()),
                                    f"{_source_note(p['source'])}{mae}"), fontsize=8)
            ax.set_xlabel(f"actual ({p['unit']})", fontsize=8)
            ax.set_ylabel(f"predicted ({p['unit']})", fontsize=8)
            ax.legend(fontsize=6)
        fig.suptitle("Predicted vs actual of the final models", fontsize=11)
        figs.append(fig)
    return figs


def fig_residuals(panels: Sequence[Mapping], per_page: int = 3) -> list[Figure]:
    """Residual (actual - predicted) vs predicted, marker by coverage status. Panels as fig_pred_vs_actual."""
    figs = []
    for page in chunks(panels, per_page):
        fig, axes = grid(len(page), 3)
        for ax, p in zip(axes, page, strict=True):
            frame = p["predictions"]
            _coverage_scatter(ax, frame["predicted"], frame["residual"], frame["coverage_status"])
            ax.axhline(0.0, color="black", lw=0.8, ls="--")
            ax.set_title(title_text(p["task_id"], p["unit"], len(frame), int(frame["group_id"].nunique()),
                                    _source_note(p["source"])), fontsize=8)
            ax.set_xlabel(f"predicted ({p['unit']})", fontsize=8)
            ax.set_ylabel(f"residual ({p['unit']})", fontsize=8)
            ax.legend(fontsize=6)
        fig.suptitle("Residuals of the final models", fontsize=11)
        figs.append(fig)
    return figs


def fig_locked_floor_test(panels: Sequence[Mapping], per_page: int = 3) -> list[Figure]:
    """Outer-fold MAE of the locked scheme and of the floor (boxes and points) with the test
    MAE of each (stars). Without a test set only the folds are shown.

    Each panel: task_id, unit, fold_records, floor_control, test_mae, floor_mae_test.
    """
    figs = []
    for page in chunks(panels, per_page):
        fig, axes = grid(len(page), 3)
        for ax, p in zip(axes, page, strict=True):
            records = p["fold_records"]
            locked = records.loc[flag(records["is_locked"])]
            floor = records.loc[records["scheme_id"].eq(_floor_id(p["floor_control"]))]
            series = [("baseline", floor, FLOOR_COLOR, p.get("floor_mae_test"))]
            if locked["scheme_id"].iloc[0] != _floor_id(p["floor_control"]):
                series.insert(0, ("final model", locked, LOCKED_COLOR, p.get("test_mae")))
            for i, (name, part, color, test) in enumerate(series, 1):
                values = part["mae"].to_numpy(float)
                box = ax.boxplot([values], positions=[i], widths=0.5, patch_artist=True, showfliers=False)
                box["boxes"][0].set_facecolor(color)
                box["boxes"][0].set_alpha(0.35)
                ax.scatter(np.full(len(values), i) + np.random.default_rng(0).uniform(-0.1, 0.1, len(values)), values,
                           s=10, color=color, lw=0, zorder=3)
                if test is not None and np.isfinite(test):
                    ax.scatter([i + 0.32], [test], marker="*", s=120, color=color, edgecolor="black", zorder=4,
                               label=f"test MAE ({name})")
            names = [f"{n}\n{part['scheme_id'].iloc[0]}" for n, part, _, _ in series]
            ax.set_xticks(range(1, len(series) + 1), names, fontsize=6)
            ax.set_ylabel(f"MAE ({p['unit']})", fontsize=8)
            extra = "boxes: outer folds; stars: test" if p.get("test_mae") is not None else "no test set (exploratory_cv)"
            ax.set_title(title_text(p["task_id"], p["unit"], extra=extra), fontsize=8)
            if p.get("test_mae") is not None:
                ax.legend(fontsize=6)
        fig.suptitle("Final model and baseline: outer-fold MAE and test MAE", fontsize=11)
        figs.append(fig)
    return figs


def _top_features(shap_global: pd.DataFrame, scheme_id: str, n: int) -> pd.DataFrame:
    part = shap_global.loc[shap_global["scheme_id"].eq(scheme_id)].sort_values("rank", kind="mergesort")
    return part.head(n)


def fig_shap_importance(panels: Sequence[Mapping], per_page: int = 3, n: int = 10) -> list[Figure]:
    """Global importance of the locked scheme: mean |SHAP| of the top 10 inputs with the range of
    the per-fold mean |SHAP| (out-of-fold, development records only).

    Each panel: task_id, unit, shap_global (tables/shap_global.csv), scheme_id.
    """
    figs = []
    for page in chunks(panels, per_page):
        fig, axes = grid(len(page), 3, panel=(4.6, 3.8))
        for ax, p in zip(axes, page, strict=True):
            top = _top_features(p["shap_global"], p["scheme_id"], n).iloc[::-1]
            if top.empty:
                empty_panel(ax, f"{p['task_id']}: no SHAP (final model is a baseline)")
                continue
            y = np.arange(len(top))
            low = top["mean_abs_shap"] - top["fold_mean_abs_min"]
            high = top["fold_mean_abs_max"] - top["mean_abs_shap"]
            ax.barh(y, top["mean_abs_shap"], color=MODEL_COLOR, alpha=0.8,
                    xerr=[low.clip(lower=0), high.clip(lower=0)], error_kw={"lw": 0.8, "capsize": 2})
            marks = ["" if pd.isna(c) or "element" not in str(c) else " †" for c in top["caution"]]
            ax.set_yticks(y, [f"{f}{m}" for f, m in zip(top["feature"], marks, strict=True)], fontsize=7)
            ax.set_xlabel(f"mean |SHAP| ({top['shap_unit'].iloc[0]})", fontsize=7)
            ax.set_title(title_text(p["task_id"], p["unit"], extra=f"{p['scheme_id']}; bars: fold min-max; "
                                    "† untestable / unlearned element"), fontsize=8)
        fig.suptitle("SHAP global importance (out-of-fold; association, not causal effect)", fontsize=10)
        figs.append(fig)
    return figs


def _beeswarm_offsets(values: np.ndarray, rng: np.random.Generator, width: float = 0.38) -> np.ndarray:
    if values.size < 2 or np.ptp(values) == 0:
        return rng.uniform(-width / 4, width / 4, values.size)
    counts, edges = np.histogram(values, bins=40)
    density = counts[np.clip(np.digitize(values, edges[1:-1]), 0, len(counts) - 1)] / counts.max()
    return rng.uniform(-1, 1, values.size) * width * density


def fig_shap_beeswarm(panels: Sequence[Mapping], per_page: int = 3, n: int = 10) -> list[Figure]:
    """Beeswarm of the out-of-fold SHAP values of the locked scheme's top inputs; color is the
    input value (rank within the input; grey for categorical inputs).

    Each panel: task_id, unit, shap_values (tables/shap_values.csv), shap_global, scheme_id.
    """
    from matplotlib import colormaps

    cmap = colormaps["coolwarm"]
    figs = []
    for page in chunks(panels, per_page):
        fig, axes = grid(len(page), 3, panel=(4.8, 4.0))
        for ax, p in zip(axes, page, strict=True):
            top = _top_features(p["shap_global"], p["scheme_id"], n)
            values = p["shap_values"]
            if top.empty or values.empty:
                empty_panel(ax, f"{p['task_id']}: no SHAP values")
                continue
            rng = np.random.default_rng(0)
            features = top["feature"].tolist()[::-1]
            for i, feature in enumerate(features):
                part = values.loc[values["feature"].eq(feature)]
                phi = part["shap_value"].to_numpy(float)
                x = pd.to_numeric(part["feature_value"], errors="coerce")
                if x.notna().any():
                    colors = cmap(x.rank(pct=True).fillna(0.5).to_numpy())
                else:
                    colors = GREY
                ax.scatter(phi, i + _beeswarm_offsets(phi, rng), s=6, c=colors, lw=0, alpha=0.8)
            ax.axvline(0.0, color="black", lw=0.6)
            ax.set_yticks(range(len(features)), features, fontsize=7)
            ax.set_xlabel(f"SHAP value ({top['shap_unit'].iloc[0]})", fontsize=7)
            n_records = int(values["record_id"].nunique())
            ax.set_title(title_text(p["task_id"], p["unit"], n_records, int(values["group_id"].nunique()),
                                    f"{p['scheme_id']}; color: low (blue) to high (red) input"), fontsize=8)
        fig.suptitle("SHAP beeswarm (out-of-fold, development records only)", fontsize=10)
        figs.append(fig)
    return figs


def fig_shap_dependence(panels: Sequence[Mapping], per_page: int = 3, n: int = 3) -> list[Figure]:
    """Dependence of SHAP on the input for the locked scheme's top 3 inputs. For element
    fractions, records without the element (x = 0) are grey; the title gives the number of
    development groups using the element.

    Each panel: task_id, unit, shap_values, shap_global, scheme_id.
    """
    figs = []
    for page in chunks(panels, per_page):
        fig, axes = grid(len(page) * n, n, panel=(3.4, 2.9))
        for r, p in enumerate(page):
            top = _top_features(p["shap_global"], p["scheme_id"], n)
            values = p["shap_values"]
            for c in range(n):
                ax = axes[r * n + c]
                if c >= len(top):
                    empty_panel(ax, f"{p['task_id']}: no SHAP for this rank")
                    continue
                row = top.iloc[c]
                part = values.loc[values["feature"].eq(row["feature"])]
                phi = part["shap_value"].to_numpy(float)
                title = f"{p['task_id']}: {row['feature']} (rank {int(row['rank'])})"
                if part["feature_value"].notna().any():
                    x = part["feature_value"].to_numpy(float)
                    if str(row["feature"]).startswith(("x_", "xcat_")):
                        used = x > 0
                        ax.scatter(x[~used], phi[~used], s=8, color=LIGHT_GREY, lw=0, label="x = 0")
                        ax.scatter(x[used], phi[used], s=8, color=MODEL_COLOR, lw=0, label="x > 0")
                        if pd.notna(row["n_dev_groups_using"]):
                            title += f"\ngroups using = {int(row['n_dev_groups_using'])}"
                        ax.legend(fontsize=6)
                    else:
                        ax.scatter(x, phi, s=8, color=MODEL_COLOR, lw=0)
                    ax.set_xlabel(row["feature"], fontsize=8)
                else:
                    cats = part["feature_category"].fillna("missing")
                    levels = sorted(cats.unique())
                    data = [phi[cats.eq(level).to_numpy()] for level in levels]
                    ax.boxplot(data, showfliers=False)
                    ax.set_xticks(range(1, len(levels) + 1), levels, fontsize=7)
                    ax.set_xlabel(row["feature"], fontsize=8)
                ax.axhline(0.0, color="black", lw=0.6)
                ax.set_ylabel(f"SHAP ({row['shap_unit']})", fontsize=6)
                ax.set_title(title, fontsize=8)
        fig.suptitle("SHAP dependence of the top 3 inputs (composition is closed: fractions sum to 1)", fontsize=10)
        figs.append(fig)
    return figs


def fig_shap_tree_agreement(panels: Sequence[Mapping], per_page: int = 3) -> list[Figure]:
    """Ranks of mean |SHAP| for the union of the top-5 inputs of RF, Extra Trees and LightGBM
    (comparison schemes); inputs high for all three are the more reliable findings.

    Each panel: task_id, unit, shap_global, comparison_ids ({"RF": id, "ExtraTrees": id, "LightGBM": id}).
    """
    from matplotlib import colormaps

    figs = []
    for page in chunks(panels, per_page):
        fig, axes = grid(len(page), 3, panel=(4.4, 3.8))
        for ax, p in zip(axes, page, strict=True):
            table, ids = p["shap_global"], p["comparison_ids"]
            names = [m for m in ("RF", "ExtraTrees", "LightGBM") if m in ids]
            ranks = {m: table.loc[table["scheme_id"].eq(ids[m])].set_index("feature")["rank"] for m in names}
            # ties in the mean rank are broken by name: set order depends on the hash seed of the run
            union = sorted({f for m in names for f in ranks[m].sort_values().index[:5]},
                           key=lambda f: (np.mean([ranks[m].get(f, 99) for m in names]), f))
            if not union:
                empty_panel(ax, f"{p['task_id']}: no tree comparison SHAP")
                continue
            matrix = np.array([[ranks[m].get(f, np.nan) for m in names] for f in union], dtype=float)
            ax.imshow(np.minimum(matrix, 15), cmap=colormaps["Blues_r"], vmin=1, vmax=15, aspect="auto")
            for i in range(len(union)):
                for j in range(len(names)):
                    value = matrix[i, j]
                    text = "-" if np.isnan(value) else f"{int(value)}"
                    color = "white" if not np.isnan(value) and value <= 6 else "black"
                    ax.text(j, i, text, ha="center", va="center", fontsize=7, color=color)
            ax.set_xticks(range(len(names)), [MODEL_LABELS.get(m, m) for m in names], fontsize=7)
            ax.set_yticks(range(len(union)), union, fontsize=7)
            ax.set_title(title_text(p["task_id"], p["unit"], extra="mean |SHAP| rank (1 = largest)"), fontsize=8)
        fig.suptitle("Agreement of the three tree models (union of top-5 inputs)", fontsize=10)
        figs.append(fig)
    return figs


# =================================================== 04 prediction


def fig_predictions(table: pd.DataFrame, units: Mapping[str, str], per_page: int = 3) -> list[Figure]:
    """Predicted value per alloy and task (GP with ± SD error bars) next to the base value used;
    marker shape by input coverage status. Tasks without any prediction are left out.

    `table`: the predict output (status, alloy_id, task_id, predicted, predicted_std, base_y,
    coverage_status).
    """
    done = table.loc[table["status"].eq("predicted")]
    tasks = list(dict.fromkeys(done["task_id"]))
    figs = []
    for page in chunks(tasks, per_page):
        fig, axes = grid(len(page), 3, panel=(4.6, 3.6))
        for ax, task_id in zip(axes, page, strict=True):
            part = done.loc[done["task_id"].eq(task_id)].reset_index(drop=True)
            x = np.arange(len(part))
            std = part["predicted_std"].to_numpy(float)
            if np.isfinite(std).any():
                ax.errorbar(x, part["predicted"], yerr=np.nan_to_num(std), fmt="none", ecolor=GREY, capsize=3, zorder=2)
            _coverage_scatter(ax, x, part["predicted"], part["coverage_status"], color=LOCKED_COLOR)
            base = part["base_y"].to_numpy(float)
            if np.isfinite(base).any():
                ax.scatter(x, base, s=40, facecolor="none", edgecolor="black", label="base value used", zorder=4)
            ax.set_xticks(x, part["alloy_id"], rotation=45, ha="right", fontsize=7)
            ax.set_ylabel(f"predicted ({units[task_id]})", fontsize=8)
            ax.set_title(title_text(task_id, units[task_id], extra=f"{len(part)} alloy(s) predicted"), fontsize=9)
            ax.legend(fontsize=6)
        fig.suptitle("Predictions of new alloys (not measurements; coverage is not a confidence level)", fontsize=10)
        figs.append(fig)
    return figs


# ======================================================= README figures


def fig_readme_split_sensitivity(tables: Mapping[str, pd.DataFrame]) -> Figure:
    """README figure 1: CV MAE of each split method relative to the composition-grouped CV, one
    row per task. Random KFold (hollow) is the leaky counterexample, for reference only."""
    tasks = [t for t, table in tables.items() if table is not None and not table.empty]
    fig, axes = grid(1, 1, panel=(6.2, 0.55 * max(len(tasks), 3) + 1.4))
    ax = axes[0]
    if not tasks:
        empty_panel(ax, "split sensitivity not available")
        return fig
    offsets = {"random": -0.2, "doi": 0.0, "comp_key+doi": 0.2}
    for i, task_id in enumerate(tasks):
        table = tables[task_id].set_index("method")
        for method, (marker, color, _) in SPLIT_MARKERS.items():
            if method in table.index and table.loc[method, "status"] == "done":
                ratio = float(table.loc[method, "ratio_to_comp_key"])
                face = "none" if color == "none" else color
                ax.scatter([ratio], [i + offsets[method]], marker=marker, s=60, facecolor=face,
                           edgecolor=MODEL_COLOR if color == "none" else color, lw=1.4, zorder=3)
    ax.axvline(1.0, color="black", lw=1)
    ax.set_yticks(range(len(tasks)), tasks)
    ax.invert_yaxis()
    ax.set_xlabel("CV MAE relative to composition-grouped CV (comp_key = 1.0)")
    handles = [Line2D([], [], ls="", marker=m, markersize=8, markerfacecolor="none" if c == "none" else c,
                      markeredgecolor=MODEL_COLOR if c == "none" else c, label=label)
               for m, c, label in SPLIT_MARKERS.values()]
    ax.legend(handles=handles, fontsize=8, loc="best")
    ax.set_title("How the split choice changes the estimate\nCV MAE by split method, relative to composition-grouped CV",
                 fontsize=10)
    return fig


def fig_readme_physics_baseline(predictions: pd.DataFrame | None, physics: pd.DataFrame | None,
                                source: str, base_mae: float | None, model_mae: float | None,
                                unit: str = "GPa") -> Figure:
    """README figure 3 for e_exp: (a) actual vs rule of mixtures, (b) actual vs the locked
    model on the same records (y = x), (c) CV MAE of the Base control, the best direct and the
    best delta / ratio schemes (error bars: fold SD). The MAEs are the recorded ones
    (base_mae_test / test_mae, or base_mae_oof / final_oof_mae without a test set)."""
    fig, axes = grid(3, 3, panel=(4.0, 3.6))
    if predictions is None or predictions.empty or physics is None or physics.empty:
        for ax in axes:
            empty_panel(ax, "e_exp results not available")
        return fig
    note = "test set" if source == "test" else "development OOF (exploratory_cv, not a test)"
    frame = predictions
    n, groups = len(frame), int(frame["group_id"].nunique())
    for ax, column, label, mae in ((axes[0], "base_y", "rule of mixtures d_e_rom", base_mae),
                                   (axes[1], "predicted", "final model", model_mae)):
        ax.scatter(frame["actual"], frame[column], s=20, color=FLOOR_COLOR if column == "base_y" else LOCKED_COLOR,
                   lw=0, alpha=0.85, zorder=3)
        identity_line(ax, frame["actual"], frame[column])
        ax.set_xlabel(f"measured E ({unit})")
        ax.set_ylabel(f"{label} ({unit})")
        extra = f"{label}: MAE {mae:.3g} {unit}" if mae is not None else label
        ax.set_title(title_text(f"({'a' if column == 'base_y' else 'b'}) {note}", None, n, groups, extra), fontsize=9)
    ax = axes[2]
    rows = physics.reset_index(drop=True)
    colors = [FLOOR_COLOR if r == "base_control" else MODEL_COLOR for r in rows["role"]]
    ax.bar(range(len(rows)), rows["cv_mae_mean"], yerr=rows["cv_mae_std"].fillna(0.0), color=colors, capsize=4)
    labels = [("physics baseline\n(rule of mixtures)" if r.role == "base_control" else
               f"best {MODE_LABELS.get(r.role.removeprefix('best_'), r.role)}\n{MODEL_LABELS.get(r.model, r.model)}")
              for r in rows.itertuples()]
    ax.set_xticks(range(len(rows)), labels, fontsize=7)
    ax.set_ylabel(f"CV MAE ({unit})")
    ax.set_title("(c) CV MAE: physics baseline vs ML\n(residual = measured - ROM, ratio = measured / ROM; bars: fold SD)",
                 fontsize=9)
    fig.suptitle("Physics baseline vs machine learning: e_exp (Young's modulus)", fontsize=11)
    return fig


# ===================================== parity and permutation importance

PARITY_TEST_COLOR = "#1f77b4"
PARITY_OOF_COLOR = "#a6a6a6"


def fig_parity(panels: Sequence[Mapping], ncols: int = 3) -> Figure:
    """README parity figure: predicted vs measured of the final model per task (2 x 3). Filled
    points: held-out test set; light hollow points: development out-of-fold predictions of the
    same model configuration (if saved). y = x. Titles carry the recorded test MAE and R², or for
    exploratory_cv tasks the development OOF values with a note. Nothing is recomputed.

    Each panel: task_id, unit, test (rows of predictions.csv with source test, may be None),
    oof (development_oof rows, may be None), mae, r2, source ("test" or "development_oof").
    """
    fig, axes = grid(len(panels), ncols, panel=(4.0, 3.7))
    for ax, p in zip(axes, panels, strict=True):
        test, oof = p.get("test"), p.get("oof")
        arrays = []
        if oof is not None and len(oof):
            ax.scatter(oof["actual"], oof["predicted"], s=14, facecolor="none", edgecolor=PARITY_OOF_COLOR, lw=0.8,
                       alpha=0.9, label=f"development OOF (n={len(oof)})", zorder=2)
            arrays += [oof["actual"], oof["predicted"]]
        if test is not None and len(test):
            ax.scatter(test["actual"], test["predicted"], s=18, color=PARITY_TEST_COLOR, lw=0, alpha=0.85,
                       label=f"test (n={len(test)})", zorder=3)
            arrays += [test["actual"], test["predicted"]]
        if not arrays:
            empty_panel(ax, f"{p['task_id']}: no saved predictions")
            continue
        identity_line(ax, *arrays)
        mae = "—" if p.get("mae") is None else f"{p['mae']:.3g}"
        r2 = "—" if p.get("r2") is None else f"{p['r2']:.2f}"
        if p.get("source") == "test":
            note = f"Test MAE {mae} {p['unit']}, Test R² {r2}"
        else:
            note = f"no test set (exploratory_cv): OOF only\nOOF MAE {mae} {p['unit']}, OOF R² {r2}"
        ax.set_title(f"{p['task_id']} ({p['unit']})\n{note}", fontsize=9)
        ax.set_xlabel(f"measured ({p['unit']})", fontsize=8)
        ax.set_ylabel(f"predicted ({p['unit']})", fontsize=8)
        ax.legend(fontsize=6, loc="upper left")
    fig.suptitle("Predicted vs measured, final models (filled: held-out test set; hollow: development out-of-fold)",
                 fontsize=11)
    return fig


def fig_perm_importance(panel: Mapping, n: int = 10) -> Figure:
    """Permutation importance of the top-n single columns of one task: MAE increase when the
    column is shuffled in each validation fold, mean ± SD over the main folds. Dark bars:
    mean - SD > 0 (interpreted); light bars: within one SD of zero. Labels carry the ALE
    direction of the top columns (↑ / ↓ / ~ non-monotonic / by level).

    Panel: task_id, unit, table (perm_importance.csv), scheme_label.
    """
    table = panel["table"]
    part = table.loc[table["kind"].eq("feature")].sort_values("rank", kind="mergesort").head(n).iloc[::-1]
    fig, axes = grid(1, 1, panel=(5.6, 0.32 * max(len(part), 4) + 1.4))
    ax = axes[0]
    if part.empty:
        empty_panel(ax, f"{panel['task_id']}: no permutation importance (final model is a baseline)")
        return fig
    _importance_bars(ax, part, [f"{name}{_direction_mark(d)}" for name, d in zip(part["name"], part["direction"],
                                                                                  strict=True)])
    ax.set_xlabel(f"MAE increase when shuffled ({panel['unit']}); mean ± SD over folds", fontsize=8)
    ax.set_title(f"{panel['task_id']} ({panel['unit']}): permutation importance, top {len(part)} single columns\n"
                 f"{panel.get('scheme_label', '')}; ↑/↓/~: ALE direction of the top columns", fontsize=9)
    return fig


def fig_perm_families(panel: Mapping, labels: Mapping[str, str]) -> Figure:
    """Permutation importance of the families of columns (shuffled together) of one task,
    mean ± SD over the main folds; dark bars have mean - SD > 0. Panel as fig_perm_importance."""
    table = panel["table"]
    part = table.loc[table["kind"].eq("family")].sort_values("rank", kind="mergesort").iloc[::-1]
    fig, axes = grid(1, 1, panel=(5.6, 0.42 * max(len(part), 3) + 1.4))
    ax = axes[0]
    if part.empty:
        empty_panel(ax, f"{panel['task_id']}: no permutation importance (final model is a baseline)")
        return fig
    _importance_bars(ax, part, [f"{labels.get(f, f)} [{int(c)}]" for f, c in zip(part["name"], part["n_columns"],
                                                                                   strict=True)])
    ax.set_xlabel(f"MAE increase when the family is shuffled ({panel['unit']}); mean ± SD over folds", fontsize=8)
    ax.set_title(f"{panel['task_id']} ({panel['unit']}): grouped permutation importance\n"
                 f"{panel.get('scheme_label', '')}; [n] = columns in the family", fontsize=9)
    return fig


def _direction_mark(direction) -> str:
    return {"increasing": " ↑", "decreasing": " ↓", "non-monotonic": " ~", "categorical": " (by level)",
            "flat": " (flat)"}.get(direction if isinstance(direction, str) else "", "")


def _importance_bars(ax, part: pd.DataFrame, labels: Sequence[str]) -> None:
    y = np.arange(len(part))
    positive = flag(part["positive"]).to_numpy()
    colors = [MODEL_COLOR if ok else LIGHT_GREY for ok in positive]
    ax.barh(y, part["mean"].to_numpy(float), xerr=part["sd"].fillna(0.0).to_numpy(float), color=colors,
            error_kw={"lw": 0.8, "capsize": 2})
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_yticks(y, labels, fontsize=7)
    ax.legend(handles=[Line2D([], [], ls="", marker="s", color=MODEL_COLOR, label="mean - SD > 0 (interpreted)"),
                       Line2D([], [], ls="", marker="s", color=LIGHT_GREY, label="within one SD of zero")],
              fontsize=7, loc="lower right")


# ============================================ retrospective BO

BO_COLORS = {"random": "#7f7f7f", "gp_mean": "#1f77b4", "gp_qlognei": "#d62728", "rule_al": "#2ca02c",
             "rule_low_vec": "#9467bd", "et_mean": "#ff7f0e"}
BO_LABELS = {"random": "random (baseline)", "gp_mean": "GP mean (exploit only)", "gp_qlognei": "GP + qLogNEI (BO)",
             "rule_al": "rule: highest Al first (post-hoc)", "rule_low_vec": "rule: lowest VEC first (post-hoc)",
             "et_mean": "Extra Trees mean (post-hoc)"}


def _bo_label(strategy: str) -> str:
    return BO_LABELS.get(strategy, strategy)


def fig_bo_retrospective(curves: pd.DataFrame | None, analytic: pd.DataFrame | None, *, strategies: Sequence[str],
                         n_init: int, threshold: float, y_max: float, n_candidates: int, n_top: int, n_seeds: int,
                         task_id: str, unit: str, fixed: str) -> Figure:
    """Selection-simulation figure (linked from Finding 3): (a) mean n_top_found(n) per strategy with the interquartile band over
    seeds and the analytic expectation of random selection (dashed); (b) median best_so_far(n)
    with quartiles, the target threshold and the pool maximum. `curves` comes from
    bo_sim.curve_table; `analytic` has the columns n and n_top_found."""
    fig, axes = grid(2, 2, panel=(5.0, 3.9))
    ax_a, ax_b = axes
    if curves is None or curves.empty:
        for ax in axes:
            empty_panel(ax, "BO simulation results not available")
        return fig
    for name in strategies:
        c = curves.loc[curves["strategy"].eq(name)].sort_values("n")
        if c.empty:
            continue
        color = BO_COLORS.get(name, MODEL_COLOR)
        ax_a.plot(c["n"], c["n_top_found_mean"], color=color, lw=1.8, label=_bo_label(name), zorder=3)
        ax_a.fill_between(c["n"], c["n_top_found_q25"], c["n_top_found_q75"], color=color, alpha=0.13, lw=0, zorder=2)
        ax_b.plot(c["n"], c["best_so_far_median"], color=color, lw=1.8, label=_bo_label(name), zorder=3)
        ax_b.fill_between(c["n"], c["best_so_far_q25"], c["best_so_far_q75"], color=color, alpha=0.13, lw=0, zorder=2)
    if analytic is not None and not analytic.empty:
        ax_a.plot(analytic["n"], analytic["n_top_found"], color="black", lw=1.1, ls="--",
                  label="random, analytic expectation", zorder=4)
    for ax in axes:
        ax.axvline(n_init, color=GREY, lw=0.9, ls=":", zorder=1)
        ax.set_xlabel("experiments n")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax_a.text(n_init, 0.98, " end of initial\n random designs", transform=ax_a.get_xaxis_transform(), fontsize=7,
              color="#555555", va="top", ha="left")
    ax_a.set_ylabel(f"top-{n_top} compositions found (mean over seeds)")
    ax_a.set_title("(a) targets found; band: interquartile range over seeds", fontsize=9)
    ax_a.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 0.88))
    ax_b.axhline(threshold, color="black", lw=1.0, ls="--", label=f"target threshold ({threshold:.4g} {unit})")
    ax_b.axhline(y_max, color="black", lw=0.8, ls=":", label=f"pool maximum ({y_max:.4g} {unit})")
    ax_b.set_ylabel(f"best value so far ({unit}, median over seeds)")
    ax_b.set_title("(b) best value found; band: interquartile range over seeds", fontsize=9)
    ax_b.legend(fontsize=7, loc="lower right")
    fig.suptitle(f"Retrospective candidate selection: {task_id} ({fixed}) | N={n_candidates}, top={n_top}, seeds={n_seeds}",
                 fontsize=11)
    return fig


def fig_bo_pool_distribution(pool: pd.DataFrame | None, threshold: float | None, *, task_id: str, unit: str,
                             fixed: str) -> Figure:
    """Candidate values (y_oracle) with the target threshold; targets in red."""
    fig, axes = grid(1, 1, panel=(6.2, 3.6))
    ax = axes[0]
    if pool is None or pool.empty or threshold is None:
        empty_panel(ax, "BO candidate pool not available")
        return fig
    y = pool["y_oracle"].to_numpy(dtype=float)
    top = flag(pool["is_top"]).to_numpy()
    bins = np.histogram_bin_edges(y, bins=30)
    ax.hist(y[~top], bins=bins, color=MODEL_COLOR, alpha=0.75, label="other candidates")
    ax.hist(y[top], bins=bins, color=LOCKED_COLOR, alpha=0.9, label="targets (top set)")
    ax.axvline(threshold, color="black", lw=1.0, ls="--", label=f"threshold {threshold:.4g} {unit}")
    ax.set_xlabel(f"candidate value y_oracle ({unit}, median of the records)")
    ax.set_ylabel("candidates")
    ax.legend(fontsize=8)
    ax.set_title(f"BO candidate pool: {task_id} ({fixed}) | N={len(y)}, top={int(top.sum())}", fontsize=10)
    return fig


def fig_bo_paired(paired: pd.DataFrame | None, *, budget: int, reference: str = "random") -> Figure:
    """Paired difference d = n_top_found(strategy) - n_top_found(reference) at the budget, per seed
    (same initial designs); one panel per other strategy."""
    paired = None if paired is None else paired.loc[paired["reference"].eq(reference)]
    names = [] if paired is None or paired.empty else list(dict.fromkeys(paired["strategy"]))
    fig, axes = grid(max(len(names), 1), 2, panel=(4.3, 3.3))
    if not names:
        empty_panel(axes[0], f"paired comparison not available (needs {reference} and another strategy)")
        return fig
    values = np.arange(int(min(paired["d"].min(), 0)), int(max(paired["d"].max(), 0)) + 1)
    top = int(paired.groupby("strategy")["d"].value_counts().max())
    for ax, name in zip(axes, names):
        d = paired.loc[paired["strategy"].eq(name), "d"].to_numpy(dtype=int)
        counts = [int((d == v).sum()) for v in values]
        colors = [LOCKED_COLOR if v > 0 else (GREY if v == 0 else MODEL_COLOR) for v in values]
        ax.bar(values, counts, color=colors, width=0.8)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xticks(values)
        ax.set_ylim(0, top * 1.08)                       # same scale in every panel
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel(f"d = targets found by {name} minus by {reference} (n={budget})", fontsize=8)
        ax.set_ylabel("seeds")
        ax.set_title(f"{_bo_label(name)}\nd>0: {int((d > 0).sum())}, d=0: {int((d == 0).sum())}, "
                     f"d<0: {int((d < 0).sum())} of {d.size} seeds", fontsize=9)
    fig.suptitle(f"Paired comparison with {_bo_label(reference)} (same initial designs per seed)", fontsize=10)
    return fig


def fig_bo_lengthscales(hyper: pd.DataFrame | None, strategy: str = "gp_qlognei") -> Figure:
    """GP lengthscale per feature at the last search step of each seed (inputs scaled to [0, 1];
    shorter = the surrogate is more sensitive along that feature). Association, not causation."""
    h = None if hyper is None else hyper.loc[hyper["strategy"].eq(strategy)]
    features = [] if h is None or h.empty else list(h.groupby("feature")["lengthscale"].median().sort_values().index)
    fig, axes = grid(1, 1, panel=(6.4, 0.32 * max(len(features), 4) + 1.5))
    ax = axes[0]
    if not features:
        empty_panel(ax, f"lengthscales of {strategy} not available")
        return fig
    data = [h.loc[h["feature"].eq(f), "lengthscale"].to_numpy(dtype=float) for f in features]
    ax.boxplot(data, widths=0.55, showfliers=False, medianprops={"color": LOCKED_COLOR}, boxprops={"color": GREY},
               whiskerprops={"color": GREY}, capprops={"color": GREY}, **_horizontal(ax))
    rng = np.random.default_rng(0)                       # jitter only
    for i, values in enumerate(data, 1):
        ax.scatter(values, i + rng.uniform(-0.15, 0.15, values.size), s=10, color=MODEL_COLOR, alpha=0.6, lw=0,
                   zorder=3)
    ax.set_yticks(range(1, len(features) + 1), features, fontsize=8)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("lengthscale (inputs scaled to [0, 1]; shorter = more sensitive)")
    ax.set_title(f"{_bo_label(strategy)}: ARD lengthscales at the last step | seeds={h['seed'].nunique()}\n"
                 "association in the surrogate model, not causation", fontsize=9)
    return fig


# ------------------------------------------------------- external validation (EV1)

EXTERNAL_SET_LABELS = {"P": "P: new compositions", "S": "S: new elements (dictionary extension)",
                       "K": "K: compositions known from the literature"}
EXTERNAL_MAE_COLORS = {"locked model": LOCKED_COLOR}


def _external_parity_panel(ax, alloys: pd.DataFrame, main: Sequence[str], unit: str) -> None:
    """Predicted vs measured per external composition: the main analysis set filled, S hollow, K as
    crosses (a set in the main set is drawn filled); y = x."""
    shown = alloys.loc[alloys["predicted"].notna()] if alloys is not None else None
    if shown is None or shown.empty:
        empty_panel(ax, "no external prediction")
        return
    arrays = [shown["y_ext"], shown["predicted"]]
    for name in ("P", "S", "K"):
        part = shown.loc[shown["set"].eq(name)]
        if part.empty:
            continue
        label = f"{EXTERNAL_SET_LABELS[name]} (n={len(part)})"
        if name in main:
            ax.scatter(part["y_ext"], part["predicted"], s=22, color=MODEL_COLOR, lw=0, alpha=0.85, label=label,
                       zorder=3)
        elif name == "S":
            ax.scatter(part["y_ext"], part["predicted"], s=24, facecolor="none", edgecolor=MODEL_COLOR, lw=0.9,
                       label=label, zorder=3)
        else:
            ax.scatter(part["y_ext"], part["predicted"], s=26, marker="x", color=GREY, lw=1.0, label=label, zorder=2)
    identity_line(ax, *arrays)
    ax.set_xlabel(f"measured ({unit})", fontsize=8)
    ax.set_ylabel(f"predicted by the locked model ({unit})", fontsize=8)
    ax.legend(fontsize=6, loc="upper left")


def fig_external_parity(alloys: pd.DataFrame | None, main: Sequence[str], unit: str) -> Figure:
    """figures/07_external/parity.png: predicted vs measured for the external compositions."""
    fig, axes = grid(1, 1, panel=(5.0, 4.4))
    _external_parity_panel(axes[0], alloys, main, unit)
    axes[0].set_title(f"External validation: locked model vs one laboratory\nmain set {' + '.join(main)} filled",
                      fontsize=9)
    return fig


def fig_external_errors(alloys: pd.DataFrame | None, unit: str) -> Figure:
    """figures/07_external/errors_by_coverage.png: absolute errors of the new compositions (P and S) by
    coverage status, one point per composition, with the median."""
    fig, axes = grid(1, 1, panel=(5.4, 3.6))
    ax = axes[0]
    new = None if alloys is None else alloys.loc[alloys["set"].isin(("P", "S")) & alloys["abs_error"].notna()]
    if new is None or new.empty:
        empty_panel(ax, "no new composition predicted")
        return fig
    states = list(COVERAGE_MARKERS)
    rng = np.random.default_rng(0)                       # jitter only
    for i, status in enumerate(states):
        values = new.loc[new["coverage_status"].astype(str).eq(status), "abs_error"].to_numpy(dtype=float)
        if not values.size:
            continue
        ax.scatter(i + rng.uniform(-0.15, 0.15, values.size), values, s=18, marker=COVERAGE_MARKERS[status],
                   color=MODEL_COLOR, alpha=0.7, lw=0, zorder=3)
        ax.plot([i - 0.28, i + 0.28], [np.median(values)] * 2, color=LOCKED_COLOR, lw=1.6, zorder=4)
    counts = [int(new["coverage_status"].astype(str).eq(s).sum()) for s in states]
    ax.set_xticks(range(len(states)), [f"{s}\n(n={n})" for s, n in zip(states, counts, strict=True)], fontsize=8)
    ax.set_xlim(-0.6, len(states) - 0.4)
    ax.set_ylabel(f"absolute error ({unit})", fontsize=8)
    ax.set_title("External validation: absolute error by coverage status (new compositions, P and S)\n"
                 "red line: median", fontsize=9)
    return fig


def fig_external_validation(alloys: pd.DataFrame | None, main: Sequence[str], maes: Sequence[Mapping],
                            cv_mae: float, strict_mae: float, unit: str) -> Figure:
    """README figure 4: (a) predicted vs measured; (b) MAE of the locked model and the three trivial
    predictions on the main set with 95% bootstrap intervals, with the composition-grouped CV MAE and
    the expectation registered in advance (composition-and-publication CV) as vertical lines."""
    fig, axes = grid(2, 2, panel=(4.6, 4.0))
    _external_parity_panel(axes[0], alloys, main, unit)
    axes[0].set_title("(a) Predicted vs measured", fontsize=9)
    ax = axes[1]
    rows = [m for m in maes if m.get("mae") is not None]
    if not rows:
        empty_panel(ax, "no MAE")
    else:
        y = np.arange(len(rows))
        for i, m in enumerate(rows):
            color = EXTERNAL_MAE_COLORS.get(m["label"], GREY)
            low, high = m.get("lower"), m.get("upper")
            if low is not None and high is not None:
                ax.plot([low, high], [i, i], color=color, lw=2.0, solid_capstyle="butt", zorder=2)
            ax.scatter([m["mae"]], [i], s=36, color=color, zorder=3)
        ax.axvline(cv_mae, color="black", lw=0.9, ls="--", label=f"composition-grouped CV ({cv_mae:.3g})")
        ax.axvline(strict_mae, color="black", lw=0.9, ls=":",
                   label=f"registered expectation ({strict_mae:.3g})")
        ax.set_yticks(y, [m["label"] for m in rows], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel(f"MAE on the main set ({unit}); bars: 95% bootstrap interval", fontsize=8)
        ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2,
                  frameon=False)                       # below the axes: never over an interval
    ax.set_title("(b) Model vs trivial predictions", fontsize=9)
    fig.suptitle(f"External validation (EV1): one independent laboratory, main set {' + '.join(main)}", fontsize=10)
    return fig


def fig_joint_residuals(panels: Sequence[Mapping]) -> Figure:
    """figures/08_joint/residual_pairs.png: one panel per joint pair, the residual (actual - predicted) of the
    first task (yield strength) against that of the second, reference lines at 0; development OOF filled,
    test hollow. Each panel: pair, tasks, units, rows (rows of joint_pairs.csv)."""
    panels = list(panels)
    fig, axes = grid(max(len(panels), 1), max(len(panels), 1), panel=(4.4, 4.0))
    if not panels:
        empty_panel(axes[0], "no joint pair evaluated")
        return fig
    for ax, p in zip(axes, panels, strict=False):
        rows = p["rows"]
        dev, test = rows.loc[rows["side"].eq("development")], rows.loc[rows["side"].eq("test")]
        ax.axhline(0, color=GREY, lw=0.8, zorder=1)
        ax.axvline(0, color=GREY, lw=0.8, zorder=1)
        ax.scatter(dev["residual_a"], dev["residual_b"], s=14, color=MODEL_COLOR, alpha=0.7, lw=0, zorder=3,
                   label=f"development OOF (n={len(dev)})")
        if len(test):
            ax.scatter(test["residual_a"], test["residual_b"], s=18, facecolors="none", edgecolors=LOCKED_COLOR,
                       lw=0.9, zorder=4, label=f"test (n={len(test)})")
        a, b = p["tasks"]
        ua, ub = p["units"]
        ax.set_xlabel(f"residual of {a} ({ua})", fontsize=8)
        ax.set_ylabel(f"residual of {b} ({ub})", fontsize=8)
        ax.set_title(f"{p['pair']}: {a} vs {b}", fontsize=9)
        ax.legend(fontsize=7, loc="best", frameon=False)
    return fig
