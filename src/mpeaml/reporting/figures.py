"""Figure inputs: the data that `mpeaml.plots` draws, shared by `report` and the notebooks."""

from __future__ import annotations

import pandas as pd

from .text import code, dec, integer, MISSING, num, scheme_text, share
from .results import Results, TaskResult
from .evaluation import importance_ready
from .readme import final_model_text


def task_frames(results: Results, dev_only: bool = False) -> dict[str, pd.DataFrame]:
    """dataset.csv of the prepared tasks (development records only with dev_only)."""
    out = {}
    for t in results.selected(lambda t: t.prepared):
        frame = t.dev() if dev_only else t.dataset()
        if frame is not None and (not dev_only or t.ready):
            out[t.task_id] = frame
    return out


def phase_map(results: Results) -> pd.Series:
    records = results.records()
    return pd.Series(dtype=object) if records is None else records.set_index("record_id")["phase_class"]


def al_fraction(results: Results) -> dict[str, float]:
    elements = results.record_elements()
    if elements is None:
        return {}
    al = elements.loc[elements["element"].eq("Al")]
    return dict(zip(al["record_id"], al["fraction"].astype(float), strict=True))


def tensile_records(results: Results) -> pd.DataFrame:
    """Tensile records with both ys > 0 and elongation >= 0 (A6)."""
    records = results.records()
    if records is None:
        return pd.DataFrame(columns=["ys", "elongation", "processing", "comp_key"])
    ok = records["test_type"].eq("T") & records["ys"].gt(0) & records["elongation"].ge(0)
    return records.loc[ok & records["composition_valid"].astype(str).eq("True")].reset_index(drop=True)


def _dev_common(t: TaskResult) -> dict:
    s = t.selection
    return {"task_id": t.task_id, "unit": t.unit, "floor_control": s["floor_control"],
            "n_dev_records": s["n_dev_records"], "n_dev_groups": s["n_dev_groups"]}


def outer_fold_panels(results: Results) -> list[dict]:
    return [{**_dev_common(t), "fold_records": t.table("fold_records")} for t in results.trained]


def tree_panels(results: Results) -> list[dict]:
    return [{**_dev_common(t), "fold_records": t.table("fold_records"), "tree_comparison": t.table("tree_comparison")}
            for t in results.trained]


def selection_stability_panels(results: Results) -> list[dict]:
    return [{**_dev_common(t), "selection_stability": t.table("selection_stability")} for t in results.trained]


def learning_curve_panels(results: Results) -> list[dict]:
    out = []
    for t in results.trained:
        summary = t.selection["diagnostics"].get("learning_curve") or {}
        out.append({**_dev_common(t), "learning_curve": t.table("learning_curve"), "status": summary.get("status"),
                    "note": summary.get("note")})
    return out


def final_oof_panels(results: Results) -> list[dict]:
    out = []
    for t in results.trained:
        dev = t.dev()
        layer2 = (t.evaluation or {}).get("layer2") or {}
        out.append({**_dev_common(t), "final_oof": t.table("final_oof"), "mae": layer2.get("final_oof_mae"),
                    "systems": dict(zip(dev["record_id"], dev["system_key"], strict=True)) if dev is not None else {}})
    return out


def group_mae_panels(results: Results) -> list[dict]:
    return [{**_dev_common(t), "group_mae": t.table("group_mae"),
             "n_improved": ((t.evaluation or {}).get("development_groups") or {}).get("n_groups_improved")}
            for t in results.trained]


def split_panels(results: Results) -> list[dict]:
    return [{**_dev_common(t), "split_sensitivity": t.table("split_sensitivity")} for t in results.trained]


def evaluated_predictions(results: Results, t: TaskResult) -> tuple[pd.DataFrame | None, str]:
    """Test predictions, or the development OOF predictions for exploratory_cv tasks."""
    table = results.all_predictions()
    source = "test" if t.has_test else "development_oof"
    if table is None:
        return None, source
    part = table.loc[table["task_id"].eq(t.task_id) & table["prediction_source"].eq(source)]
    return part.reset_index(drop=True), source


def prediction_panels(results: Results) -> list[dict]:
    out = []
    for t in results.evaluated:
        frame, source = evaluated_predictions(results, t)
        if frame is None or frame.empty:
            continue
        mae = t.evaluation["layer1"]["test_mae"] if source == "test" else t.evaluation["layer2"]["final_oof_mae"]
        out.append({"task_id": t.task_id, "unit": t.unit, "predictions": frame, "source": source, "mae": mae})
    return out


def locked_floor_panels(results: Results) -> list[dict]:
    out = []
    for t in results.evaluated:
        l1 = t.evaluation["layer1"]
        out.append({**_dev_common(t), "fold_records": t.table("fold_records"), "test_mae": l1.get("test_mae"),
                    "floor_mae_test": l1.get("floor_mae_test")})
    return out


def shap_panels(results: Results) -> list[dict]:
    out = []
    for t in results.evaluated:
        shap = t.evaluation["shap"]
        out.append({"task_id": t.task_id, "unit": t.unit, "scheme_id": shap["locked_scheme_id"],
                    "shap_global": t.table("shap_global"), "shap_values": t.table("shap_values"),
                    "comparison_ids": shap["comparison_ids"], "status": shap["status"]})
    return out


def parity_panels(results: Results) -> list[dict]:
    """README parity figure: saved test and development OOF predictions per evaluated task, with
    the recorded test MAE / R² (or OOF MAE / R² for exploratory_cv tasks). Nothing is recomputed."""
    table = results.all_predictions()
    out = []
    for t in results.evaluated:
        part = None if table is None else table.loc[table["task_id"].eq(t.task_id)]
        test = None if part is None else part.loc[part["prediction_source"].eq("test")].reset_index(drop=True)
        oof = None if part is None else part.loc[part["prediction_source"].eq("development_oof")].reset_index(drop=True)
        if t.has_test:
            mae, r2, source = t.evaluation["layer1"]["test_mae"], t.evaluation["layer1"]["test_r2"], "test"
        else:
            mae, r2, source = t.evaluation["layer2"]["final_oof_mae"], t.selection["cv_metrics"]["oof_r2"], "development_oof"
        out.append({"task_id": t.task_id, "unit": t.unit, "test": test if t.has_test else None, "oof": oof,
                    "mae": mae, "r2": r2, "source": source})
    return out


def importance_panels(results: Results) -> list[dict]:
    """Per-task inputs of the permutation importance figures."""
    out = []
    for t in results.evaluated:
        if not importance_ready(t):
            continue
        out.append({"task_id": t.task_id, "unit": t.unit, "table": t.table("perm_importance"),
                    "scheme_label": f"final model: {final_model_text(t)}"})
    return out


def readme_split_tables(results: Results) -> dict[str, pd.DataFrame]:
    return {t.task_id: t.table("split_sensitivity") for t in results.trained}


def readme_physics_inputs(results: Results) -> dict:
    """Inputs of README figure 3 (e_exp): predictions, physics table, source and recorded MAEs."""
    t = results.tasks.get("e_exp")
    if t is None or not t.evaluated:
        return {"predictions": None, "physics": None, "source": "test", "base_mae": None, "model_mae": None}
    frame, source = evaluated_predictions(results, t)
    if source == "test":
        base_mae, model_mae = t.evaluation["layer1"]["base_mae_test"], t.evaluation["layer1"]["test_mae"]
    else:
        base_mae, model_mae = t.evaluation["layer2"]["base_mae_oof"], t.evaluation["layer2"]["final_oof_mae"]
    return {"predictions": frame, "physics": t.table("physics_base_comparison"), "source": source,
            "base_mae": base_mae, "model_mae": model_mae}


def composition_size_rows(results: Results) -> list[dict]:
    """Records per composition (comp_key) of each prepared task, for notebook 00: compositions
    with more than one record, the share of records in them and the largest composition."""
    from ..plots import composition_sizes

    rows = []
    for t in results.selected(lambda t: t.prepared):
        data = t.dataset()
        if data is None or data.empty:
            continue
        sizes = composition_sizes(data)
        shared = sizes[sizes >= 2]
        largest = data.loc[data["comp_key"].eq(sizes.index[0])]
        rows.append({
            "task_id": code(t.task_id), "n_records": integer(len(data)), "n_compositions": integer(len(sizes)),
            "shared": f"{len(shared)} ({share(len(shared) / len(sizes))})",
            "records_shared": share(shared.sum() / sizes.sum()),
            "largest": f"{largest['system_key'].iloc[0]}: {len(largest)} records, {largest['doi'].nunique()} publications",
        })
    return rows


SPLIT_METHODS = (("random", "random"), ("comp_key", "comp_key"), ("doi", "doi"), ("strict", "comp_key+doi"))


def split_method_rows(results: Results) -> list[dict]:
    """Split-method sensitivity of each trained task as recorded by train (notebook 00): the
    CV MAE of every method with its ratio to the composition-grouped CV in parentheses."""
    rows = []
    for t in results.trained:
        table = t.table("split_sensitivity")
        if table is None or table.empty:
            rows.append({"task_id": code(t.task_id), "scheme": "not diagnosed (split_sensitivity: false)"})
            continue
        by_method = table.set_index("method")
        row = {"task_id": code(t.task_id), "unit": t.unit, "scheme": scheme_text(table["scheme_id"].iloc[0]),
               "k": integer(table["n_folds"].max())}
        for key, method in SPLIT_METHODS:
            if method not in by_method.index:
                row[key] = MISSING
                continue
            r = by_method.loc[method]
            row[key] = f"{num(r['mae'])} ({dec(r['ratio_to_comp_key'])})" if r["status"] == "done" else f"not run: {r['status']}"
        if "comp_key+doi" in by_method.index:
            r = by_method.loc["comp_key+doi"]
            row["strict_groups"] = f"{integer(r['n_groups'])} / {share(r['largest_group_share'])}"
        rows.append(row)
    return rows


SPLIT_METHOD_COLUMNS = (
    ("task_id", "task_id"), ("unit", "unit"), ("scheme", "fixed scheme"), ("k", "K"),
    ("random", "random KFold (counterexample)"), ("comp_key", "comp_key (main folds)"), ("doi", "doi"),
    ("strict", "comp_key+doi (strict)"), ("strict_groups", "strict groups / largest share"),
)


COMPOSITION_SIZE_COLUMNS = (
    ("task_id", "task_id"), ("n_records", "records"), ("n_compositions", "compositions"),
    ("shared", "compositions with 2+ records (share)"), ("records_shared", "share of records in them"),
    ("largest", "composition with most records (element set: records, publications)"),
)
