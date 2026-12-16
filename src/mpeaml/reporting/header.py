"""The provenance header and section helpers shared by every report."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from .. import SPEC_VERSION
from .text import code, missing, PRODUCTION_CONFIG, tx
from .results import Results


SPEC_VERSION_DOC = "../docs/development.md#spec_version"   # from reports/


def unique(values: Iterable) -> list:
    return list(dict.fromkeys(v for v in values if not missing(v)))


def provenance(results: Results, step: str) -> dict:
    """Provenance of the results a report summarizes: prepare (task.json), train
    (selection.json), evaluate (deliverables.json), bo, posthoc or external (their records)."""
    tasks = results.selected()
    if step == "data":
        sources = [t.info for t in tasks if t.info]
        config = unique(s["config"].get("config_name") for s in sources)
        commits = unique(s.get("code_commit") for s in sources)
        created = unique(s.get("created_at") for s in sources)
        run_id = None
    elif step == "selection":
        sources = [t.selection for t in tasks if t.selection]
        config = unique(s.get("config_name") for s in sources)
        commits = unique(s.get("code_commit") for s in sources)
        created = unique(s.get("created_at") for s in sources)
        run_id = None
    elif step == "posthoc":
        record = results.posthoc or {}
        config = unique([record.get("config_name") if record else results.cfg["config_name"]])
        commits = unique([record.get("code_commit")])
        created = unique([record.get("created_at")])
        run_id = record.get("run_id")
    elif step == "external":
        record = (results.external.record if results.external else None) or {}
        config = unique([record.get("config_name") if record else results.cfg["config_name"]])
        commits = unique([record.get("code_commit")])
        created = unique([record.get("created_at")])
        run_id = record.get("run_id")
    elif step == "joint":
        record = (results.joint.record if results.joint else None) or {}
        config = unique([record.get("config_name") if record else results.cfg["config_name"]])
        commits = unique([record.get("code_commit")])
        created = unique([record.get("created_at")])
        run_id = record.get("run_id")
    elif step == "bo":
        record = (results.bo.record if results.bo else None) or {}
        # without a BO record the report itself is the only output: show the config it was made with
        config = unique([record.get("config_name") if record else results.cfg["config_name"]])
        commits = unique([record.get("code_commit")])
        created = unique([record.get("created_at")])
        run_id = record.get("run_id")
    else:
        d = results.deliverables or {}
        config = unique([d.get("config_name")])
        commits = unique([d.get("code_commit")])
        created = unique([d.get("created_at")])
        run_id = d.get("run_id")
    if len(created) > 2:
        created = [f"{min(created)} to {max(created)}"]
    if step == "prediction" and results.predictions is not None and len(results.predictions):
        created += [f"predictions {v}" for v in unique(results.predictions["created_at"])]
    return {"config": config, "code_commit": commits, "created": created, "run_id": run_id,
            "data_commit": results.cfg["data"]["commit"]}


def header(results: Results, title: str, step: str, created_at: str, report_commit: str | None) -> list[str]:
    """Report header: spec_version, config, code_commit, data_commit, run_id, dates."""
    p = provenance(results, step)
    unrecorded = "unrecorded"
    commits = ", ".join(f"`{c}`" for c in p["code_commit"]) or "unrecorded (run outside a git repository)"
    configs = ", ".join(f"`{c}`" for c in p["config"]) or unrecorded
    lines = [
        f"# {tx(title)}",
        "",
        f"- [spec_version]({SPEC_VERSION_DOC}): `{SPEC_VERSION}`",
        f"- Config: {configs}",
        f"- code_commit (code that made the results): {commits}",
        f"- data_commit: `{p['data_commit']}`",
    ]
    if step not in ("data", "selection"):
        which = step if step in ("bo", "posthoc", "external", "joint") else "evaluate"
        lines.append(f"- run_id ({which}): {code(p['run_id'])}")
    created = ", ".join(p["created"]) or unrecorded
    report_code = code(report_commit) if report_commit else unrecorded
    tasks = ", ".join(f"`{t}`" for t in results.task_ids)
    lines += [
        f"- Results created (UTC): {created}",
        f"- Report created (UTC): {created_at} (code_commit {report_code})",
        f"- Tasks: {tasks}",
        "",
    ]
    if any(c != PRODUCTION_CONFIG for c in p["config"]):
        names = "`, `".join(p["config"])
        lines += [(f"> **Note:** these results were made with the `{names}` config and must not be committed. "
                    f"Committed results are made with `configs/{PRODUCTION_CONFIG}.yaml`."), ""]
    stale = [f"`{t.task_id}`: {s}" for t in results.selected() for s in t.stale]
    if step == "bo" and results.bo is not None:
        stale += [f"BO: {s}" for s in results.bo.stale]
    if step == "posthoc":
        stale += [f"post-hoc: {s}" for s in results.posthoc_stale]
    if step == "external" and results.external is not None:
        stale += [f"external: {s}" for s in results.external.stale]
    if step == "joint" and results.joint is not None:
        stale += [f"joint: {s}" for s in results.joint.stale]
    if stale:
        lines += ["> Files from older runs were not read: " + "; ".join(stale), ""]
    return lines


def section(title, body: Sequence[str] | str) -> list[str]:
    """'## title' (plain text or a (ja, en) pair) and the body."""
    body = [body] if isinstance(body, str) else list(body)
    return [f"## {tx(title)}", "", *body, ""]
