"""Compare the 'All steps at a glance' table of two reports/summary.md files on the columns that must not
change in a re-run: task_id, records / groups, selected scheme, CV MAE ± SD and test MAE. Exit 1 on any
difference (docs/development.md, Joint evaluation)."""

import sys

COLUMNS = ("task_id", "records / groups", "selected scheme", "CV MAE ± SD", "test MAE")


def table(path):
    lines = open(path, encoding="utf-8").read().splitlines()
    start = lines.index("## All steps at a glance")
    first = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("|"))
    end = next((i for i in range(first, len(lines)) if not lines[i].startswith("|")), len(lines))
    rows = lines[first:end]
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    head, body = cells[0], cells[2:]
    idx = [head.index(c) for c in COLUMNS]
    return {row[idx[0]]: [row[i] for i in idx] for row in body}


committed, rerun = table(sys.argv[1]), table(sys.argv[2])
problems = [f"{task}: committed {committed[task]} vs re-run {rerun.get(task)}" for task in committed
            if rerun.get(task) != committed[task]]
for task, row in rerun.items():
    print(task, row)
if problems:
    print("Differences from the committed results; joint is not run:\n" + "\n".join(problems))
    sys.exit(1)
print("All tasks match the committed reports/summary.md.")
