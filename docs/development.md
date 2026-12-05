# Development notes

Details moved out of the README: installation variants, the optional PostgreSQL mode, Docker, environment variables, tests and CI, pinned requirements, and how the committed results are produced.

## Install

Python 3.11 or newer. The committed results are made with Python 3.14 and the exact pins below (the platform and torch build of each production run: [Environment of the committed results](#environment-of-the-committed-results)); CI also runs the tests on Python 3.11 with the version ranges of `pyproject.toml`. All commands run from the repository root.

```bash
pip install -r requirements-bo.txt -r requirements-dev.txt   # exact pins (Python 3.14): requirements.txt + CPU torch, BoTorch, GPyTorch
pip install -e ".[bo]"
```

On another Python version, install from the version ranges instead: `pip install -e ".[bo]" -r requirements-dev.txt`. The pinned files are resolved for Python 3.14 on Linux and may not install elsewhere.

| Extra | Packages | Needed for |
|---|---|---|
| none | numpy, pandas, scikit-learn, LightGBM, Optuna, SHAP, matplotlib, pymatgen, PyYAML, joblib | the whole pipeline in CSV mode (the default) |
| `bo` | torch, BoTorch, GPyTorch | the Bayesian-optimization step (`python -m mpeaml.bo`) |
| `db` | SQLAlchemy, psycopg 3 | PostgreSQL mode only (`load_db`, `prepare --source postgres`) |

Without `bo`, `run_all` skips the `bo` step and prints the install command; committed results must include it. Without `db`, PostgreSQL mode stops with the install command and the `db` tests are skipped; CSV mode is unaffected. The pinned `requirements.txt` includes the `db` packages so that CI and Docker can run both modes from one lock.

## Run

```bash
python -m mpeaml.run_all --notebooks                                # CSV mode (default, no database)
python -m mpeaml.run_all --config configs/fast.yaml --tasks e_exp   # smoke test only; never commit its results
```

`run_all` runs `fetch → (load_db) → prepare → train → evaluate → predict → bo → posthoc → report → notebooks`, prints the time of each step and, on a failure, the commands to resume from the failed step. It updates the generated blocks of the README only with `configs/default.yaml`.

### PostgreSQL mode (optional)

PostgreSQL mode exists to show the database design: the normalized schema with constraints (`db/schema.sql`), the quality-check views (`db/views.sql`) and the queries `prepare` reads through (`db/queries/`). `prepare --source postgres` also compares every view with the same aggregation in pandas and writes `data/processed/sql_checks.json`. The `db` test `test_prepare_gives_identical_files_for_both_sources` proves that both modes write byte-identical prepared files (records, task datasets, folds and groups), so the results do not depend on the mode.

```bash
pip install -e ".[db]"            # SQLAlchemy and psycopg 3 (already in the pinned requirements.txt)
cp .env.example .env              # fill in local values; .env is never committed
docker compose -f db/docker-compose.yml up -d db
set -a; . ./.env; set +a          # export DATABASE_URL: mpeaml reads only the environment, not .env
python -m mpeaml.load_db
python -m mpeaml.run_all --source postgres --notebooks
```

In PowerShell, set the variable directly instead of `set -a`: `$env:DATABASE_URL = "postgresql+psycopg://mpea:<password>@localhost:5432/mpea"`.

### Docker (optional)

The root `Dockerfile` holds the exact pins of `requirements-bo.txt` (CPU torch included), the package, the configs, the example input, the notebooks and the tests. `compose.yaml` runs it in CSV mode, with no database and no local Python:

```bash
docker compose build                                                         # once
docker compose run --rm app                                                  # fast pipeline (configs/fast.yaml), every task
docker compose run --rm app python -m mpeaml.run_all                         # production config
docker compose run --rm app sh -c 'python -m mpeaml.fetch && pytest -m "not db"'   # the tests inside the image
```

The fast run took about 8 minutes in CI (a GitHub-hosted runner). The production config runs the whole pipeline, which takes hours on the host; it has not been timed in the container. Outputs go to `docker-out/` (`data/`, `runs/`, `models/`, `predictions/`, `reports/`, `figures/`; git-ignored), never to the committed `reports/` and `figures/`, so a production run in the container can be compared with them: `diff -r docker-out/reports reports`. Besides run identifiers and dates, expect differences only in the numbers of the BO step that depend on the GP (its GP strategies and the comparisons with them): the container is Linux and the committed results were made on Windows (see [Environment of the committed results](#environment-of-the-committed-results)). Executed notebooks stay in the container.

**Code commit.** The image carries no git metadata. Pass the commit it is built from as the build argument `MPEAML_CODE_COMMIT`, and every result records it as `code_commit`; without it, `code_commit` is unrecorded. Only a full 40-character hash, optionally ending in `-dirty`, is accepted, and a git checkout always takes precedence over it:

```bash
export MPEAML_CODE_COMMIT=$(git rev-parse HEAD)$(test -z "$(git status --porcelain)" || echo -dirty)
docker compose build
```

In PowerShell: `$env:MPEAML_CODE_COMMIT = (git rev-parse HEAD) + $(if (git status --porcelain) { "-dirty" })`.

**README.** A container never updates the README: with the production config, `run_all` skips the README update with a warning and still completes, and `report --update-readme` refuses. Committed results are produced on the host from a git checkout (below).

**PostgreSQL mode.** The optional `app` service of `db/docker-compose.yml` uses the same image (tag `mpeaml:local`) and the same `docker-out/` folders, and points `DATABASE_URL` at the `db` service:

```bash
docker compose -f db/docker-compose.yml run --rm app python -m mpeaml.run_all --source postgres
```

## Environment variables

| Variable | Used for |
|---|---|
| `DATABASE_URL` | PostgreSQL mode only, e.g. `postgresql+psycopg://mpea:<password>@localhost:5432/mpea`. Never committed or logged. |
| `MPEAML_ROOT` | Optional repository root for non-editable installs (Docker). Defaults to two levels above `src/mpeaml/`. |
| `MPEAML_CODE_COMMIT` | Code commit recorded when the root is not a git checkout (the Docker build argument). A full commit hash, optionally with `-dirty`; ignored inside a git checkout. |

Numeric settings live in `configs/default.yaml` (production) and `configs/fast.yaml` (CI and smoke tests only; results from it are not committed).

## Producing the committed results

1. Commit every code, config and documentation change; `git status` must be clean.
2. Run `python -m pytest -m "not db"` (and `-m db` with a database) and check that it passes.
3. Run `python -m mpeaml.run_all --notebooks` with the default config.
4. `report --update-readme` (called by `run_all`) refuses to write the README when the code commit is unrecorded or the working tree has uncommitted changes, so the README, reports and model cards always name the commit that produced them.
5. Commit the regenerated `README.md`, `reports/`, `figures/` and `notebooks/`.

### Environment of the committed results

- **Results on `main` before 2026-12-05 (commit `b6ed259`, code `bd04a89`):** Windows 11, Python 3.14.7, the exact pins of `requirements-bo.txt` and `requirements-dev.txt`, including torch `2.15.0+cpu`. This is recorded in the message of `b6ed259`; the `software` field of `bo.json` that names the torch build sits in `runs/`, which is not committed, so the commit message is the only record.
- **An earlier rerun that was not merged (`989254b`, closed pull request #1):** Linux, Python 3.14.6, torch `2.15.0` from PyPI instead of `2.15.0+cpu`, because the PyTorch CPU index was unreachable from that environment. Its GP + qLogNEI found 8.47 targets on average instead of 8.50 (one seed found one fewer); the other results were unchanged. A note on this exception was never merged; this section replaces it.
- **A check rerun of 2026-12-05 on Linux (not committed):** Linux, Python 3.14.6, the exact pins including torch `2.15.0+cpu` from the PyTorch CPU index, with the post-hoc additions. Every result outside the BO step matched `b6ed259` exactly. The BO step did not: the GP mean found 9.37 targets on average instead of 9.33, GP + qLogNEI 8.43 instead of 8.50, and the GP length scales differ. Unchanged code (`bd04a89`) on the same machine gave the same BO numbers as this rerun, and the post-hoc code reproduced its original three strategies bit for bit, so the platform causes the difference, not the post-hoc changes. These results were not committed.
- **Results with the post-hoc additions (commit `4ee5dd0`, code `8a1cde1`):** made on the Windows 11 environment of `b6ed259` (Python 3.14.7, the same pins). Every original number came out as in `b6ed259`; the message of `4ee5dd0` records the comparison.

Results made on another platform can differ in the last digits; the BO step, which fits GPs in torch, is the most sensitive.

### spec_version

`spec_version` (in `configs/default.yaml` and `mpeaml.SPEC_VERSION`) is the version of the analysis protocol, not of the software: the rules for the splits, model selection and the baseline check written in [design_decisions.md](design_decisions.md). Every result file records it, and a step refuses results made under another version, so the reports never mix results produced by different rules. A change to those rules needs a new `spec_version`; the post-hoc additions of 2026-12-05 leave them unchanged, so the version stays the same.

### Changes after the first production run

The settings of the BO simulation (`bo` in `configs/default.yaml`) were fixed before its first production run; any later change goes into `bo.change_log` with its date, reason and whether the results had been seen, and is listed in `reports/05_bo.md`.

Analyses added after the results had been seen are kept apart from them: `python -m mpeaml.posthoc` (run by `run_all` after `bo`) writes `runs/posthoc/`, and `reports/06_posthoc.md` reports it. Their rules are in [design_decisions.md](design_decisions.md#post-hoc-additions-2026-12-05), written before the step was run, and nothing they compute feeds the selection, the check or the BO results.

## Tests and CI

```bash
python -m mpeaml.fetch
pytest -m "not db"                # unit tests and the slow end-to-end run with configs/fast.yaml
pytest -m db                      # needs the db extra, DATABASE_URL and python -m mpeaml.load_db; skipped otherwise
pytest -m bo                      # BO simulation; needs the bo dependencies, skipped otherwise
```

CI ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)) runs the three commands as separate jobs — the second against a `postgres:16` service, the third with CPU torch from `requirements-bo.txt` — and never commits results. The first runs twice: on Python 3.14 with the exact pins, and on Python 3.11 with the version ranges and no optional extras (the oldest supported Python, and a check that CSV mode needs no database packages). A fourth job, `docker`, builds the image with `compose.yaml` (the checked-out commit as `MPEAML_CODE_COMMIT`), runs `pytest -m "not db"` and then the fast pipeline inside it, and checks the outputs in `docker-out/`, the recorded `code_commit`, and that no committed file changed.

## Predict new alloys

```bash
python -m mpeaml.predict --input examples/new_alloys.csv            # appends to predictions/prediction_log.csv
python -m mpeaml.predict --input my_alloys.csv --output out.csv --no-log
```

The input has the columns `alloy_id, formula, processing, test_type, test_temperature, rt_ys`; lines starting with `#` are comments. Only models that passed the baseline check in `evaluate` are used, and every prediction carries an input-coverage status (In-domain / Partial / Strong extrapolation), which is a risk indicator, not a confidence level. `rt_ys` (room-temperature yield strength of the same alloy state) is used by `ys_ht` only. **The `rt_ys` value in `examples/new_alloys.csv` is an illustrative example value, not a measured value.**

## Pinned requirements

`pyproject.toml` declares version ranges; `requirements.txt` holds the exact versions resolved in a clean environment, including the optional `db` extra so that one lock serves both CSV and PostgreSQL mode. Generate it with [pip-tools](https://pip-tools.readthedocs.io/) on Linux with Python 3.14, the platform used by CI and Docker. A lock resolved on Windows or macOS can contain platform-specific packages.

```bash
docker run --rm -v "$PWD":/work -w /work python:3.14-slim sh -c \
  "pip install --quiet pip-tools && \
   pip-compile --extra db --strip-extras --no-emit-index-url --output-file requirements.txt pyproject.toml"
```

Without Docker, use a fresh virtual environment:

```bash
python3.14 -m venv .venv-lock
.venv-lock/bin/python -m pip install --upgrade pip pip-tools
.venv-lock/bin/python -m piptools compile --extra db --strip-extras --no-emit-index-url \
  --output-file requirements.txt pyproject.toml
rm -rf .venv-lock
```

Without Docker or Linux, [uv](https://docs.astral.sh/uv/) can resolve for the Linux target from any OS (the committed file was produced this way):

```bash
uv pip compile pyproject.toml --extra db --python-version 3.14 --python-platform x86_64-manylinux_2_28 \
  --output-file requirements.txt
```

Commit `requirements.txt`. Regenerate it after changing the ranges in `pyproject.toml`; add `--upgrade` to move to the newest versions allowed by the ranges.

`requirements-bo.txt` is the same lock (with `db`) plus the optional `bo` extra (the CPU build of torch, BoTorch, GPyTorch). It is resolved with `requirements.txt` as constraints, so every shared package keeps its pinned version, and it carries the PyTorch CPU index line that pip needs:

```bash
uv pip compile pyproject.toml --extra bo --extra db --constraint requirements.txt --python-version 3.14 \
  --python-platform x86_64-manylinux_2_28 --extra-index-url https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match --emit-index-url --output-file requirements-bo.txt
```

Regenerate it whenever `requirements.txt` or the `bo` ranges change.

## Repository layout

```text
README.md, LICENSE (MIT), pyproject.toml, requirements.txt, requirements-bo.txt, requirements-dev.txt, Dockerfile, compose.yaml (CSV mode in Docker), .env.example
configs/        default.yaml (production), fast.yaml (CI and smoke tests; extends default.yaml)
db/             docker-compose.yml (db and the optional app service), schema.sql, views.sql, queries/
src/mpeaml/     package; each pipeline step is `python -m mpeaml.<step>`
src/mpeaml/reporting/  report and README texts: loading, one module per report, README blocks, figure inputs
tests/          pytest
notebooks/      executed display notebooks (Japanese)
examples/       new_alloys.csv, example input for prediction
docs/           design_decisions.md, development.md
reports/        generated step reports and model cards
figures/        generated figures (figures/readme/ holds the README figures)
.github/        workflows/ci.yml
```

Created at run time and never committed: `data/`, `runs/` (including `runs/bo/`), `models/`, `predictions/`, `docker-out/` (outputs of Docker runs).
