# Development notes

Details moved out of the README: installation variants, the optional PostgreSQL mode, Docker, environment variables, tests and CI, pinned requirements, how the committed results are produced and the platform they were produced on.

## Install

Python 3.11 or newer. The committed results are made in the Docker image of this repository, with Python 3.14 and the exact pins below ([Environment of the committed results](#environment-of-the-committed-results)); CI also runs the tests on Python 3.11 with the version ranges of `pyproject.toml`. All commands run from the repository root.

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

`run_all` runs `fetch → (load_db) → prepare → train → evaluate → predict → bo → posthoc → joint → external → report → notebooks`, prints the time of each step and, on a failure, the commands to resume from the failed step. It updates the generated blocks of the README only with `configs/default.yaml`. The `external` step (the external validation of the locked `hv` model) runs only when it is enabled and registered ([External validation (EV1)](#external-validation-ev1)); otherwise `run_all` skips it and logs why.

Every `run_all` writes into the checkout: the git-ignored `data/`, `runs/`, `models/` and `predictions/`, and the committed `reports/` and `figures/` (and `notebooks/` with `--notebooks`). A run with `configs/fast.yaml` therefore replaces the committed reports and figures with its own, and the runs of a production run that the README may later be regenerated from. For a trial run use `pytest -m slow`, which runs the same steps in a temporary folder, or Docker (`docker-out/`). `git checkout -- . && git clean -fd reports figures` restores the committed files; the git-ignored folders are not restored.

### PostgreSQL mode (optional)

PostgreSQL mode is an optional data layer: constraints and quality-check views reject bad records at load time, and both modes give byte-identical inputs. It consists of the normalized schema with constraints (`db/schema.sql`), the quality-check views (`db/views.sql`) and the queries `prepare` reads through (`db/queries/`). It adds nothing to the analysis itself; it is the layer a team that keeps loading new measurements (as in a LIMS) would need. `prepare --source postgres` also compares every view with the same aggregation in pandas and writes `data/processed/sql_checks.json`. The `db` test `test_prepare_gives_identical_files_for_both_sources` proves that both modes write byte-identical prepared files (records, task datasets, folds and groups), so the results do not depend on the mode.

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

The fast run took about 8 minutes in CI (a GitHub-hosted runner). The production config took 94 minutes for the committed results (16 CPUs: train 73 min, candidate-selection simulation 15 min) and 1.9 hours on a 4-core machine (train 83 min, simulation 23 min). Outputs go to `docker-out/` (`data/`, `runs/`, `models/`, `predictions/`, `reports/`, `figures/`; git-ignored), never to the committed `reports/` and `figures/`, so a production run in the container can be compared with them: `diff -r docker-out/reports reports`. Even in this image, another machine does not reproduce every number bit for bit: the GP strategies of the candidate-selection simulation and tuned LightGBM can differ, while the selected models and their CV and test metrics have so far been identical (see [Environment of the committed results](#environment-of-the-committed-results)). Executed notebooks stay in the container.

**Code commit.** The image carries no git metadata. Pass the commit it is built from as the build argument `MPEAML_CODE_COMMIT`, and every result records it as `code_commit`; without it, `code_commit` is unrecorded. Only a full 40-character hash, optionally ending in `-dirty`, is accepted, and a git checkout always takes precedence over it:

```bash
export MPEAML_CODE_COMMIT=$(git rev-parse HEAD)$(test -z "$(git status --porcelain)" || echo -dirty)
docker compose build
```

In PowerShell: `$env:MPEAML_CODE_COMMIT = (git rev-parse HEAD) + $(if (git status --porcelain) { "-dirty" })`.

**README.** A container never updates the README: with the production config, `run_all` skips the README update with a warning and still completes, and `report --update-readme` refuses. The README is written on the host from a git checkout, from the results of the container (below).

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
3. Build the image from that commit and run the production config in it (Docker above):
   ```bash
   export MPEAML_CODE_COMMIT=$(git rev-parse HEAD)
   docker compose build
   docker compose run --rm app python -m mpeaml.run_all
   ```
4. Copy the run-time folders of the container to the checkout (`cp -r docker-out/{data,runs,models,predictions} .`), then write the reports and the README on the host: `python -m mpeaml.report --update-readme`. It refuses when the code commit is unrecorded or the git working tree has any uncommitted or untracked file (git-ignored folders such as `runs/` excepted), so run it before anything else is written into the checkout. The README, reports and model cards then name the commit that produced them; the results name the commit the image was built from.
5. Only then execute the notebooks and record the environment of the image:
   ```bash
   python -m jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
   docker compose run --rm app python -m mpeaml.environment \
       --image-id "$(docker image inspect -f '{{.Id}}' mpeaml:local)" > reports/environment.json
   ```
6. Commit the regenerated `README.md`, `README-日本語.md`, `reports/` (with `environment.json`), `figures/` and `notebooks/`.

Without Docker, `python -m mpeaml.run_all --notebooks` on the host does steps 3 to 5 in one go, except `reports/environment.json`, which records the Docker image of the committed results.

**On GitHub Actions (spec 2.3).** The workflow `.github/workflows/production.yml` does steps 3 to 5 on a GitHub runner. It starts only when the label `production-run` is added to a pull request that targets `spec-2.3`, so `main` needs no workflow file. It checks out the head commit of that pull request, refuses unless the 2.3 rule commit (`3fb0dd1`) is an ancestor, and stops when the archived EV1 outputs change. It never commits: it uploads the README files, `reports/`, `figures/`, `notebooks/`, `runs/` (without model files) and the list of changed files as an artifact, and the results commit is made from that artifact. The first run (Actions run 49725664457, results commit `5ca3cd1`) took 75 minutes, 70 of them in `run_all`.

### Environment of the committed results

The committed results (`5e08999`) were made in the Docker image of this repository (Linux x86_64, Python 3.14, the exact pins of `requirements-bo.txt` with torch `2.15.0+cpu`), run under Docker Desktop on Windows 11 (WSL2) with 16 CPUs; [reports/environment.json](../reports/environment.json) records the platform, the package versions, the torch build, the image ID and the code commit.

The notebooks of `5e08999` were later stored again with LF line endings instead of the CRLF of their execution on Windows (`7cb50ae`, `.gitattributes`), so a byte-for-byte comparison with `5e08999` shows every line changed. That commit changed nothing else in them, outputs included: `git diff --ignore-cr-at-eol 5e08999 7cb50ae -- notebooks/` is empty.

`README.md`, `README-日本語.md`, `reports/`, `figures/` and `notebooks/` were then regenerated from the same run (`20261207T114830Z`) in `4384fbb`, with the reworded generated text of `fd41d71`: only the wording changed, every number is the same as in `5e08999`, and no figure changed.

The joint evaluation (`reports/08_joint.md`, `figures/08_joint/`, the Joint evaluation section of `reports/summary.md` and the `joint_limitation` block of the READMEs, `bff1ade`) comes from a run of every task in the same Docker image on GitHub Actions (workflow `joint`, run 49692810707, code `3e204d8`, evaluate run `20261216T022451Z`, Python 3.14.11 with the exact pins), whose records, selected schemes, CV MAE and test MAE equal those of `5e08999` ([audit.md](audit.md#2026-12-16-joint-evaluation)).

On 2026-12-09 the wording of Finding 3, of the candidate-selection section of `reports/summary.md` and of some Japanese README terms changed (`981cb55`; [audit.md](audit.md#2026-12-09-presentation-only)). Those README blocks and that section were rendered by the changed functions from the values recorded in the same runs; no other report, figure or notebook changed, and every number is the same as in `5e08999`.

The same image does not give bit-identical numbers on every machine. The production config was run in images with the same pins on a 4-core Linux machine (`bd6a500`) and on the 16-CPU machine above (`e672d6c`, and again from `c5bdc1d` for `5e08999`, which reproduced every number of `e672d6c` at full precision); the CPU counts are recorded in the messages of these commits, not in environment.json. The selected models, their CV and test metrics, the task fingerprints and the README results table were identical. These differed:

- **GP strategies of the candidate-selection simulation**, in intermediate values: for example the GP mean reached 6.13 and 6.17 target publications on average. The numbers of targets found were the same (GP mean 9.37, GP + qLogNEI 8.43).
- **Tuned LightGBM**, which is not selected for any task, in its nested-CV score (`hv` MAE 80.83 and 80.82, `ys_ht` 129.6 and 133.6; shown in the output of [notebooks/02_model_selection.ipynb](../notebooks/02_model_selection.ipynb) of each commit).
- **`stability_grade` of `hv`**: `relatively_stable` in every earlier results commit, `intermediate` in `e672d6c` and `5e08999`. The grade splits all candidates of a task into thirds by the SD and the worst value of their fold MAE, so a change in a candidate that was not selected can move the grade of the selected one. It is descriptive and not part of any rule.
- A correlation in `data/processed/quality_report.json`, in the 16th digit. The file is git-ignored and the notebook rounds the value, so this is recorded only in the message of `e672d6c`.

The cause of these differences was not investigated. Between Windows and Linux the GP strategies differ more (the GP mean found 9.33 and GP + qLogNEI 8.50 targets on average on Windows, 9.37 and 8.43 in Docker), because the GP fits in torch round differently.

Results committed from `b6ed259` to `a357b5d` were made natively on Windows 11; their environment is recorded in the messages of those commits (`b6ed259`, `75d28d6`, `a357b5d`). The platform of the first results commit, `188011e` (run `20261201T212711Z`), is not recorded. `bd6a500` is the first results commit made in the Docker image.

### spec_version

`spec_version` (in `configs/default.yaml` and `mpeaml.SPEC_VERSION`) is the version of the analysis protocol, not of the software: the rules for the splits, model selection and the baseline check written in [design_decisions.md](design_decisions.md). Every result file records it, and a step refuses results made under another version, so the reports never mix results produced by different rules. A change to those rules needs a new `spec_version`; the post-hoc additions of 2026-12-05 leave them unchanged, so the version stays the same.

**2.2 and 2.3.** The committed results are spec 2.2, kept at the tag `spec-2.2` (`ae0d1d9`). Spec 2.3 (one shared test list for every task, the development verdict, EV1 archived; [design_decisions.md](design_decisions.md#protocol-23)) is developed on the branch `spec-2.3`, and `main` stays at 2.2 until the author merges it; until then, pull requests for 2.3 target `spec-2.3`. With `split.holdout: shared`, `prepare` writes `data/processed/holdout.csv` (one row per composition group: its eligible records per task, its role, whether it is held in development and its largest share), always drawn from every configured task and listed in `data/processed/data_manifest.json`; `split.holdout: per_task` restores the 2.2 rule. Print counts from it, not the alloys it lists, until the 2.3 results are committed.

### Changes after the first production run

The settings of the BO simulation (`bo` in `configs/default.yaml`) were fixed before its first production run; any later change goes into `bo.change_log` with its date, reason and whether the results had been seen, and is listed in `reports/05_bo.md`.

Analyses added after the results had been seen are kept apart from them: `python -m mpeaml.posthoc` (run by `run_all` after `bo`) writes `runs/posthoc/`, and `reports/06_posthoc.md` reports it. Their rules are in [design_decisions.md](design_decisions.md#post-hoc-additions-2026-12-05), written before the step was run, and nothing they compute feeds the selection, the check or the BO results. [audit.md](audit.md) lists every addition with the commit of its rule and the commit of its results.

### External validation (EV1)

`python -m mpeaml.external` tests the locked `hv` model once on the hardness data of one independent laboratory, without retraining ([design_decisions.md](design_decisions.md#external-validation-ev1)). It reads the `runs/` and `models/` of the production run (the `hv` task is enough) and downloads the external file into `data/external/` (git-ignored), checking its md5 and, once pinned, its sha256. The file is never committed or redistributed, and no value of it may be opened, printed or summarized before the registration commit. The steps, in this order, each committed on its own:

```bash
python -m mpeaml.external --inspect    # sha256, md5 check, size, data lines, column names, Figshare license field; no value
# copy the sha256 into external.source.sha256 and the column names into external.columns (configs/default.yaml)
python -m mpeaml.external --register   # writes docs/external_registration.json once; reads the header line only
# commit the config, docs/external_registration.json and docs/audit.md: the registration commit
python -m mpeaml.external              # the evaluation: runs/external/ (git-ignored)
python -m mpeaml.report --update-readme
# commit README.md, README-日本語.md, reports/ and figures/: the results commit
```

`python -m mpeaml.report --external-only [--update-readme]` writes only the outputs of the external validation: `reports/07_external.md`, `figures/07_external/`, `figures/readme/fig4_external_validation.png`, the External validation section of `reports/summary.md` and the `external_finding` and `external_limitation` blocks of the READMEs; every other report, figure and block stays as committed. `--update-readme` refuses when the validation is registered but has no current result, or when that result was not made from a descendant of the registration commit. After the registration, every change of the `external` block goes into `external.change_log` with its date, reason and whether the results had been seen, and is listed in `reports/07_external.md`. `configs/fast.yaml` disables the step, so CI and the smoke test never download the file; the tests use synthetic files only.

**Archived under 2.3.** `report.external_spec` names the spec whose model EV1 tested (2.2). When it differs from `spec_version`, the validation is archived: `run_all` skips the step, every mode of `python -m mpeaml.external` and `report --external-only` refuse with the reason, and `report` keeps `reports/07_external.md`, `figures/07_external/`, `figures/readme/fig4_external_validation.png` and the two README blocks as committed. Do not change the `external` block or `docs/external_registration.json` to make the step run again.

The committed EV1 results were not computed in the Docker image of the main results: the locked model comes from a new `hv` run made on 2026-12-11 outside the image (evaluate run `20261211T002805Z`, Python 3.14.6, recorded in `docs/external_registration.json`), which reproduced the committed CV and test MAE (72.03 and 69.06 HV).

### Joint evaluation

`python -m mpeaml.joint` reads yield strength together with elongation and with tensile strength from the saved predictions, without fitting anything ([design_decisions.md](design_decisions.md#joint-evaluation-descriptive)); `run_all` runs it after `posthoc`. It reads only `runs/deliverables.json` and `runs/all_targets/predictions.csv` and writes `runs/joint/` (git-ignored). **Both files must come from one `evaluate` run of every task**: `evaluate --tasks ...` rewrites them with the selected tasks only, so after a partial re-run (for example the `hv` run of 2026-12-11 for the external validation) they hold that task alone. Re-run a partial `evaluate` in another folder (`docker-out/`), never in the `runs/` of the committed results. Without both tasks of a pair in the table, the pair is skipped with the reason; the step re-runs nothing. Before running it on the committed results, check that the table holds all six tasks from one `evaluate` run, and, if it does not, run the production config again in Docker and confirm that every task's CV MAE and test MAE equal `reports/summary.md`.

```bash
python -m mpeaml.joint                                # runs/joint/joint.json and joint_pairs.csv
python -m mpeaml.report --joint-only --update-readme  # reports/08_joint.md, figures/08_joint/, its summary.md section, the joint_limitation block
```

Without the production `runs/` on a local machine, the manual workflow `.github/workflows/joint.yml` (Actions → joint → Run workflow) does the same on GitHub: in the Docker image it runs prepare, train, evaluate, posthoc and report for every task with the production config (no BO), stops unless records / groups, selected scheme, CV MAE and test MAE of every task equal the committed `reports/summary.md` (`.github/scripts/compare_summary.py`), then runs `joint` and `report --joint-only`, and uploads `runs/joint/`, `runs/all_targets/`, `deliverables.json`, the logs, `reports/08_joint.md`, `summary.md` and `figures/08_joint/` as an artifact. It never commits; the results commit is made from the artifact, and audit.md names the evaluate run it came from.

`report --joint-only` writes only those outputs; the external validation is not touched, so its state is not checked (the other refusals of `--update-readme` apply). Until there is a current joint result, the `joint_limitation` block keeps its hand-written text. After the first production run every change of the `joint` block goes into `joint.change_log`.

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

The input has the columns `alloy_id, formula, processing, test_type, test_temperature, rt_ys`; lines starting with `#` are comments. When the predicted yield strength of an alloy is above its predicted tensile strength, both rows carry a `contradiction` warning. Only models that passed the baseline check in `evaluate` are used, and every prediction carries an input-coverage status (In-domain / Partial / Strong extrapolation), which is a risk indicator, not a confidence level. `rt_ys` (room-temperature yield strength of the same alloy state) is used by `ys_ht` only. **The `rt_ys` value in `examples/new_alloys.csv` is an illustrative example value, not a measured value.**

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
notebooks/      executed display notebooks (English)
examples/       new_alloys.csv, example input for prediction
docs/           design_decisions.md, development.md, audit.md (what was added after results were seen),
                external_registration.json (the external validation, written once by --register)
reports/        generated step reports and model cards; environment.json (platform of the committed results)
figures/        generated figures (figures/readme/ holds the README figures)
.github/        workflows/ci.yml
```

Created at run time and never committed: `data/` (including the external file in `data/external/`), `runs/` (including `runs/bo/`, `runs/joint/` and `runs/external/`), `models/`, `predictions/`, `docker-out/` (outputs of Docker runs).
