# Python environment of the pipeline, built by compose.yaml (CSV mode, no database) and by the
# optional app service of db/docker-compose.yml (PostgreSQL mode). From the repository root:
#   docker compose build
#   docker compose run --rm app                                   # fast pipeline (configs/fast.yaml)
#   docker compose run --rm app python -m mpeaml.run_all          # production config
#
# - Dependencies come from the exact pins of requirements-bo.txt (requirements.txt with the db
#   extra, plus the bo dependencies; how they are made: "Pinned requirements" in docs/development.md).
# - The package is installed non-editable and the root is given by MPEAML_ROOT=/app.
# - Outputs (data/, runs/, models/, predictions/, reports/, figures/) are mounted at run time.
# - The image holds no .git. The build argument MPEAML_CODE_COMMIT (the commit hash the image is
#   built from, with "-dirty" for uncommitted changes) is recorded as code_commit; without it,
#   code_commit is unrecorded. The README is never updated in the container: the committed
#   results of the main pipeline were computed in this image, then reported from a git checkout
#   on the host; the external validation (EV1) was run outside it (docs/development.md).

FROM python:3.14-slim

# The LightGBM wheel needs the OpenMP runtime library (libgomp)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    MPLBACKEND=Agg \
    MPEAML_ROOT=/app

WORKDIR /app

# Dependencies first, so this layer is not rebuilt when the code changes. requirements-bo.txt is
# the pinned requirements.txt plus CPU torch, BoTorch and GPyTorch (for the bo step)
COPY requirements.txt requirements-bo.txt requirements-dev.txt ./
RUN pip install -r requirements-bo.txt -r requirements-dev.txt

# The package itself. Dependencies are already pinned above, so install with --no-deps and let
# pip check confirm that they are consistent
COPY pyproject.toml README.md LICENSE ./
COPY src/ src/
RUN pip install --no-deps . \
    && pip check \
    && rm -rf build src/*.egg-info

# Files the steps read from the root (configs, SQL, the example prediction input, notebooks), and
# the tests, so that the image can check itself: python -m mpeaml.fetch && pytest -m "not db"
COPY configs/ configs/
COPY db/ db/
COPY examples/ examples/
COPY notebooks/ notebooks/
COPY tests/ tests/

# Last, so that a new commit does not rebuild the layers above
ARG MPEAML_CODE_COMMIT=""
ENV MPEAML_CODE_COMMIT=${MPEAML_CODE_COMMIT}

# Prints the usage by default; compose.yaml supplies the command to run
CMD ["python", "-m", "mpeaml.run_all", "--help"]
