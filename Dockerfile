# Python environment for the optional app service.
# Built by the app service of db/docker-compose.yml. From the repository root:
#   docker compose -f db/docker-compose.yml build app
#   docker compose -f db/docker-compose.yml run --rm app python -m mpeaml.run_all --source postgres --notebooks
#
# - Dependencies come from the exact pins of requirements-bo.txt (requirements.txt with the db
#   extra, plus the bo dependencies; how they are made: "Pinned requirements" in docs/development.md).
# - The package is installed non-editable and the root is given by MPEAML_ROOT=/app.
# - data/, runs/, models/, reports/, figures/, predictions/, notebooks/ and README.md are mounted at run time.
# - The image holds no .git, so runs inside the container record no code_commit.
#   Committed results are made on the host (CSV mode by default).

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

# Files every step reads from the root (configs, SQL, the example prediction input, notebooks)
COPY configs/ configs/
COPY db/ db/
COPY examples/ examples/
COPY notebooks/ notebooks/

# Prints the usage by default; the compose app service supplies the command to run
CMD ["python", "-m", "mpeaml.run_all", "--help"]
