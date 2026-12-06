"""Record the runtime environment of a production run as JSON (committed as reports/environment.json).

Run it in the environment that produced the results, e.g. in the Docker image:

    docker compose run --rm app python -m mpeaml.environment \
        --image-id "$(docker image inspect -f '{{.Id}}' mpeaml:local)" > reports/environment.json

Standard library only, so the file can also be run as a script in an image built from an older commit.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from importlib import metadata

PACKAGES = (
    "numpy", "pandas", "scikit-learn", "scipy", "optuna", "lightgbm", "shap", "joblib", "pymatgen", "matplotlib",
    "torch", "botorch", "gpytorch",
)


def environment(image_id: str | None = None, code_commit: str | None = None) -> dict:
    """Platform, Python and the versions of the packages that produce the numbers (None when not
    installed). The torch version string carries its build (e.g. 2.15.0+cpu)."""
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "packages": versions,
        "docker_image_id": image_id,
        "code_commit": code_commit or os.environ.get("MPEAML_CODE_COMMIT") or None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--image-id", help="Docker image ID the run used (docker image inspect -f '{{.Id}}')")
    parser.add_argument("--code-commit", help="code commit of the results (default: MPEAML_CODE_COMMIT)")
    args = parser.parse_args(argv)
    json.dump(environment(args.image_id, args.code_commit), sys.stdout, indent=2, sort_keys=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
