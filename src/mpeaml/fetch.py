"""Download the pinned MPEA dataset and verify its sha256.

    python -m mpeaml.fetch [--force] [--config FILE] [--log-level LEVEL]
"""

from __future__ import annotations

import logging
import os
import shutil
import urllib.error
import urllib.request
from collections.abc import Mapping
from pathlib import Path

from .cli import base_parser, close_logging, setup_logging
from .config import ConfigError, resolve_config, select_tasks
from .fileio import sha256_file
from .paths import from_root, rel_to_root

log = logging.getLogger("mpeaml.fetch")  # not __name__: it is "__main__" under `python -m`

USER_AGENT = "mpeaml-fetch"
TIMEOUT_S = 60


class DataVersionError(RuntimeError):
    """The raw file is missing or is not the pinned version."""


class DownloadError(RuntimeError):
    """The file could not be downloaded (network or HTTP error)."""


def raw_url(cfg: Mapping) -> str:
    data = cfg["data"]
    return data["url_template"].format(commit=data["commit"])


def raw_path(cfg: Mapping) -> Path:
    return from_root(cfg["data"]["raw_file"])


def verify_raw(cfg: Mapping, path: Path | None = None) -> str:
    """sha256 of the raw file; DataVersionError when it is absent or differs from data.sha256."""
    path = raw_path(cfg) if path is None else path
    expected = cfg["data"]["sha256"]
    if not path.is_file():
        raise DataVersionError(f"raw data not found: {rel_to_root(path)}; run `python -m mpeaml.fetch`")
    digest = sha256_file(path)
    if digest != expected:
        raise DataVersionError(
            f"{rel_to_root(path)} differs from the pinned version (sha256 {digest}, "
            f"data.sha256 {expected}). New versions are not accepted automatically; "
            "run `python -m mpeaml.fetch --force` to download the pinned file again."
        )
    return digest


def download(url: str, dest: Path, timeout: float = TIMEOUT_S) -> None:
    """Stream `url` to `dest` (standard library only)."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, open(dest, "wb") as handle:
            shutil.copyfileobj(response, handle)
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        dest.unlink(missing_ok=True)
        reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
        raise DownloadError(f"{url}: {reason}") from exc


def fetch(cfg: Mapping, force: bool = False) -> dict:
    """Make data.raw_file the pinned file. An existing file is only replaced by a verified download."""
    path = raw_path(cfg)
    expected = cfg["data"]["sha256"]
    if path.is_file() and not force:
        digest = verify_raw(cfg, path)
        log.info("%s already present, sha256 verified", rel_to_root(path))
        return {"path": rel_to_root(path), "sha256": digest, "downloaded": False}

    url = raw_url(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.download")
    log.info("downloading %s", url)
    download(url, tmp)
    digest = sha256_file(tmp)
    if digest != expected:
        tmp.unlink(missing_ok=True)
        raise DataVersionError(
            f"downloaded file has sha256 {digest}, not the pinned data.sha256 {expected}; "
            "it was discarded and nothing was changed"
        )
    os.replace(tmp, path)
    log.info("saved %s (%d bytes), sha256 verified", rel_to_root(path), path.stat().st_size)
    return {"path": rel_to_root(path), "sha256": digest, "downloaded": True}


def manual_instructions(cfg: Mapping) -> str:
    return (
        "To install the data manually:\n"
        f"  1. download {raw_url(cfg)}\n"
        f"  2. save it as {cfg['data']['raw_file']} under the repository root\n"
        f"  3. run `python -m mpeaml.fetch` again to verify sha256 {cfg['data']['sha256']}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = base_parser("fetch", "Download the pinned MPEA dataset and verify its sha256.")
    parser.add_argument("--force", action="store_true", help="download again even if the file exists")
    args = parser.parse_args(argv)
    setup_logging("fetch", args.log_level)
    try:
        return _main(args)
    finally:
        close_logging()


def _main(args) -> int:
    try:
        cfg = resolve_config(args.config)
        select_tasks(cfg, args.tasks)  # validated for consistency; fetch is task independent
    except ConfigError as exc:
        log.error("%s", exc)
        return 2
    try:
        fetch(cfg, force=args.force)
    except DataVersionError as exc:
        log.error("%s", exc)
        return 1
    except DownloadError as exc:
        log.error("download failed: %s", exc)
        log.error("%s", manual_instructions(cfg))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
