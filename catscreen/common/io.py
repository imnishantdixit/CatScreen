"""Config loading, logging and provenance-stamped I/O shared by all pipeline scripts."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config() -> dict:
    with open(ROOT / "config.yaml") as fh:
        return yaml.safe_load(fh)


def load_dotenv() -> None:
    """Minimal .env reader (KEY=VALUE lines) so secrets never live in config.yaml."""
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    return logging.getLogger(name)


def workdir() -> Path:
    """Root for data/ and models/. CATSCREEN_WORKDIR redirects all artifacts (used by tests so a
    synthetic dry run can never overwrite real data)."""
    return Path(os.environ.get("CATSCREEN_WORKDIR", ROOT))


def path(key: str, *parts: str) -> Path:
    p = workdir() / load_config()["paths"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p.joinpath(*parts)


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "uncommitted"


def write_meta(out: Path, inputs: list[Path] | None = None, **extra) -> Path:
    """Write <out>.meta.json next to an artifact: hashes, git sha, timestamp, extras."""
    meta = {
        "artifact": out.name,
        "sha256": file_sha256(out),
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "inputs": {p.name: file_sha256(p) for p in (inputs or []) if p.exists()},
        **extra,
    }
    meta_path = out.with_suffix(out.suffix + ".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    return meta_path


def save_table(df: pd.DataFrame, out: Path, inputs: list[Path] | None = None, **extra) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".csv":
        df.to_csv(out, index=False)
    else:
        df.to_parquet(out, index=False)
    write_meta(out, inputs, rows=len(df), columns=list(df.columns), **extra)
