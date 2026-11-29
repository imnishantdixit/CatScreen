"""Archive the artifact hashes for a release (BUILD_PLAN Phase 6 step 5).

    python -m catscreen.release --tag v0.1-demo

Writes docs/release/manifest_<tag>.json (commit it): git sha, sha256 of every file that goes into
the image (models, processed data, caches, splits, figures, UMA weights if any), the saved image
tarball's sha256 when dist/ has one, and the acceptance summary. It does not create the git tag;
tag only after the final gate review.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime

from catscreen.common.io import ROOT, file_sha256, get_logger, git_sha

log = get_logger("release")
PACKAGED = ["models", "data/processed", "data/cache/xtb", "data/structures", "data/splits", "reports/figures",
            "docker/weights"]
SINGLE = ["data/cache/uma_cache.parquet", "config.yaml", "requirements.lock", "licenses/LICENSE-UMA.txt"]


def files() -> list:
    out = []
    for d in PACKAGED:
        p = ROOT / d
        if p.exists():
            out += sorted(f for f in p.rglob("*") if f.is_file() and f.name != ".gitkeep")
    return out + [ROOT / f for f in SINGLE if (ROOT / f).exists()]


def manifest(tag: str) -> dict:
    acc_p = ROOT / "models" / "acceptance.json"
    acc = json.loads(acc_p.read_text()) if acc_p.exists() else None
    images = sorted((ROOT / "dist").glob("catscreen_*.tar.gz")) if (ROOT / "dist").exists() else []
    m = {
        "tag": tag, "git_sha": git_sha(), "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "artifacts": {str(f.relative_to(ROOT)): file_sha256(f) for f in files()},
        "image_tarballs": {f.name: file_sha256(f) for f in images},
        "acceptance": [{k: r[k] for k in ("check", "status", "evidence")} for r in acc["rows"]] if acc else None,
    }
    out = ROOT / "docs" / "release" / f"manifest_{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=2))
    log.info("manifest: %d artifacts, %d image tarball(s) -> %s", len(m["artifacts"]), len(images), out)
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="v0.1-demo")
    manifest(ap.parse_args().tag)


if __name__ == "__main__":
    main()
