"""Build a PREVIEW workdir so every app page can be exercised before the real Module A data exists.

Module A in the preview is trained on SYNTHETIC data (catscreen.synthetic); a `SYNTHETIC` marker
file makes the app show a red banner on every page. Module B artifacts are the real ones, linked
from the main workdir. Never point a demo at this directory.

    python -m catscreen.preview            # -> data/preview/
    CATSCREEN_WORKDIR=data/preview streamlit run app/Home.py
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from catscreen.common.io import ROOT, get_logger

log = get_logger("preview")
PREVIEW = ROOT / "data" / "preview"
MARKER = "SYNTHETIC"
B_ARTIFACTS = ["models/b_model.joblib", "models/b_model_rdkit.joblib", "models/b_model_card.json",
               "data/processed/b_features.parquet", "data/processed/b_predictions.parquet",
               "data/processed/b_predictions_rdkit.parquet", "data/processed/inhibitors_curated.csv",
               "reports/figures/b_williams.png", "reports/figures/b_parity_yrand.png",
               "reports/figures/b_williams_rdkit.png", "reports/figures/b_parity_yrand_rdkit.png",
               "data/cache/xtb"]


def build(target: Path = PREVIEW) -> Path:
    if target.exists():
        shutil.rmtree(target)  # generated directory only, rebuilt from scratch
    target.mkdir(parents=True)
    (target / MARKER).write_text("Module A here is trained on synthetic data. Not real results.\n")
    os.environ["CATSCREEN_WORKDIR"] = str(target)
    from catscreen import a_clean, a_features, a_screen, a_train
    from catscreen.common.io import path, save_table
    from catscreen.synthetic import make_raw
    save_table(make_raw(), path("raw", "mamun_raw.parquet"))
    a_clean.main()
    a_features.main()
    a_train.run(quick=True)
    a_screen.main()
    for rel in B_ARTIFACTS:
        src, dst = ROOT / rel, target / rel
        if not src.exists():
            log.warning("Module B artifact missing (run make phase4): %s", rel)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(src, target_is_directory=src.is_dir())
    log.info("preview workdir ready: %s", target)
    return target


if __name__ == "__main__":
    build()
