"""Phase 6 tests: the guide's automated checks on the real artifacts (skipped where an artifact does not
exist yet), golden predictions, the acceptance report, and static checks on the Docker packaging."""

from __future__ import annotations

import json
import re

import pandas as pd
import pytest

from catscreen.a_clean import in_window
from catscreen.common.io import ROOT, load_config

PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"


# --------------------------------------------------------------------------- guide: data checks
def test_module_b_features_have_no_missing_values():
    p = PROC / "b_features.parquet"
    if not p.exists():
        pytest.skip("make features-b")
    d = pd.read_parquet(p)
    cols = [c for c in d if c.startswith(("rd_", "xtb_", "xtbH_")) and c not in ("xtb_status", "xtb_error")]
    # dE_prot is undefined by design when there is nothing to protonate (no basic site / permanent cation).
    missing = d[cols].isna().sum()
    assert set(missing[missing > 0].index) <= {"xtbH_dE_prot_eV"}
    assert d.loc[d["xtbH_dE_prot_eV"].isna(), "basic_site"].isin(["none", "already_cationic"]).all()


def test_module_a_energies_in_window_and_features_complete():
    p = PROC / "mamun_clean.parquet"
    if not p.exists():
        pytest.skip("needs the Mamun dataset (Phase 1)")
    df = pd.read_parquet(p)
    assert in_window(load_config()["module_a"], df["energy_eV"], df["adsorbate"]).all()
    assert pd.read_parquet(PROC / "a_features.parquet").filter(like="mag_").notna().all().all()


def test_module_a_no_alloy_in_train_and_test():
    p = PROC / "a_oof.parquet"
    if not p.exists():
        pytest.skip("needs the Mamun dataset (Phase 1)")
    oof = pd.read_parquet(p).merge(pd.read_parquet(PROC / "a_features.parquet")[["id", "composition"]], on="id")
    assert oof.groupby("composition")["fold_composition"].nunique().max() == 1


# --------------------------------------------------------------------------- guide: model check
def test_saved_models_reproduce_golden_predictions():
    """A saved model loads and predicts the same values for 5 fixed inputs per module."""
    g_path = MODELS / "golden_predictions.json"
    if not g_path.exists():
        pytest.skip("make acceptance writes the golden predictions")
    from catscreen.acceptance import compare_golden, model_hashes
    if json.loads(g_path.read_text())["model_sha256"] != model_hashes():
        pytest.skip("models were retrained since the golden file was written: run make acceptance")
    assert compare_golden() == []


# --------------------------------------------------------------------------- acceptance report
def test_acceptance_report_on_a_preview(tmp_path, monkeypatch):
    from catscreen.acceptance import acceptance
    from catscreen.preview import build
    target = tmp_path / "preview"
    monkeypatch.setenv("CATSCREEN_WORKDIR", str(target))
    build(target)
    rep = acceptance(live=False)
    by = {r["check"]: r for r in rep["rows"]}
    assert by["Module A, atomic adsorbates"]["status"] == "preview"      # synthetic never counts as met
    assert by["Fresh install"]["status"] == "pending"
    assert {r["status"] for r in rep["rows"]} <= {"met", "not met", "pending", "preview"}
    assert (target / "models" / "acceptance.json").exists()


def test_acceptance_with_nothing_trained(tmp_path, monkeypatch):
    from catscreen.acceptance import acceptance
    monkeypatch.setenv("CATSCREEN_WORKDIR", str(tmp_path))
    assert all(r["status"] == "pending" for r in acceptance(live=False)["rows"])


# --------------------------------------------------------------------------- packaging
DOCKERFILE = (ROOT / "docker" / "Dockerfile").read_text()
DOCKERIGNORE = [ln for ln in (ROOT / ".dockerignore").read_text().splitlines() if ln and not ln.startswith("#")]


def test_dockerfile_is_offline_nonroot_and_reproducible():
    assert re.search(r"^USER catscreen$", DOCKERFILE, re.MULTILINE)
    assert "HEALTHCHECK" in DOCKERFILE and "_stcore/health" in DOCKERFILE
    for env in ("HF_HUB_OFFLINE=1", "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false", "CATSCREEN_UMA_DIR="):
        assert env in DOCKERFILE
    assert "--no-deps" in DOCKERFILE and "requirements.lock" in DOCKERFILE
    assert re.search(r"^FROM python:3\.11\.\d+-slim", DOCKERFILE, re.MULTILINE)   # pinned, matches the venv


def test_dockerignore_ships_everything_the_app_reads():
    needed = ["catscreen/", "app/", "config.yaml", "licenses/", "models/", "data/processed/", "data/cache/xtb/",
              "data/cache/uma_cache.parquet", "data/structures/", "data/splits/", "reports/figures/",
              "docker/weights/", "requirements.lock"]
    assert DOCKERIGNORE[0] == "*"                 # whitelist: no .env, no .git, no raw data
    for n in needed:
        assert f"!{n}" in DOCKERIGNORE, n
    assert not any(x.startswith(("!.env", "!data/raw")) for x in DOCKERIGNORE)


def test_lock_has_every_runtime_import():
    lock = {ln.split("==")[0].lower() for ln in (ROOT / "requirements.lock").read_text().splitlines() if "==" in ln}
    for pkg in ("streamlit", "altair", "rdkit", "tblite", "xgboost", "scikit-learn", "shap", "ase", "matminer",
                "pymatgen", "pandas", "pyarrow", "pyyaml", "joblib", "scipy", "matplotlib"):
        assert pkg in lock, pkg


def test_local_uma_checkpoint_is_found(tmp_path, monkeypatch):
    from catscreen.a_uma import local_checkpoint
    model = load_config()["module_a"]["uma"]["model"]
    monkeypatch.setenv("CATSCREEN_UMA_DIR", str(tmp_path))
    assert local_checkpoint(model) is None
    (tmp_path / f"{model}.pt").write_bytes(b"x")
    assert local_checkpoint(model) == tmp_path / f"{model}.pt"


def test_release_manifest_covers_packaged_models():
    from catscreen.release import files
    names = {str(f.relative_to(ROOT)) for f in files()}
    for f in MODELS.glob("*.joblib"):
        assert str(f.relative_to(ROOT)) in names
