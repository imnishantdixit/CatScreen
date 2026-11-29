"""Phase 2 tests: feature construction and an end-to-end dry run (clean -> features -> train ->
screen) on SYNTHETIC data inside a temporary CATSCREEN_WORKDIR, so real artifacts are untouched."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from catscreen.a_clean import clean
from catscreen.a_features import featurize, site_atoms
from catscreen.common.io import load_config
from tests.synthetic_mamun import make_raw

CFG_A = load_config()["module_a"]


def test_site_atoms_maps_ensemble_to_elements():
    assert site_atoms("A_A_B", "Ni", "Cu") == ["Ni", "Ni", "Cu"]
    assert site_atoms("A_A_B_B", "Pt", "Ni") == ["Pt", "Pt", "Ni", "Ni"]
    assert site_atoms(None, "Ni", "Cu") == []
    assert site_atoms("A_X", "Ni", "Cu") == []


def test_features_are_local_to_the_site():
    df = clean(make_raw().head(400), CFG_A)
    X = featurize(df)
    # Same surface, different site ensembles -> same Magpie context, different site block.
    g = df[(df.composition == "Ni3Cu") & (df.adsorbate == "C")]
    xs = X.loc[g.index]
    assert xs.filter(like="mag_").nunique().max() == 1
    assert xs["site_frac_B"].nunique() > 1
    assert X.filter(like="ads_").sum(axis=1).eq(1).all()


def test_features_have_fixed_columns_across_datasets():
    a = featurize(clean(make_raw().head(200), CFG_A))
    b = featurize(clean(make_raw().tail(200), CFG_A))
    assert list(a.columns) == list(b.columns)


@pytest.fixture(scope="module")
def dry_run(tmp_path_factory):
    work = tmp_path_factory.mktemp("work")
    mp = pytest.MonkeyPatch()
    mp.setenv("CATSCREEN_WORKDIR", str(work))
    from catscreen import a_clean, a_features, a_screen, a_train
    from catscreen.common.io import path, save_table
    save_table(make_raw(), path("raw", "mamun_raw.parquet"))
    a_clean.main()
    a_features.main()
    card = a_train.run(quick=True)
    a_screen.main()
    yield work, card
    mp.undo()


def test_dry_run_writes_all_artifacts(dry_run):
    work, _ = dry_run
    for rel in ["data/processed/a_features.parquet", "models/a_xgb.joblib", "models/a_model_card.json",
                "data/processed/a_oof.parquet", "data/processed/screening_map.parquet",
                "reports/figures/a_parity_composition.png"]:
        assert (work / rel).exists(), rel


def test_no_group_leakage(dry_run):
    work, _ = dry_run
    oof = pd.read_parquet(work / "data/processed/a_oof.parquet")
    feats = pd.read_parquet(work / "data/processed/a_features.parquet")
    d = feats[["id", "composition", "element_pair"]].merge(oof, on="id")
    for split in ("composition", "element_pair"):
        assert d.groupby(split)[f"fold_{split}"].nunique().max() == 1, split


def test_model_learns_synthetic_trend_and_beats_mean_baseline(dry_run):
    _, card = dry_run
    head = card["splits"]["composition"]
    for ads, m in head["xgb"].items():
        assert m["mae"] < head["baseline_adsorbate_mean"][ads]["mae"], ads
    assert np.mean([m["mae"] for m in head["xgb"].values()]) < 0.2


def test_conformal_and_domain_reported(dry_run):
    _, card = dry_run
    head = card["splits"]["composition"]
    assert set(head["conformal_halfwidth_eV"]) == set(head["xgb"])
    assert all(0 <= c <= 1 for c in head["conformal_coverage"].values())
    assert "atomic_all_pass" in card["gate"]


def test_saved_model_is_deterministic(dry_run):
    work, _ = dry_run
    feats = pd.read_parquet(work / "data/processed/a_features.parquet").head(5)
    b1, b2 = joblib.load(work / "models/a_xgb.joblib"), joblib.load(work / "models/a_xgb.joblib")
    X = feats[b1["features"]].astype(float)
    assert np.allclose(b1["model"].predict(X), b2["model"].predict(X))


def test_screening_map_covers_every_surface_and_adsorbate(dry_run):
    work, _ = dry_run
    sm = pd.read_parquet(work / "data/processed/screening_map.parquet")
    clean_df = pd.read_parquet(work / "data/processed/mamun_clean.parquet")
    n_surf = clean_df.groupby(["composition", "facet"]).ngroups
    assert len(sm) == n_surf * len(CFG_A["adsorbates"])
    assert sm["pred_min_eV"].notna().all()
    computed = sm.dropna(subset=["dft_min_eV"])
    assert (computed["pred_min_eV"] - computed["dft_min_eV"]).abs().median() < 0.3
    card = json.loads((work / "models/a_model_card.json").read_text())
    assert card["n_surfaces"] == n_surf


def test_domain_threshold_is_group_aware(dry_run):
    """Regression: a leave-self-out threshold flagged ~100 % of new surfaces. With group-held-out
    calibration, a composition split should flag roughly the design rate (5 %), not everything,
    and the stricter element-pair split should flag more."""
    _, card = dry_run
    comp = card["splits"]["composition"]["domain"]["frac_flagged"]
    pair = card["splits"]["element_pair"]["domain"]["frac_flagged"]
    assert comp < 0.2
    assert pair >= comp
