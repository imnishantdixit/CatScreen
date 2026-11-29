"""Phase 4 tests: descriptors (protonation rules, xTB sanity), pipeline pieces (correlation filter
inside the pipeline, logit target), the locked scaffold split, the invalid-SMILES error (exit gate),
and a small end-to-end training run in a temporary CATSCREEN_WORKDIR on the real features if present."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from catscreen.b_curate import CurationError
from catscreen.b_features import protonate, rdkit_descriptors
from catscreen.b_train import (
    SPLIT_FILE,
    conformal_halfwidth,
    ids_hash,
    locked_split,
    make_pipe,
    scaffold_groups,
    scaffold_split,
)
from catscreen.common.io import ROOT, load_config
from catscreen.common.ml import CorrFilter

FEATURES = ROOT / "data" / "processed" / "b_features.parquet"


@pytest.mark.parametrize("smi,site", [
    ("NCCO", "aliphatic_amine"), ("c1ccncc1", "pyridine_like"), ("c1c[nH]cn1", "imidazole_like"),
    ("Nc1ccccc1", "aniline"), ("NC(N)=N", "amidine_guanidine"), ("CC(=O)Nc1ccccc1", None),
    ("C[N+]1=CCN(CCO)C1", "already_cationic"),
])
def test_protonation_picks_the_most_basic_site(smi, site):
    psmi, got = protonate(smi)
    assert got == site
    if site not in (None, "already_cationic"):
        from rdkit import Chem
        assert Chem.GetFormalCharge(Chem.MolFromSmiles(psmi)) == 1


def test_amine_beats_pyridine():
    assert protonate("NCCc1ccncc1")[1] == "aliphatic_amine"


def test_xtb_orbital_energies_are_valence_based():
    """Regression: counting electrons from Z (core included) put the HOMO far too high."""
    pytest.importorskip("tblite")
    from catscreen.b_features import xtb_molecule
    r = xtb_molecule("c1ccncc1", load_config()["module_b"]["features"], 42)
    assert -14 < r["xtb_homo_eV"] < -7 and r["xtb_gap_eV"] > 1
    assert r["xtbH_dE_prot_eV"] < 0 and r["basic_site"] == "pyridine_like"


def test_invalid_smiles_message():
    from catscreen.b_domain import predict
    for bad, why in [("C1CC(", "invalid SMILES"), ("", "missing SMILES"), ("CC[Fe]", "non-organic")]:
        with pytest.raises(CurationError, match=why) as exc:
            predict(bad)
        assert "Cannot predict" in str(exc.value)
    with pytest.raises(ValueError):
        rdkit_descriptors("not a smiles")


def test_corr_filter_drops_correlated_columns():
    rng = np.random.default_rng(0)
    a = rng.normal(size=200)
    X = np.c_[a, 2 * a + rng.normal(0, 1e-3, 200), rng.normal(size=200)]
    assert CorrFilter(0.95).fit(X).keep_.tolist() == [0, 2]


def test_logit_target_pipeline_stays_in_range():
    from sklearn.linear_model import RidgeCV
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(80, 5)), columns=list("abcde"))
    y = np.clip(90 + 5 * X["a"].to_numpy() + rng.normal(0, 1, 80), 1, 99.9)
    m = make_pipe(lambda: RidgeCV(), "logit", 0.95, (0.5, 99.5)).fit(X, y)
    p = m.predict(X)
    assert (p > 0).all() and (p < 100).all() and np.corrcoef(p, y)[0, 1] > 0.8


def test_conformal_halfwidth_quantile():
    assert conformal_halfwidth(np.arange(1, 101, dtype=float), 0.1) == 91.0


def _toy(n=100):
    scaf = [f"c1ccc{'c' * (i % 25)}cc1" for i in range(n)]
    return pd.DataFrame({"name": [f"m{i}" for i in range(n)], "scaffold": scaf, "std_smiles": scaf,
                         "ie_percent": np.linspace(50, 99, n)})


def test_scaffold_split_is_deterministic_and_scaffold_disjoint():
    df = _toy()
    a, b = scaffold_split(df, 0.2, 42), scaffold_split(df, 0.2, 42)
    assert a == b and 0.15 <= len(a) / len(df) <= 0.25
    g = scaffold_groups(df)
    test = df["name"].isin(a)
    assert not set(g[test]) & set(g[~test])


def test_locked_split_is_reused_and_guarded(tmp_path):
    df, f = _toy(), tmp_path / "split.json"
    first = locked_split(df, 0.2, 42, split_file=f)
    assert locked_split(df, 0.2, 7, split_file=f) == first          # other seed: still the locked set
    s = json.loads(f.read_text())
    s["test_ids"] = s["test_ids"][1:]
    f.write_text(json.dumps(s))
    with pytest.raises(RuntimeError, match="edited"):
        locked_split(df, 0.2, 42, split_file=f)
    f.unlink()
    locked_split(df, 0.2, 42, split_file=f)
    with pytest.raises(RuntimeError, match="dataset changed"):
        locked_split(df[~df["name"].isin(first[:2])], 0.2, 42, split_file=f)


def test_committed_split_file_is_intact():
    """CI guard: the committed test set has not been edited (and matches the data when present)."""
    if not SPLIT_FILE.exists():
        pytest.skip("no locked split committed yet")
    s = json.loads(SPLIT_FILE.read_text())
    assert ids_hash(s["test_ids"]) == s["sha256"]
    if FEATURES.exists():
        names = set(pd.read_parquet(FEATURES, columns=["name"])["name"])
        assert set(s["test_ids"]) <= names


@pytest.fixture(scope="module")
def small_run(tmp_path_factory):
    if not FEATURES.exists():
        pytest.skip("real Module B features not built (make features-b)")
    work = tmp_path_factory.mktemp("p4")
    mp = pytest.MonkeyPatch()
    mp.setenv("CATSCREEN_WORKDIR", str(work))
    (work / "data" / "processed").mkdir(parents=True)
    pd.read_parquet(FEATURES).to_parquet(work / "data" / "processed" / "b_features.parquet")
    (work / "data" / "cache").symlink_to(ROOT / "data" / "cache")  # reuse the xTB cache
    from catscreen import b_domain, b_train
    b_domain.load_bundle.cache_clear()
    card = b_train.run(quick=True, only=["ridge", "pls2"])
    yield work, card
    b_domain.load_bundle.cache_clear()
    mp.undo()


def test_small_run_card_and_artifacts(small_run):
    work, card = small_run
    full = card["models"]["full"]
    assert full["n_train"] + full["n_test"] == len(pd.read_parquet(FEATURES))
    assert {r["model"] for r in full["cv_table"]} == {"ridge", "pls2"}
    assert {"r2", "q2_f1", "q2_f2", "rmse", "mae", "ccc", "conformal_coverage"} <= set(full["external_test"])
    assert set(card["gate"]) >= {"r2_pass", "y_randomisation_pass", "cv_r2_mean_sd"}
    for f in ("models/b_model.joblib", "models/b_model_rdkit.joblib", "reports/figures/b_williams.png",
              "data/splits/b_scaffold_split.json"):
        assert (work / f).exists(), f


def test_small_run_predict(small_run):
    from catscreen.b_domain import predict
    r = predict("NC(=S)N/N=C/C=C/c1ccccc1")
    assert 0 <= r["interval_90"][0] <= r["ie_percent"] <= r["interval_90"][1] <= 100
    assert isinstance(r["in_domain"], bool) and len(r["neighbours"]) == 3
    # Regression: a forked xTB worker deadlocked after model threads existed, silently falling back.
    assert r["model"] == "b_model" and r["warnings"] in ([], ["outside the applicability domain: treat the number as unreliable"])
    assert len(r["explanation"]) == 5 and all(isinstance(e["feature"], str) for e in r["explanation"])


def test_xtb_failures_are_not_cached(tmp_path, monkeypatch):
    pytest.importorskip("tblite")
    monkeypatch.setenv("CATSCREEN_WORKDIR", str(tmp_path))
    from catscreen.b_features import cached_xtb
    cfg = load_config()["module_b"]["features"] | {"timeout_s": 60}
    out = cached_xtb(pd.DataFrame({"inchikey": ["BROKEN"], "std_smiles": ["C1CC("]}), cfg, 42)
    assert out["xtb_status"].iloc[0] == "failed"
    assert not (tmp_path / "data" / "cache" / "xtb" / "BROKEN.json").exists()
