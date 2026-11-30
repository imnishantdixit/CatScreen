"""Phase 3 tests: slab/site construction, anomaly checks, calibration maths, an end-to-end EMT run
(EMT stands in for UMA; same code path) in a temporary CATSCREEN_WORKDIR, and DFT export round trips."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ase.io import read

from catscreen.a_slabs import approximate_slab, elements_ab, find_sites, layer_index, place_adsorbate
from catscreen.a_uma import anomalies, calibrate, validate
from catscreen.common.io import load_config

CAL = ["Ni", "Cu", "Pt", "Pd", "Ag", "Au"]          # EMT-supported pure metals
TEST = ["Ni3Cu", "Cu3Pt", "Pd3Ag", "CuPd", "NiPt", "AuAg"]
ANOMALY = load_config()["module_a"]["uma"]["anomaly"]


def fixed(atoms) -> list[int]:
    return sorted(int(i) for c in atoms.constraints for i in c.get_indices())


@pytest.mark.parametrize("comp,per_layer", [("Pt", {"Pt": 4}), ("Ni3Cu", {"Ni": 3, "Cu": 1}),
                                            ("NiPt", {"Ni": 2, "Pt": 2})])
def test_approximate_slab_matches_mamun_model(comp, per_layer):
    slab = approximate_slab(comp)
    lay = layer_index(slab)
    assert len(slab) == 12 and lay.max() == 2                      # 3 layers x 2x2
    for k in range(3):
        assert Counter(np.array(slab.get_chemical_symbols())[lay == k]) == per_layer
    assert fixed(slab) == sorted(np.where(lay < 2)[0].tolist())     # bottom 2 layers fixed


def test_sites_carry_mamun_style_labels():
    labels = {c: {s.label for s in find_sites(approximate_slab(c))} for c in ["Pt", "Ni3Cu", "NiPt"]}
    assert labels["Pt"] == {"ontop|A", "bridge|A_A", "hollow|A_A_A|FCC", "hollow|A_A_A|HCP"}
    assert {"ontop|B", "bridge|A_B", "hollow|A_A_B|FCC", "hollow|A_A_B|HCP"} <= labels["Ni3Cu"]
    assert "hollow|A_B_B|FCC" not in labels["Ni3Cu"]                # no B-B pairs on L1_2(111)
    assert {"bridge|B_B", "hollow|A_B_B|FCC"} <= labels["NiPt"]


def test_site_labels_use_the_clean_step_A_B_convention():
    a, b = elements_ab("Cu3Pt")
    slab = approximate_slab("Cu3Pt")
    ontop_b = next(s for s in find_sites(slab) if s.label == "ontop|B")
    assert (a, b) == ("Cu", "Pt") and slab[ontop_b.atoms[0]].symbol == "Pt"


def test_adsorbate_placement_and_constraints():
    slab = approximate_slab("Ni3Cu")
    for site in find_sites(slab):
        ads = place_adsorbate(slab, site, "CH3")
        assert len(ads) == len(slab) + 4 and fixed(ads) == fixed(slab)
        d = ads.get_distances(len(slab), list(range(len(slab))), mic=True).min()
        assert ads.positions[len(slab), 2] > slab.positions[:, 2].max() and 1.4 < d < 2.4


def test_anomaly_flags():
    slab = approximate_slab("Pt")
    sites = find_sites(slab)
    hollow = next(s for s in sites if s.label == "hollow|A_A_A|FCC")
    start = place_adsorbate(slab, hollow, "OH")
    n = len(slab)
    assert anomalies(start, start.copy(), n, hollow, sites, ANOMALY) == []
    gone = start.copy()
    gone.positions[n:, 2] += 4.0
    assert "desorbed" in anomalies(start, gone, n, hollow, sites, ANOMALY)
    broken = start.copy()
    broken.positions[-1, 2] += 1.5
    assert "dissociated" in anomalies(start, broken, n, hollow, sites, ANOMALY)
    moved = start.copy()
    ontop = next(s for s in sites if s.site_type == "ontop")
    moved.positions[n:, :2] += np.array(ontop.xy) - np.array(hollow.xy)
    assert any(f.startswith("migrated") for f in anomalies(start, moved, n, hollow, sites, ANOMALY))
    recon = start.copy()
    recon.positions[0, 0] += 1.0
    assert "reconstructed" in anomalies(start, recon, n, hollow, sites, ANOMALY)


def test_offset_only_calibration_recovers_known_shift():
    rng = np.random.default_rng(0)
    raw = rng.normal(-1, 0.5, 20)
    cal = pd.DataFrame({"adsorbate": "O", "raw_min_eV": raw, "dft_min_eV": raw + 2.3 + rng.normal(0, 0.05, 20)})
    c = calibrate(cal, "offset")["O"]
    assert c["mode"] == "offset" and c["slope"] == 1.0
    assert abs(c["offset_eV"] - 2.3) < 0.05
    assert abs(c["slope_diagnostic"] - 1) < 0.1
    assert c["mae_loo_eV"] >= c["mae_in_sample_eV"]


def test_linear_calibration_recovers_known_scale():
    from catscreen.a_uma import apply_calibration, calibrated_energy
    rng = np.random.default_rng(1)
    raw = rng.normal(-6, 1.0, 18)
    cal = pd.DataFrame({"adsorbate": "O", "raw_min_eV": raw, "dft_min_eV": 0.5 * raw + 1.9 + rng.normal(0, 0.05, 18)})
    c = calibrate(cal, "linear")["O"]
    assert c["mode"] == "linear"
    assert abs(c["slope"] - 0.5) < 0.05 and abs(c["intercept_eV"] - 1.9) < 0.3
    assert c["mae_loo_linear_eV"] < c["mae_loo_offset_eV"]          # scale mismatch: linear must win
    assert abs(calibrated_energy(-6.0, c) - (0.5 * -6.0 + 1.9)) < 0.1
    got = apply_calibration(cal, {"O": c})["uma_eV"].to_numpy()
    assert np.allclose(got, c["slope"] * raw + c["intercept_eV"])


def test_linear_calibration_falls_back_to_offset_with_too_few_points():
    cal = pd.DataFrame({"adsorbate": "S", "raw_min_eV": [-3.0, -2.0], "dft_min_eV": [-1.0, 0.2]})
    c = calibrate(cal, "linear")["S"]
    assert c["mode"] == "offset" and c["slope"] == 1.0 and abs(c["intercept_eV"] - c["offset_eV"]) < 1e-12


def test_old_offset_only_card_still_applies():
    from catscreen.a_uma import calibrated_energy
    assert calibrated_energy(-5.0, {"offset_eV": 3.0}) == -2.0
    assert np.isnan(calibrated_energy(-5.0, None))


def test_validation_gate():
    good = pd.DataFrame({"adsorbate": "O", "uma_eV": [-1, -0.5, 0, 0.5, 1.0],
                         "dft_min_eV": [-1.1, -0.4, 0.1, 0.4, 1.2], "n_sites": 4, "n_anomalous": [0, 1, 0, 0, 0]})
    r = validate(good, 0.8)
    assert r["per_adsorbate"]["O"]["spearman"] == pytest.approx(1.0)
    assert r["gate"]["all_pass"] and r["gate"]["anomaly_rate"] == pytest.approx(1 / 20)
    bad = good.assign(dft_min_eV=good["dft_min_eV"].to_numpy()[::-1])
    assert not validate(bad, 0.8)["gate"]["all_pass"]


@pytest.fixture(scope="module")
def emt_run(tmp_path_factory):
    """Two passes: (1) raw EMT energies, (2) fake 'DFT' = raw + known per-adsorbate offset + noise,
    rerun (checkpoint resumes, no new relaxations), check calibration and validation plumbing."""
    work = tmp_path_factory.mktemp("p3")
    mp = pytest.MonkeyPatch()
    mp.setenv("CATSCREEN_WORKDIR", str(work))
    from catscreen import a_uma
    from catscreen.common.io import path, save_table
    kw = {"roles": {"calibration": CAL, "test": TEST}, "adsorbates": ["O", "H"], "fast": True, "reference": "gas"}
    a_uma.run("emt", **kw)
    cache = pd.read_parquet(path("cache", "emt_cache.parquet"))
    rng = np.random.default_rng(1)
    shift = {"O": 1.7, "H": -0.4}
    clean = pd.DataFrame({
        "composition": cache["composition"], "facet": cache["facet"], "adsorbate": cache["adsorbate"],
        "energy_eV": cache["raw_min_eV"] + cache["adsorbate"].map(shift) + rng.normal(0, 0.002, len(cache)),  # EMT spread is small
        "is_min_site": True})
    save_table(clean, path("processed", "mamun_clean.parquet"))
    runs_file = Path(path("cache", "emt_runs.jsonl"))
    n_before = len(runs_file.read_text().splitlines())
    card = a_uma.run("emt", **kw)
    n_after = len(runs_file.read_text().splitlines())
    yield work, card, shift, (n_before, n_after)
    mp.undo()


def test_emt_run_resumes_from_checkpoint(emt_run):
    _, _, _, (before, after) = emt_run
    assert before == after > 0


def test_emt_run_calibration_and_validation(emt_run):
    work, card, shift, _ = emt_run
    for ads, off in shift.items():
        assert abs(card["calibration"][ads]["offset_eV"] - off) < 0.05
        assert card["calibration"][ads]["n"] == len(CAL)
    assert card["validation"]["gate"]["all_pass"]
    assert card["anomaly_rate_all"] is not None
    assert not (work / "data/cache/uma_cache.parquet").exists()  # EMT is never written as UMA


def test_emt_cache_never_shows_anomalous_numbers(emt_run):
    work, *_ = emt_run
    cache = pd.read_parquet(work / "data/cache/emt_cache.parquet")
    runs = pd.read_json(work / "data/cache/emt_runs.jsonl", lines=True)
    runs["anomaly"] = runs["anomaly"].fillna("")
    for r in cache.itertuples():
        g = runs[(runs.composition == r.composition) & (runs.adsorbate == r.adsorbate)]
        ok = g[g.anomaly == ""]
        if ok.empty:
            assert np.isnan(r.raw_min_eV)
        else:
            assert r.raw_min_eV == pytest.approx(ok.raw_eV.min())


def test_calibration_test_overlap_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("CATSCREEN_WORKDIR", str(tmp_path))
    from catscreen import a_uma
    with pytest.raises(ValueError, match="overlap"):
        a_uma.run("emt", roles={"calibration": ["Ni", "Cu"], "test": ["Cu"]}, adsorbates=["O"])


def test_configured_surfaces_buildable():
    """Every configured calibration/test/demo surface has an approximate-slab fallback."""
    s = load_config()["module_a"]["structures"]
    for comp in s["calibration"] + s["test"] + s["demo"]:
        slab = approximate_slab(comp)
        assert len(slab) == 12 and find_sites(slab), comp


def test_export_round_trip(tmp_path, monkeypatch):
    """Exit gate: exported POSCAR reads back with the same atom count and constraints."""
    monkeypatch.setenv("CATSCREEN_WORKDIR", str(tmp_path))
    from catscreen.a_export import export
    surfaces = pd.DataFrame({"composition": ["Ni3Cu", "Pt"], "facet": ["111", "111"], "pred_min_eV": [-0.6, -0.2]})
    z = export("O", surfaces=surfaces)
    assert z.exists() and z.suffix == ".zip"
    root = tmp_path / "reports/export/catscreen_O"
    assert (root / "README.md").exists()
    poscars = sorted(root.rglob("POSCAR"))
    assert len(poscars) == 8 + 4                                  # every distinct site (no UMA cache yet)
    for p in poscars:
        comp = p.relative_to(root).parts[0].split("_")[1]
        slab = approximate_slab(comp)
        ref = place_adsorbate(slab, find_sites(slab)[0], "O")
        back = read(p, format="vasp")
        assert len(back) == len(ref) and fixed(back) == fixed(ref)
        incar = (p.parent / "INCAR").read_text()
        if "Ni" in comp:
            mag = next(x for x in incar.splitlines() if x.startswith("MAGMOM")).split("=")[1].split()
            assert len(mag) == len(back) and "ISPIN = 2" in incar
        else:
            assert "ISPIN = 1" in incar
        qe = read(p.parent / "espresso.in", format="espresso-in")
        assert len(qe) == len(back)
        d = qe.get_scaled_positions() - back.get_scaled_positions()
        assert np.abs(d - np.round(d)).max() < 1e-6                 # equal modulo periodic wrap


def test_mamun_slab_runs_supersede_approximate():
    from catscreen.a_uma import summarise
    base = {"role": "test", "composition": "Ni3Cu", "facet": "111", "adsorbate": "O", "calculator": "uma",
            "fmax": 0.05, "anomaly": "", "time_s": 1.0, "slab_time_s": 1.0}
    runs = pd.DataFrame([base | {"slab_source": "approximate", "site": "ontop|A", "raw_eV": -9.0},
                         base | {"slab_source": "mamun", "site": "ontop|A", "raw_eV": -1.0},
                         base | {"slab_source": "approximate", "composition": "Pt", "site": "ontop|A", "raw_eV": -2.0}])
    s = summarise(runs).set_index("composition")
    assert s.loc["Ni3Cu", "raw_min_eV"] == -1.0 and s.loc["Ni3Cu", "slab_source"] == "mamun"
    assert s.loc["Pt", "slab_source"] == "approximate"
