"""Phase 1 tests: Module A parsers/cleaning on synthetic Catalysis-Hub-shaped rows, Module B curation,
and data-contract checks that run on the real artifacts once they exist."""

from __future__ import annotations

import json
from collections import Counter

import pandas as pd
import pytest

from catscreen.a_clean import (
    adsorbate_from_products,
    bulk_structure,
    clean,
    gas_references,
    in_window,
    parse_composition,
    parse_site,
)
from catscreen.b_curate import CurationError, counterions, standardise
from catscreen.common.io import ROOT, load_config

CFG_A = load_config()["module_a"]


# ---------- Module A parsers ----------

def test_adsorbate_and_references():
    assert adsorbate_from_products({"CH2star": 1.0}) == "CH2"
    assert adsorbate_from_products({"Cstar": 1.0, "Ostar": 1.0}) is None  # ambiguous
    assert gas_references({"CH4gas": 1.0, "H2gas": -2.0, "star": 1.0}) == "CH4,H2"


@pytest.mark.parametrize("formula,expected,structure", [
    ("Pt", {"Pt": 1}, "A1"),
    ("Ni3Cu", {"Ni": 3, "Cu": 1}, "L1_2"),
    ("CuNi", {"Cu": 1, "Ni": 1}, "L1_0"),
    ("Ni2Cu", {"Ni": 2, "Cu": 1}, "other"),
])
def test_composition_and_structure(formula, expected, structure):
    comp = parse_composition(formula)
    assert comp == Counter(expected)
    assert bulk_structure(comp) == structure


def test_site_parsing():
    assert parse_site('{"C": "hollow|A_A_B|FCC"}', "C") == ("hollow", "A_A_B")
    assert parse_site('{"O": "top|A"}', "O") == ("ontop", "A")
    assert parse_site(None, "C") == (None, None)
    assert parse_site('{"C": "subsurface*"}', "C") == ("subsurface", None)
    assert parse_site('{"N": "4fold|A_A_B_B*"}', "N") == ("4fold", "A_A_B_B")


def test_subsurface_never_counts_as_surface_minimum():
    raw = pd.DataFrame([_row(1, "Pt", "H", -0.9, "subsurface"), _row(2, "Pt", "H", -0.3, "hollow|A_A_A|FCC")])
    df = clean(raw, CFG_A).set_index("id")
    assert df["is_min_site"].to_dict() == {"r1": False, "r2": True}


def _row(i, comp, ads, energy, site):
    return {
        "id": f"r{i}", "reactionEnergy": energy, "surfaceComposition": comp, "facet": "111",
        "reactants": json.dumps({"CH4gas": 1.0, "H2gas": -2.0, "star": 1.0}),
        "products": json.dumps({f"{ads}star": 1.0}), "sites": json.dumps({ads: site}),
        "Equation": "CH4(g) - 2.0H2(g) + * -> C*", "dftFunctional": "BEEF-vdW", "reactionSystems": "[]",
    }


def test_clean_keeps_all_sites_and_flags_minimum():
    raw = pd.DataFrame([
        _row(1, "Ni3Cu", "C", -1.0, "hollow|A_A_A|FCC"),
        _row(2, "Ni3Cu", "C", -0.4, "ontop|A"),
        _row(3, "Ni3Cu", "C", 11.0, "bridge|A_B"),    # outside even the wider C window
        _row(4, "Ni3Cu", "H2O", -0.2, "ontop|A"),     # out-of-scope adsorbate
    ])
    df = clean(raw, CFG_A)
    assert list(df["id"]) == ["r1", "r2"]
    assert df.set_index("id")["is_min_site"].to_dict() == {"r1": True, "r2": False}
    assert set(df["element_pair"]) == {"Cu,Ni"}
    assert set(df["gas_references"]) == {"CH4,H2"}


# ---------- Module B curation ----------

def test_standardise_strips_counterion_and_canonicalises():
    smi, key = standardise("C[N+](C)(C)CCCCCCCCCCCC.[Br-]")
    assert "Br" not in smi and len(key) == 27
    assert standardise("c1ccccc1O")[1] == standardise("Oc1ccccc1")[1]


@pytest.mark.parametrize("bad,reason", [("not_a_smiles", "invalid"), ("O", "no carbon"),
                                        ("CC[Fe]", "non-organic"), (float("nan"), "missing")])
def test_standardise_rejects_with_reason(bad, reason):
    with pytest.raises(CurationError, match=reason):
        standardise(bad)


def test_counterions_recorded():
    assert counterions("C[N+](C)(C)CCCCCCCCCCCC.[Br-]") == "[Br-]"
    assert counterions("c1ccccc1") == ""


# ---------- data contracts on real artifacts (skipped until produced) ----------

CURATED = ROOT / "data/processed/inhibitors_curated.csv"
MAMUN = ROOT / "data/processed/mamun_clean.parquet"


@pytest.mark.skipif(not CURATED.exists(), reason="run b_collect + b_curate first")
def test_inhibitor_contract():
    df = pd.read_csv(CURATED, keep_default_na=False)
    demo_key = standardise(load_config()["module_b"]["demo_molecules"][0]["smiles"])[1]
    assert demo_key not in set(df["inchikey"]), "demo molecule leaked into training data"
    assert df["ie_percent"].astype(float).between(0, 100).all()
    assert not df.duplicated(["inchikey", "counterion"]).any()
    assert df["medium"].eq("1 M HCl").all(), "primary set must be a single condition family"


@pytest.mark.skipif(not MAMUN.exists(), reason="run a_fetch + a_clean first (needs CATHUB_API_KEY)")
def test_mamun_contract():
    df = pd.read_parquet(MAMUN)
    assert in_window(CFG_A, df["energy_eV"], df["adsorbate"]).all()
    assert df[["adsorbate", "composition", "facet", "energy_eV"]].notna().all().all()
    assert set(df["adsorbate"]) <= set(CFG_A["adsorbates"])
    surface = df[~df["is_subsurface"]]
    assert surface.groupby(["composition", "facet", "adsorbate"])["is_min_site"].any().all()


# ---------- A1b selection and Phase 1 gate ----------

def test_composition_key_is_order_independent():
    from catscreen.a_structures import composition_key
    assert composition_key("Ni3Cu") == composition_key("CuNi3")
    assert composition_key("Ni3Cu") != composition_key("NiCu")


def test_select_targets_matches_reordered_formula_and_blocks_overlap():
    from catscreen.a_structures import select_targets
    raw = pd.DataFrame([_row(1, "CuNi3", "C", -1.0, "hollow|A_A_A|FCC"), _row(2, "Pt", "C", -0.5, "ontop|A")])
    df = clean(raw, CFG_A)
    cfg = {"structures": {"adsorbates": ["C"], "calibration": ["Pt"], "test": ["Ni3Cu"], "demo": []}}
    got = select_targets(df, cfg)
    assert sorted(zip(got["role"], got["composition"])) == [("calibration", "Pt"), ("test", "CuNi3")]
    cfg["structures"]["test"] = ["Pt"]
    with pytest.raises(ValueError, match="overlap"):
        select_targets(df, cfg)


def test_configured_calibration_and_test_are_disjoint():
    from catscreen.a_structures import composition_key
    s = CFG_A["structures"]
    assert not {composition_key(c) for c in s["calibration"]} & {composition_key(c) for c in s["test"]}


def test_phase1_gate_reports_failures():
    from catscreen.a_clean import phase1_gate
    df = clean(pd.DataFrame([_row(1, "Pt", "C", -0.5, "ontop|A")]), CFG_A)
    ok, text = phase1_gate(df, CFG_A, server_total=2, raw_rows=1)
    assert not ok and "FAIL" in text and "totalCount" in text
