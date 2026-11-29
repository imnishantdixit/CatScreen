"""Phase 7 tests: the site-label A/B check recognises correct, swapped and pure-metal cases on
geometries built with known sites (stand-ins for the Mamun structures)."""

from __future__ import annotations

import pandas as pd
from ase.io import write

from catscreen.a_slabs import approximate_slab, find_sites, place_adsorbate
from catscreen.a_verify_labels import check, judge


def test_judge():
    assert judge(["Ni", "Ni", "Pt"], "A_A_B", "Ni", "Pt") == (True, False)
    assert judge(["Pt", "Pt", "Ni"], "A_A_B", "Ni", "Pt") == (False, True)
    assert judge(["Ni", "Pt"], "A_B", "Ni", "Pt") == (True, True)     # symmetric ensemble: no information


def _manifest(tmp_path, composition_written: str, built_from: str) -> pd.DataFrame:
    """Adsorbate structures built on `built_from` (A = its first element) but labelled as if the
    composition were written `composition_written`."""
    slab = approximate_slab(built_from)
    rows = []
    for i, s in enumerate(find_sites(slab)):
        f = f"s{i}.traj"
        write(tmp_path / f, place_adsorbate(slab, s, "O"))
        rows.append({"kind": "adsorbate", "composition": composition_written, "facet": slab.info["facet"],
                     "adsorbate": "O", "site_type": s.site_type, "site_ensemble": s.ensemble, "file": f})
    return pd.DataFrame(rows)


def _asymmetric(m: pd.DataFrame) -> pd.DataFrame:
    """Keep ensembles whose two readings differ (e.g. A_A_B, ontop A), drop symmetric ones (A_B)."""
    return m[m["site_ensemble"].map(lambda e: e.count("A") != e.count("B"))]


def test_correct_labels_pass(tmp_path):
    res = check(_manifest(tmp_path, "NiPt", "NiPt"), tmp_path)
    assert res["summary"]["L1_0"]["verdict"] == "assumption holds"


def test_swapped_labels_are_caught(tmp_path):
    # Geometry built with A = Pt while the composition string says NiPt (A = Ni).
    res = check(_asymmetric(_manifest(tmp_path, "NiPt", "PtNi")), tmp_path)
    s = res["summary"]["L1_0"]
    assert s["verdict"].startswith("SWAPPED") and s["agree_A_second"] == 1.0 and s["agree_A_first"] == 0.0


def test_l12_majority_first(tmp_path):
    res = check(_manifest(tmp_path, "Ni3Cu", "Ni3Cu"), tmp_path)
    assert res["summary"]["L1_2"]["verdict"] == "assumption holds"


def test_pure_metals_are_skipped(tmp_path):
    assert check(_manifest(tmp_path, "Pt", "Pt"), tmp_path)["summary"] == {}
