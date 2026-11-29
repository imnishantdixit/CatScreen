"""Phase 5 tests: the app service layer, then every page run headless (Streamlit AppTest) against
(a) an empty workdir (nothing trained: pages must explain, not crash) and (b) a preview workdir
(synthetic Module A + real Module B when present), with all network connections blocked."""

from __future__ import annotations

import socket
import time
import tomllib

import pandas as pd
import pytest

from catscreen import app_core as core
from catscreen.a_clean import clean
from catscreen.common.io import ROOT, load_config
from catscreen.synthetic import make_raw

PAGES = ["Home.py", "pages/1_Catalyst_Screener.py", "pages/2_Screening_Map.py", "pages/3_Inhibitor_QSAR.py"]
CLEAN = clean(make_raw(), load_config()["module_a"])


@pytest.mark.parametrize("text,expected", [("Ni3Cu", "Ni3Cu"), ("cuni3", "Ni3Cu"), (" NiCu ", "NiCu"),
                                           ("pt", "Pt"), ("Fe3Ni", "Fe3Ni")])
def test_surface_normalisation(text, expected):
    s = core.normalise_surface(text, CLEAN)
    assert s["composition"] == expected
    assert s["facet"] == {"A1": "111", "L1_2": "111", "L1_0": "101"}[s["bulk_structure"]]


@pytest.mark.parametrize("text,msg", [("", "Enter a surface"), ("Xq3Ni", "not an element"),
                                      ("NiCu2", "only pure metals"), ("Ni3Cu4", "only pure metals"),
                                      ("Ni-Cu", "Could not read")])
def test_surface_input_errors_are_plain(text, msg):
    with pytest.raises(core.InputError, match=msg):
        core.normalise_surface(text, CLEAN)


def test_rank_and_highlight():
    sm = pd.DataFrame({"composition": list("ABCD"), "adsorbate": "O", "pred_min_eV": [-1.0, 0.4, -2.0, 0.1],
                       "in_domain": [True, True, False, True], "element_pair": ["Ni", "Cu,Ni", "Pt", "Au"]})
    assert core.rank(sm, "O", 2)["composition"].tolist() == ["A", "D"]           # out-of-domain C skipped
    assert core.rank(sm, "O", 1, in_domain_only=False)["composition"].tolist() == ["C"]
    assert core.rank(sm, "O", 1, target=0.5)["composition"].tolist() == ["B"]
    assert core.highlight_mask(sm["element_pair"], ["Ni", "Ni-Cu"]).tolist() == [True, True, False, False]


def test_streamlit_config_is_offline():
    cfg = tomllib.loads((ROOT / "app" / ".streamlit" / "config.toml").read_text())
    assert cfg["browser"]["gatherUsageStats"] is False
    assert cfg["server"]["address"] == "localhost"   # also prevents the public-IP lookup


@pytest.fixture
def no_network(monkeypatch):
    attempts = []
    orig = socket.socket.connect

    def guard(self, addr):
        if self.family in (socket.AF_INET, socket.AF_INET6):
            attempts.append(addr)
            raise OSError(f"network disabled in tests: {addr}")
        return orig(self, addr)
    monkeypatch.setattr(socket.socket, "connect", guard)
    return attempts


def run_pages(workdir, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("CATSCREEN_WORKDIR", str(workdir))
    out = {}
    for p in PAGES:
        at = AppTest.from_file(str(ROOT / "app" / p), default_timeout=180).run()
        assert not at.exception, (p, [e.value for e in at.exception])
        out[p] = at
    return out


def test_pages_with_nothing_trained(tmp_path, monkeypatch, no_network):
    out = run_pages(tmp_path, monkeypatch)
    assert any("not available yet" in i.value for i in out["pages/1_Catalyst_Screener.py"].info)
    assert any("not available yet" in i.value for i in out["pages/3_Inhibitor_QSAR.py"].info)
    assert no_network == []


@pytest.fixture(scope="module")
def preview(tmp_path_factory):
    from catscreen.preview import build
    mp = pytest.MonkeyPatch()
    target = tmp_path_factory.mktemp("preview")
    mp.setenv("CATSCREEN_WORKDIR", str(target))
    build(target)
    yield target
    mp.undo()


def test_preview_pages_offline_with_banner(preview, monkeypatch, no_network):
    out = run_pages(preview, monkeypatch)
    for p, at in out.items():
        assert any("SYNTHETIC" in e.value for e in at.error), p
    scr = out["pages/1_Catalyst_Screener.py"]
    scr.text_input[0].set_value("Xq3Ni").run()
    assert any("not an element" in e.value for e in scr.error)
    scr.text_input[0].set_value("NiCu").run()
    assert not scr.exception and scr.metric[0].value.endswith("eV")
    assert no_network == []


def test_fast_prediction_under_one_second(preview, monkeypatch):
    monkeypatch.setenv("CATSCREEN_WORKDIR", str(preview))
    a = core.load_a()
    core.predict_surface("Ni3Cu", "C", a)  # warm
    t0 = time.perf_counter()
    r = core.predict_surface("Cu3Pt", "O", a)
    assert time.perf_counter() - t0 < 1.0
    assert r["interval_eV"][0] < r["pred_min_eV"] < r["interval_eV"][1]
    assert len(r["per_site"]) >= 4 and r["best_site"] in set(r["per_site"]["site"])


def test_qsar_page_on_preview(preview, monkeypatch, no_network):
    if not (preview / "models" / "b_model.joblib").exists():
        pytest.skip("Module B not trained in the main workdir (make phase4)")
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("CATSCREEN_WORKDIR", str(preview))
    at = AppTest.from_file(str(ROOT / "app" / "pages" / "3_Inhibitor_QSAR.py"), default_timeout=180).run()
    assert at.metric[0].value.endswith("%")
    at.text_input[0].set_value("C1CC(").run()
    assert any("invalid SMILES" in e.value for e in at.error)
    assert no_network == []


def test_uma_live_without_weights_is_a_plain_message(preview, monkeypatch):
    monkeypatch.setenv("CATSCREEN_WORKDIR", str(preview))
    monkeypatch.setattr(core, "uma_checkpoint", lambda: None)
    with pytest.raises(core.InputError, match="not installed"):
        core.uma_live({"composition": "Ni3Cu"}, "C")
