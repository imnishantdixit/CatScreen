"""CatScreen home: what the tool does, what is loaded, model cards and data licences."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import streamlit as st
from common import core, page

s = page("Home", "🧪")
st.title("CatScreen")
st.markdown(
    "Fast screening for two questions, running fully offline:\n"
    "- **Catalyst Screener / Screening Map**: adsorption energies of C, O, H, N, S and CHₓ/OH on metal "
    "and alloy surfaces, from a model trained on the Mamun et al. DFT dataset, with an optional UMA "
    "physics check.\n"
    "- **Inhibitor QSAR**: corrosion inhibition efficiency (IE %) of organic molecules on carbon steel "
    "in 1 M HCl.\n\n"
    "Every number comes with an uncertainty interval and an applicability-domain verdict. Use the pages "
    "in the sidebar.")

st.subheader("What is loaded")
c = st.columns(4)
c[0].metric("Catalyst model",
            ("preview (synthetic)" if s["synthetic"] else "ready") if s["module_a"] else "not trained")
c[1].metric("Inhibitor model", "ready" if s["module_b"] else "not trained")
c[2].metric("UMA results", "cached" if s["uma_cache"] else "none cached")
c[3].metric("UMA live", "available" if s["uma_weights"] else "weights not installed")

st.subheader("Model cards")
st.caption("Read from the saved model cards; nothing on this page is typed by hand.")
a = core.read_json("models", "a_model_card.json")
with st.expander("Catalyst model (Module A)", expanded=bool(a)):
    if not a:
        st.write("Not trained yet. Needs the Mamun dataset (Phase 1), then `make phase2`.")
    else:
        g = pd.DataFrame({k: v for k, v in a["gate"].items() if isinstance(v, dict)}).T.reset_index(names="adsorbate").rename(columns={
            "mae": "MAE (eV)", "target": "target (eV)", "mae_ok": "meets target",
            "beats_linear": "beats linear model", "coverage": "90 % interval coverage",
            "coverage_ok": "coverage OK", "show_in_app": "shown as reliable"})
        st.write(f"XGBoost on {a['n_rows']:,} DFT rows, {a['n_surfaces']:,} surfaces, {a['n_features']} "
                 f"descriptors. Headline split: unseen compositions. Git {a['git_sha']}"
                 f"{' · quick settings' if a.get('quick') else ''}.")
        st.dataframe(g, hide_index=True, width="stretch")
u = core.read_json("models", "uma_calibration.json")
with st.expander("UMA physics check", expanded=False):
    if not u:
        st.write("No UMA calibration yet. Needs UMA access, then `make phase3`.")
    else:
        modes = {c.get("mode", "offset") for c in u["calibration"].values()}
        kind = "linear (slope and offset)" if modes == {"linear"} else ("offset-only" if modes == {"offset"} else "mixed")
        st.write(f"{u['model']} ({u['task']}), {kind} calibration per adsorbate on pure metals; "
                 f"validated on alloy surfaces not used for calibration. Anomaly rate "
                 f"{100 * (u['anomaly_rate_all'] or 0):.1f} %.")
        st.dataframe(pd.DataFrame(u["validation"]["per_adsorbate"]).T, width="stretch")
b = core.read_json("models", "b_model_card.json")
with st.expander("Inhibitor model (Module B)", expanded=bool(b)):
    if not b:
        st.write("Not trained yet: `make phase4`.")
    else:
        f = b["models"]["full"]
        st.write(f"{f['selected']['model']} on the {f['selected']['target']} target · {f['n_train']} training / "
                 f"{f['n_test']} locked test molecules (scaffold split, sha256 {b['split']['sha256'][:12]}…) · "
                 f"conditions: {b['conditions']} · git {b['git_sha']}.")
        st.dataframe(pd.DataFrame([{
            "external R²": f["external_test"]["r2"], "CV R²": f["selected"]["r2_mean"],
            "CV R² SD": f["selected"]["r2_sd"], "test MAE (IE %)": f["external_test"]["mae"],
            "90 % interval ± (IE %)": f["conformal_halfwidth_ie"],
            "Y-randomisation": "passed" if f["y_randomisation"]["pass"] else "failed",
            "meets R² target": b["gate"]["r2_pass"]}]).round(3), hide_index=True, width="stretch")

st.subheader("Acceptance status")
acc = core.read_json("models", "acceptance.json")
if not acc:
    st.caption("No acceptance report yet (`make acceptance`).")
else:
    icon = {"met": "✅ met", "not met": "⚠️ not met (shown in the app)", "pending": "⏳ pending",
            "preview": "🧪 preview (synthetic)"}
    st.dataframe(pd.DataFrame([{**r, "status": icon.get(r["status"], r["status"])} for r in acc["rows"]])
                 [["check", "target", "status", "evidence", "shown_in_app"]],
                 hide_index=True, width="stretch")
    st.caption(f"Generated from the artifacts at git {acc['git_sha']}, {acc['created_utc']}. A target that is "
               "not met is reported, never hidden: see the Validation panel on the page named.")

st.subheader("Data sources and licences")
st.dataframe(pd.DataFrame([
    {"source": "Mamun et al., Sci. Data 6, 76 (2019), via Catalysis-Hub (MamunHighT2019)",
     "used for": "catalyst model training and validation", "licence": "CC BY 4.0, attribution required"},
    {"source": "Fe-HCl-317 (Pham et al., RSC Adv. 2024)", "used for": "inhibitor model",
     "licence": "⚠️ CC BY-NC (paper); data repository unlicensed: demo / non-commercial use only"},
    {"source": "UMA uma-s-1p2p1 (Meta FAIR Chemistry)", "used for": "physics check of the catalyst model",
     "licence": "FAIR Chemistry License v1: redistribution allowed with this licence; credit UMA; "
                "Acceptable Use Policy applies"},
]), hide_index=True, width="stretch")
with st.expander("FAIR Chemistry License (UMA)"):
    st.text(core.licence_text())
st.caption(f"Artifacts read from: {s['workdir']}")
