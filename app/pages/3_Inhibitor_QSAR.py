"""Inhibitor QSAR: IE % for one molecule with interval, applicability domain (similarity + leverage),
top-5 SHAP explanation, xTB descriptors and the nearest training molecules."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import altair as alt
import pandas as pd
import streamlit as st
from common import core, not_ready, page, validation_b

s = page("Inhibitor QSAR", "🧫")
st.title("Corrosion inhibitor QSAR")
if not s["module_b"]:
    not_ready("The inhibitor model", "Run `make phase4`.")
    st.stop()

card = core.read_json("models", "b_model_card.json")
st.caption(f"Predicts inhibition efficiency for: {card['conditions']}. Other metals, media or "
           "concentrations are outside the model's scope.")


@st.cache_data(show_spinner=False)
def examples() -> pd.DataFrame:
    return core.b_examples()


@st.cache_data(show_spinner=False, max_entries=256)
def predict(smiles: str) -> dict:
    return core.b_predict(smiles)


ex = examples()
choice = st.selectbox("Example molecules", ["(type your own below)"] + ex["label"].tolist(), index=1)
default = ex.loc[ex["label"] == choice, "smiles"].iloc[0] if choice in set(ex["label"]) else ""
smiles = st.text_input("SMILES", value=default, help="Any organic molecule; salts are reduced to the parent.")
if not smiles.strip():
    st.stop()

with st.spinner("Computing descriptors (GFN2-xTB in water, about 3 s for a new molecule)…"):
    try:
        r = predict(smiles.strip())
    except core.InputError as exc:
        st.error(str(exc))
        st.stop()

left, right = st.columns([1, 1.6])
with left:
    st.image(core.mol_svg(r["std_smiles"]), caption=r["std_smiles"], width="stretch")
with right:
    m = st.columns(2)
    m[0].metric("Predicted IE", f"{r['ie_percent']:.1f} %")
    m[1].metric("90 % interval", f"{r['interval_90'][0]:.0f}–{r['interval_90'][1]:.0f} %")
    if r["in_domain"]:
        st.success(f"**Inside the applicability domain**: a training molecule is similar enough (Tanimoto "
                   f"{r['max_tanimoto']:.2f} ≥ {r['tanimoto_min']}) and its descriptors are within the "
                   f"training range (leverage {r['leverage']:.3f} ≤ h* {r['h_star']:.3f}).", icon="✅")
    else:
        why = []
        if r["max_tanimoto"] < r["tanimoto_min"]:
            why.append(f"no similar training molecule (max Tanimoto {r['max_tanimoto']:.2f} < "
                       f"{r['tanimoto_min']})")
        if r["leverage"] > r["h_star"]:
            why.append(f"descriptors outside the training range (leverage {r['leverage']:.3f} > "
                       f"h* {r['h_star']:.3f})")
        st.warning("**Outside the applicability domain**: " + "; ".join(why) +
                   ". Treat the number as unreliable.", icon="⚠️")
    for w in r["warnings"]:
        if "applicability domain" not in w:
            st.info(w)
    measured = ex.loc[ex["smiles"] == smiles.strip(), "measured"]
    if len(measured) and pd.notna(measured.iloc[0]):
        st.caption(f"Measured IE for this test-set molecule: **{measured.iloc[0]:.1f} %** (never used for "
                   "training or model selection).")
    st.caption(f"Model: {r['model']} · "
               f"{'RDKit + xTB descriptors' if r['model'] == 'b_model' else 'RDKit-only fallback'}")

st.subheader("Why this prediction")
sh = pd.DataFrame(r["explanation"])
if len(sh):
    sh["direction"] = sh["contribution_ie_percent"].map(lambda v: "raises IE" if v > 0 else "lowers IE")
    st.altair_chart(alt.Chart(sh).mark_bar().encode(
        x=alt.X("contribution_ie_percent:Q", title="contribution to the prediction (IE %)"),
        y=alt.Y("feature:N", sort=None, title=None),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["raises IE", "lowers IE"],
                                                       range=["#2a9d8f", "#d1495b"]), title=None),
        tooltip=["feature", alt.Tooltip("value:Q", format=".3g", title="descriptor value"),
                 alt.Tooltip("contribution_ie_percent:Q", format="+.2f", title="IE % contribution")]),
        width="stretch")
    st.caption("Top-5 SHAP contributions relative to the average training molecule.")

c1, c2 = st.columns(2)
with c1:
    st.markdown("**GFN2-xTB descriptors** (ALPB water)")
    xt = core.xtb_table(r["inchikey"])
    if xt is None:
        st.caption("Not available for this molecule (the RDKit-only model was used).")
    else:
        st.dataframe(xt, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.3f") for c in xt.columns[1:]})
        st.caption("GFN2 orbital energies are qualitative; ΔN uses φ(Fe) = 4.82 eV and is a descriptor only.")
with c2:
    st.markdown("**Nearest training molecules**")
    for n in r["neighbours"]:
        a, b = st.columns([1, 1.3])
        a.image(core.mol_svg(n["smiles"], (220, 140)), width="stretch")
        b.markdown(f"{n['name']}  \nmeasured IE **{n['ie_percent']:.1f} %**  \nTanimoto {n['tanimoto']:.2f}")

with st.expander("Validation: how good is the inhibitor model?"):
    validation_b(card)
