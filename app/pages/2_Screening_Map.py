"""Screening Map: every surface in two adsorbate energies (C vs O by default), coloured by the
applicability domain, a ranked table and a DFT-ready export of the top candidates."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import altair as alt
import streamlit as st
from common import EV, core, not_ready, page, screening_map

from catscreen.common.io import load_config

s = page("Screening Map", "🗺️")
st.title("Screening Map")
if not s["screening_map"]:
    not_ready("The screening map", "It is built by `make phase2` once the Mamun dataset is downloaded. "
              "For a look before that, run `make app-preview`.")
    st.stop()

sm = screening_map()
order = load_config()["module_a"]["adsorbates"]
gate = (core.read_json("models", "a_model_card.json") or {}).get("gate", {})
ads_list = [a for a in order if a in set(sm["adsorbate"])]
missed = [a for a in ads_list if not gate.get(a, {}).get("show_in_app", False)]
if missed and not st.checkbox(f"Also show adsorbates that missed their accuracy target ({', '.join(missed)})",
                              help="Hidden by default, as the acceptance criteria require."):
    ads_list = [a for a in ads_list if a not in missed]
if len(ads_list) < 1:
    st.warning("No adsorbate met its accuracy target in validation; tick the box above to see indicative values.")
    st.stop()
c = st.columns([1, 1, 2])
x_ads = c[0].selectbox("x axis", ads_list, index=ads_list.index("C") if "C" in ads_list else 0)
y_ads = c[1].selectbox("y axis", ads_list,
                       index=ads_list.index("O") if "O" in ads_list else min(1, len(ads_list) - 1))
families = c[2].multiselect("Highlight element families",
                            ["Ni", "Pt", "Cu", "Ni-Cu", "Pd", "Co", "Ni-Pt", "Cu-Pt"],
                            default=["Ni", "Pt", "Cu", "Ni-Cu"])

w = core.pivot_map(sm, x_ads, y_ads)
w["domain"] = w["in_domain"].map({True: "inside domain", False: "outside domain"})
w["highlight"] = core.highlight_mask(w["element_pair"], families)
w["label"] = w["composition"].where(w["highlight"], "")
tip = ["composition", "bulk_structure",
       alt.Tooltip("x_pred_min_eV:Q", format="+.2f", title=f"{x_ads}* (eV)"),
       alt.Tooltip("x_halfwidth_eV:Q", format=".2f", title=f"{x_ads}* ± (eV)"),
       alt.Tooltip("y_pred_min_eV:Q", format="+.2f", title=f"{y_ads}* (eV)"),
       alt.Tooltip("y_halfwidth_eV:Q", format=".2f", title=f"{y_ads}* ± (eV)"), "domain"]
base = alt.Chart(w).encode(
    x=alt.X("x_pred_min_eV:Q", title=f"{x_ads}*  {EV}", scale=alt.Scale(zero=False)),
    y=alt.Y("y_pred_min_eV:Q", title=f"{y_ads}*  {EV}", scale=alt.Scale(zero=False)))
pts = base.mark_circle(opacity=0.55).encode(
    color=alt.Color("domain:N", scale=alt.Scale(domain=["inside domain", "outside domain"],
                                                range=["#1f6f8b", "#d1495b"]), title=None),
    size=alt.condition(alt.datum.highlight, alt.value(140), alt.value(30)), tooltip=tip)
ring = base.transform_filter(alt.datum.highlight).mark_circle(size=140, fill=None, stroke="black",
                                                              strokeWidth=1.5)
labels = base.transform_filter(alt.datum.highlight).mark_text(dx=8, dy=-8, fontSize=11, align="left") \
    .encode(text="label:N")
st.altair_chart((pts + ring + labels).properties(height=520).interactive(), width="stretch")
st.caption(f"{len(w)} surfaces · {int(w['in_domain'].sum())} inside the domain for both adsorbates · hover "
           "for the 90 % interval · black ring = highlighted element family.")

st.subheader("Ranked candidates")
r = st.columns([1, 1.4, 1, 1])
ads = r[0].selectbox("Adsorbate", ads_list, index=ads_list.index(x_ads))
mode = r[1].radio("Rank by", ["strongest binding", "closest to a target energy"], horizontal=True)
target = r[2].number_input("Target (eV)", value=0.0, step=0.1, disabled=mode == "strongest binding")
only_in = r[3].checkbox("Inside domain only", value=True)
top = core.rank(sm, ads, 10, None if mode == "strongest binding" else target, only_in)
show = top[["composition", "facet", "bulk_structure", "pred_min_eV", "halfwidth_eV", "best_site",
            "in_domain", "dft_min_eV"]].rename(columns={
                "pred_min_eV": "predicted (eV)", "halfwidth_eV": "± 90 % (eV)", "best_site": "site",
                "in_domain": "inside domain", "dft_min_eV": "DFT (eV)"})
st.dataframe(show, hide_index=True, width="stretch",
             column_config={c: st.column_config.NumberColumn(format="%+.2f")
                            for c in ["predicted (eV)", "± 90 % (eV)", "DFT (eV)"]})

if len(top):
    if st.button(f"Prepare DFT export for these {len(top)} surfaces"):
        with st.spinner("Writing POSCAR / INCAR / KPOINTS / Quantum ESPRESSO inputs…"):
            st.session_state["export"] = (ads, core.export_zip(ads, top))
    if st.session_state.get("export", (None,))[0] == ads:
        st.download_button("Download ZIP", st.session_state["export"][1],
                           file_name=f"catscreen_{ads}_top{len(top)}.zip", mime="application/zip")
        st.caption("Initial geometries for relaxation (bottom two layers fixed), Mamun-matched settings and "
                   "a README with references. Slabs marked 'approximate' use a Vegard's-law lattice constant.")
