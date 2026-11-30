"""Catalyst Screener: site-resolved adsorption energy for one surface, with interval, domain verdict,
nearest training surfaces and an optional UMA physics check."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import altair as alt
import pandas as pd
import streamlit as st
from common import EV, core, ev, module_a, not_ready, page, uma_calculator, validation_a

from catscreen.common.io import load_config

s = page("Catalyst Screener", "⚛️")
st.title("Catalyst Screener")
if not s["module_a"]:
    not_ready("The catalyst model", "It needs the Mamun dataset (Phase 1: Catalysis-Hub API key), then "
              "`make phase2`. For a look at the app before that, run `make app-preview`.")
    st.stop()

a = module_a()
order = load_config()["module_a"]["adsorbates"]
gate = a["card"].get("gate", {})
adsorbates = [x for x in order if x in a["bundle"]["conformal_halfwidth_eV"]]
missed = [x for x in adsorbates if not gate.get(x, {}).get("show_in_app", False)]
if missed and not st.checkbox(f"Also show adsorbates that missed their accuracy target ({', '.join(missed)})",
                              help="Hidden by default, as the acceptance criteria require."):
    adsorbates = [x for x in adsorbates if x not in missed]
if not adsorbates:
    st.warning("No adsorbate met its accuracy target in validation; tick the box above to see indicative values.")
    st.stop()
c1, c2 = st.columns([2, 1])
text = c1.text_input("Surface composition", value="Ni3Cu",
                     help="Pure metal (Pt), A3B alloy (Ni3Cu, L1₂) or AB alloy (NiCu, L1₀). Case-insensitive.")
ads = c2.selectbox("Adsorbate", adsorbates, index=adsorbates.index("C") if "C" in adsorbates else 0)

try:
    r = core.predict_surface(text, ads, a)
except core.InputError as exc:
    st.error(str(exc))
    st.stop()

sf = r["surface"]
st.caption(f"{sf['composition']} · {sf['bulk_structure'].replace('_', '')} ({sf['facet']}) · element A = "
           f"{sf['element_A']}, B = {sf['element_B']} · "
           f"{'surface in the DFT dataset' if sf['in_dataset'] else 'surface NOT computed in the DFT dataset'}")

m = st.columns([1.3, 1, 1, 1])
m[0].metric(f"Most stable {ads}* binding, {EV}", ev(r["pred_min_eV"]),
            help="Minimum over all adsorption sites, as in the Mamun labels.")
m[1].metric("90 % interval", f"{r['interval_eV'][0]:+.2f} to {r['interval_eV'][1]:+.2f} eV",
            help=f"split-conformal, ± {r['halfwidth_eV']:.2f} eV for {ads}")
m[2].metric("Predicted site", r["best_site"])
m[3].metric("DFT (Mamun)", ev(r["dft_min_eV"]), help="Most stable site in the dataset, if computed.")

if r["in_domain"]:
    st.success(f"**Inside the applicability domain**: {r['reason']}.", icon="✅")
else:
    st.warning(f"**Outside the applicability domain**: {r['reason']}. Treat the number as unreliable.", icon="⚠️")
if not r["model_ok_for_adsorbate"]:
    st.warning(f"The model did not meet its accuracy target for {ads} in validation "
               f"(MAE {r['model_mae_eV']:.2f} eV): indicative only.")
st.caption(f"Prediction time {1000 * r['seconds']:.0f} ms.")

left, right = st.columns([1.2, 1])
with left:
    st.markdown("**Every site** (the minimum is the reported value)")
    ps = r["per_site"].rename(columns={"pred_eV": "predicted (eV)", "dft_eV": "DFT (eV)",
                                       "ad_distance": "domain distance"})
    st.dataframe(ps, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.3f")
                                for c in ["predicted (eV)", "DFT (eV)", "domain distance"]})
    chart = alt.Chart(r["per_site"]).mark_bar().encode(
        x=alt.X("pred_eV:Q", title=f"predicted {EV}"),
        y=alt.Y("site:N", sort=None, title=None),
        color=alt.condition(alt.datum.site == r["best_site"], alt.value("#1f6f8b"), alt.value("#b8c4cc")),
        tooltip=["site", alt.Tooltip("pred_eV:Q", format="+.3f", title="predicted (eV)"),
                 alt.Tooltip("dft_eV:Q", format="+.3f", title="DFT (eV)")])
    st.altair_chart(chart, width="stretch")
with right:
    st.markdown("**Nearest training surfaces** (true DFT energies)")
    st.dataframe(r["neighbours"].rename(columns={"energy_eV": "DFT (eV)"}), hide_index=True,
                 width="stretch",
                 column_config={"DFT (eV)": st.column_config.NumberColumn(format="%+.3f"),
                                "distance": st.column_config.NumberColumn(format="%.2f")})

st.subheader("Physics check with UMA")


def show_uma(u: dict) -> None:
    label = "cached" if u["source"] == "cached" else f"live, {u['seconds']:.0f} s"
    if pd.isna(u.get("raw_min_eV")):
        st.error(f"UMA ({label}): every site relaxation was anomalous (desorbed, dissociated, migrated or "
                 "reconstructed), so no number is shown.")
        return
    val = u.get("uma_eV")
    shown = ev(val) if val is not None and not pd.isna(val) else "uncalibrated"
    st.metric(f"UMA most stable {ads}* ({label})", shown,
              help="UMA energy mapped to the DFT scale by the per-adsorbate calibration "
                   "(fitted on pure metals only)")
    st.caption(f"Best site {u['best_site']} · {u['n_anomalous']} of {u['n_sites']} sites anomalous and "
               f"excluded · slab: {u['slab_source']}"
               + (" (approximate geometry)" if u["slab_source"] == "approximate" else ""))


cached = core.uma_cached(sf["composition"], sf["facet"], ads)
if cached:
    show_uma(cached)
else:
    st.caption("No cached UMA result for this surface and adsorbate.")
if s["uma_weights"]:
    if st.button("Run UMA now", help="Relaxes every site with UMA on this computer. May take minutes."):
        with st.spinner("Relaxing every site with UMA…"):
            try:
                show_uma(core.uma_live(sf, ads, uma_calculator()))
            except core.InputError as exc:
                st.error(str(exc))
else:
    st.button("Run UMA now", disabled=True, help="UMA weights are not installed on this computer.")

with st.expander("Validation: how good is the catalyst model?"):
    validation_a(a["card"])
