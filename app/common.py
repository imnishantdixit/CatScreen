"""Shared UI helpers for every page: path setup, page header, synthetic banner, cached loaders,
validation expanders. All science lives in catscreen.app_core; this file only renders."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import pandas as pd
import streamlit as st

from catscreen import app_core as core

EV = core.ENERGY_LABEL


def page(title: str, icon: str) -> dict:
    st.set_page_config(page_title=f"CatScreen · {title}", page_icon=icon, layout="wide")
    s = core.status()
    if s["synthetic"]:
        st.error("**PREVIEW MODE: Module A is trained on SYNTHETIC data.** Catalyst numbers on this "
                 "page are not real results. Module B (inhibitors) uses the real model.", icon="⚠️")
    return s


@st.cache_resource(show_spinner="Loading the catalyst model…")
def module_a() -> dict:
    return core.load_a()


@st.cache_data(show_spinner=False)
def screening_map() -> pd.DataFrame:
    return core.load_map()


@st.cache_resource(show_spinner="Loading UMA (first time only, about a minute)…")
def uma_calculator():
    from catscreen.a_uma import get_calculator
    from catscreen.common.io import load_config
    return get_calculator("uma", load_config()["module_a"]["uma"])


def not_ready(what: str, how: str) -> None:
    st.info(f"**{what} is not available yet.** {how}", icon="ℹ️")


def ev(x, nd: int = 2) -> str:
    return "—" if x is None or pd.isna(x) else f"{x:+.{nd}f} eV"


def show_figure(name: str, caption: str) -> None:
    f = core.figure(name)
    if f:
        st.image(str(f), caption=caption, width="stretch")
    else:
        st.caption(f"({caption}: figure not generated yet)")


def _num(cols):
    return {c: st.column_config.NumberColumn(format="%.3f") for c in cols}


def validation_a(card: dict) -> None:
    """Module A validation: both splits, baselines, error vs domain distance, conformal coverage."""
    rows = []
    for split in ("composition", "element_pair"):
        s = card["splits"].get(split)
        if not s:
            continue
        for ads, m in s["xgb"].items():
            rows.append({
                "split": "unseen compositions" if split == "composition" else "unseen element pairs",
                "adsorbate": ads, "XGBoost MAE (eV)": m["mae"],
                "most-stable-site MAE (eV)": s.get("xgb_site_min", {}).get(ads, {}).get("mae"),
                "adsorbate-mean MAE (eV)": s["baseline_adsorbate_mean"].get(ads, {}).get("mae"),
                "linear site model MAE (eV)": s["baseline_linear_site"].get(ads, {}).get("mae"),
                "scaling relation MAE (eV)": s.get("baseline_scaling_oracle_parent", {}).get(ads, {}).get("mae"),
                "90 % interval ± (eV)": s["conformal_halfwidth_eV"].get(ads),
                "interval coverage": s["conformal_coverage"].get(ads),
            })
    df = pd.DataFrame(rows)
    st.markdown("**Held-out error by split and adsorbate** (lower is better; baselines for reference)")
    st.dataframe(df, hide_index=True, width="stretch", column_config=_num(df.columns[2:]))
    c1, c2 = st.columns(2)
    with c1:
        show_figure("a_parity_composition.png", "Parity: unseen compositions")
    with c2:
        show_figure("a_parity_element_pair.png", "Parity: unseen element pairs")
    d = card["splits"]["composition"].get("domain", {})
    if d:
        q = d.get("mae_by_distance_quintile", [])
        st.markdown("**Error vs distance from the training data** (unseen compositions)")
        st.bar_chart(pd.DataFrame({"MAE (eV)": q}, index=[f"Q{i + 1}" for i in range(len(q))]),
                     x_label="distance quintile (Q1 = closest)", y_label="MAE (eV)")
        st.caption(f"Flagged as outside the domain: {100 * d['frac_flagged']:.1f} % of held-out rows; "
                   f"MAE inside {d['mae_in_domain']:.3f} eV vs flagged {d['mae_flagged']:.3f} eV.")
    lomo = card["splits"].get("leave_one_metal_out")
    if lomo:
        st.markdown("**Leave-one-metal-out stress test** (every surface containing the metal held out)")
        st.dataframe(pd.DataFrame([{"metal": m, "n test rows": v["n_test"],
                                    **{f"{a} MAE (eV)": x["mae"] for a, x in v["by_adsorbate"].items()}}
                                   for m, v in lomo.items()]), hide_index=True, width="stretch")


def validation_b(card: dict) -> None:
    full = card["models"]["full"]
    t, s, y = full["external_test"], full["selected"], full["y_randomisation"]
    c = st.columns(4)
    c[0].metric("External test R²", f"{t['r2']:.2f}", help="Q²_F2 on the locked scaffold test set")
    c[1].metric("CV R² (5×5 scaffold)", f"{s['r2_mean']:.2f} ± {s['r2_sd']:.2f}")
    c[2].metric("Test MAE", f"{t['mae']:.1f} IE %")
    c[3].metric("Y-randomisation", "passed" if y["pass"] else "FAILED",
                help=f"scrambled-label CV R²: mean {y['r2_scrambled_mean']:.2f}, max {y['r2_scrambled_max']:.2f}")
    g = card["gate"]
    if not g["r2_pass"]:
        st.warning(f"External R² {g['external_r2']:.2f} is below the project target of {g['r2_target']}. "
                   "Use predictions to support screening and ranking, not as measured values.")
    c1, c2 = st.columns(2)
    with c1:
        show_figure("b_parity_yrand.png", "Parity (train CV and external test) and Y-randomisation")
    with c2:
        show_figure("b_williams.png", "Williams plot: leverage vs standardised residual")
    st.markdown("**Candidates compared by cross-validation** (training set only)")
    st.dataframe(pd.DataFrame(full["cv_table"]).round(3), hide_index=True, width="stretch")
    st.caption(f"Selected {s['model']} on the {s['target']} target. Test molecules inside the domain: "
               f"{100 * t['in_domain_fraction']:.0f} %; MAE inside {t['mae_in_domain']:.1f} vs outside "
               f"{t['mae_out_of_domain']:.1f} IE %. 90 % interval coverage on test: {t['conformal_coverage']:.2f}.")
