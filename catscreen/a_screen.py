"""A4b — Precompute the screening map: predicted minimum adsorption energy for every surface in
the dataset space and every in-scope adsorbate, including pairs DFT never computed.

Site enumeration is data-driven: for each (bulk structure, facet) we use the set of
(site_type, ensemble) labels that occur in the Mamun data (A1: 4, L1_2: 9, L1_0: 10 per the
paper), so no site templates are invented. The app reads this table and never trains.

    python -m catscreen.a_screen
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from catscreen.a_features import featurize
from catscreen.common.io import get_logger, load_config, path, save_table

log = get_logger("a_screen")

SURFACE_COLS = ["composition", "facet", "bulk_structure", "element_A", "element_B", "frac_A", "element_pair"]


def site_templates(clean: pd.DataFrame) -> pd.DataFrame:
    s = clean[~clean["is_subsurface"].astype(bool) & clean["site_type"].notna()]
    return s[["bulk_structure", "facet", "site_type", "site_ensemble"]].drop_duplicates()


def candidate_rows(clean: pd.DataFrame, adsorbates: list[str]) -> pd.DataFrame:
    surfaces = clean[SURFACE_COLS].drop_duplicates(["composition", "facet"])
    grid = surfaces.merge(site_templates(clean), on=["bulk_structure", "facet"])
    return grid.merge(pd.DataFrame({"adsorbate": adsorbates}), how="cross")


def screen(clean: pd.DataFrame, bundle: dict, adsorbates: list[str], show: dict) -> pd.DataFrame:
    rows = candidate_rows(clean, adsorbates).reset_index(drop=True)
    X = featurize(rows)[bundle["features"]].astype(float)
    rows["pred_eV"] = bundle["model"].predict(X)
    rows["ad_distance"] = bundle["domain"].distance(X)
    best = rows.loc[rows.groupby(["composition", "facet", "adsorbate"])["pred_eV"].idxmin()].copy()
    best["best_site"] = best["site_type"] + "|" + best["site_ensemble"].fillna("")
    best["halfwidth_eV"] = best["adsorbate"].map(bundle["conformal_halfwidth_eV"])
    best["in_domain"] = best["ad_distance"] <= bundle["domain"].threshold
    dft = (clean[~clean["is_subsurface"].astype(bool)]
           .groupby(["composition", "facet", "adsorbate"])["energy_eV"].min().rename("dft_min_eV"))
    best = best.join(dft, on=["composition", "facet", "adsorbate"])
    best["show_in_app"] = best["adsorbate"].map(lambda a: bool(show.get(a, {}).get("show_in_app", False)))
    keep = SURFACE_COLS + ["adsorbate", "pred_eV", "halfwidth_eV", "best_site", "ad_distance",
                           "in_domain", "dft_min_eV", "show_in_app"]
    return best[keep].rename(columns={"pred_eV": "pred_min_eV"}).reset_index(drop=True)


def main() -> None:
    cfg = load_config()["module_a"]
    clean_p, model_p = path("processed", "mamun_clean.parquet"), path("models", "a_xgb.joblib")
    card = json.loads(path("models", "a_model_card.json").read_text())
    out = screen(pd.read_parquet(clean_p), joblib.load(model_p), cfg["adsorbates"], card.get("gate", {}))
    save_table(out, path("processed", "screening_map.parquet"), inputs=[clean_p, model_p])
    log.info("screening map: %d surface-adsorbate pairs (%d without DFT), %.1f%% in domain",
             len(out), int(out["dft_min_eV"].isna().sum()), 100 * out["in_domain"].mean())
    log.info("median |pred - DFT| on computed pairs: %.3f eV",
             float(np.nanmedian((out["pred_min_eV"] - out["dft_min_eV"]).abs())))


if __name__ == "__main__":
    main()
