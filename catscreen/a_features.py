"""A3 — Descriptors for Module A (one row per surface/adsorbate/site).

Three feature blocks (BUILD_PLAN review #2):
  * context  : Magpie statistics of the bulk composition (132), A fraction, bulk structure, facet.
  * site     : properties of the atoms that actually bind the adsorbate, from the Mamun site
               label (e.g. hollow|A_A_B -> [A, A, B] -> mean/min/max of electronegativity,
               d-electron count, d-holes, covalent radius, group, period) plus the B fraction in
               the site. Adsorption is local, so this block should carry most of the signal.
  * labels   : adsorbate and site-type one-hots with FIXED category lists, so a model trained
               on one dataset featurises new surfaces with identical columns.

Optional: if data/raw/dband_centers.csv (element,dband_eV,source) exists, site d-band centre
statistics are added. Values must come from a cited table (e.g. Ruban et al. 1997); none are
hard-coded here.

    python -m catscreen.a_features
"""

from __future__ import annotations

import warnings
from functools import cache

import numpy as np
import pandas as pd

from catscreen.common.io import get_logger, path, save_table

log = get_logger("a_features")

ADSORBATES = ["C", "O", "H", "N", "S", "CH", "CH2", "CH3", "OH"]
SITE_TYPES = ["ontop", "bridge", "hollow", "4fold"]
BULK = ["A1", "L1_2", "L1_0"]
FACETS = ["111", "101"]
SITE_PROPS = {
    "chi": "Electronegativity",
    "nd": "NdValence",
    "dholes": "NdUnfilled",
    "rcov": "CovalentRadius",
    "group": "Column",
    "period": "Row",
}
META = ["id", "composition", "element_pair", "element_A", "element_B", "facet", "bulk_structure",
        "adsorbate", "site_type", "site_ensemble", "energy_eV", "is_min_site", "is_subsurface"]


@cache
def _magpie():
    from matminer.featurizers.composition import ElementProperty
    return ElementProperty.from_preset("magpie")


@cache
def _magpie_data():
    from matminer.utils.data import MagpieData
    return MagpieData()


@cache
def magpie_vector(composition: str) -> tuple:
    from pymatgen.core import Composition
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return tuple(_magpie().featurize(Composition(composition)))


@cache
def element_property(element: str, prop: str) -> float:
    from pymatgen.core import Element
    return float(_magpie_data().get_elemental_property(Element(element), prop))


def load_dband() -> dict[str, float]:
    p = path("raw", "dband_centers.csv")
    if not p.exists():
        return {}
    t = pd.read_csv(p)
    if not {"element", "dband_eV", "source"} <= set(t.columns) or t["source"].isna().any():
        raise ValueError("dband_centers.csv needs element,dband_eV,source with a source on every row")
    return dict(zip(t["element"], t["dband_eV"], strict=True))


def site_atoms(ensemble: str | None, element_a: str, element_b: str) -> list[str]:
    """'A_A_B' -> [A, A, B] as element symbols. Unknown/missing -> []."""
    if not isinstance(ensemble, str) or not ensemble:
        return []
    out = []
    for tok in ensemble.split("_"):
        if tok == "A":
            out.append(element_a)
        elif tok == "B":
            out.append(element_b)
        else:
            return []
    return out


def _stats(vals: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(vals, dtype=float)
    if arr.size == 0 or np.all(np.isnan(arr)):
        return np.nan, np.nan, np.nan
    return float(np.nanmean(arr)), float(np.nanmin(arr)), float(np.nanmax(arr))


def site_block(df: pd.DataFrame, dband: dict[str, float]) -> pd.DataFrame:
    rows = []
    for ens, a, b in zip(df["site_ensemble"], df["element_A"], df["element_B"], strict=True):
        atoms = site_atoms(ens, a, b)
        row = {"site_n_atoms": len(atoms) or np.nan,
               "site_frac_B": (sum(x == b for x in atoms) / len(atoms)) if atoms and a != b else
                              (0.0 if atoms else np.nan)}
        for short, prop in SITE_PROPS.items():
            row[f"site_{short}_mean"], row[f"site_{short}_min"], row[f"site_{short}_max"] = \
                _stats([element_property(x, prop) for x in atoms])
        if dband:
            row["site_dband_mean"], row["site_dband_min"], row["site_dband_max"] = \
                _stats([dband.get(x, np.nan) for x in atoms])
        rows.append(row)
    return pd.DataFrame(rows, index=df.index)


def onehot(series: pd.Series, categories: list[str], prefix: str) -> pd.DataFrame:
    return pd.DataFrame({f"{prefix}_{c}": (series == c).astype(np.int8) for c in categories},
                        index=series.index)


def featurize(df: pd.DataFrame) -> pd.DataFrame:
    """Feature matrix for rows carrying composition, element_A/B, frac_A, facet, bulk_structure,
    adsorbate, site_type and site_ensemble. Works on new (unlabelled) surfaces too."""
    names = _magpie().feature_labels()
    mag = pd.DataFrame([magpie_vector(c) for c in df["composition"]], index=df.index,
                       columns=[f"mag_{n.replace(' ', '_')}" for n in names])
    return pd.concat([
        mag,
        df[["frac_A"]].astype(float),
        onehot(df["bulk_structure"], BULK, "bulk"),
        onehot(df["facet"].astype(str), FACETS, "facet"),
        onehot(df["adsorbate"], ADSORBATES, "ads"),
        onehot(df["site_type"], SITE_TYPES, "site"),
        site_block(df, load_dband()),
    ], axis=1)


def main() -> None:
    src = path("processed", "mamun_clean.parquet")
    df = pd.read_parquet(src)
    X = featurize(df)
    out = pd.concat([df[[c for c in META if c in df.columns]], X], axis=1)
    n_nan_site = int(X["site_chi_mean"].isna().sum())
    if n_nan_site:
        log.warning("%d rows have no site features (unparsed ensemble); XGBoost treats them as missing",
                    n_nan_site)
    save_table(out, path("processed", "a_features.parquet"), inputs=[src],
               n_features=X.shape[1], dband_included=bool(load_dband()))
    log.info("features: %d rows x %d columns", *X.shape)


if __name__ == "__main__":
    main()
