"""B1 — Collect corrosion-inhibitor data into one tidy CSV.

Sources (both downloaded once into data/raw/b/):
  * Fe-HCl-317 (Pham, Le & Son, RSC Adv. 2024, doi:10.1039/d4ra02159b), from
    github.com/pth-lab/Fe-HCl-317-dataset. EIS IE% for 317 organics on carbon steel in
    1 M HCl, 25-30 °C, 1 mM inhibitor. A single condition family, so this is the primary
    training set. The paper is CC BY-NC and the repo has no licence: demo use only.
  * 250-drug QSAR-ARX set (Int. J. Mol. Sci. 2022, 23, 5086, doi:10.3390/ijms23095086)
    supplementary table. IE% on Fe compiled from many papers; concentration, medium and method
    are not recorded per row, so these rows are tagged `primary_family=False` and kept only
    as a secondary set (review item #7: never mix conditions into the training target).

    python -m catscreen.b_collect
"""

from __future__ import annotations

import warnings

import pandas as pd

from catscreen.common.io import get_logger, path, save_table

log = get_logger("b_collect")

COLUMNS = [
    "name", "smiles", "ie_percent", "log_conc_M", "temp_C", "method", "metal", "medium",
    "source", "doi", "licence_note", "primary_family",
]


def load_fe_hcl_317(p) -> pd.DataFrame:
    raw = pd.read_excel(p)
    missing = {"mole_id", "canonical_SMILES", "logc", "IE_exp"} - set(raw.columns)
    if missing:
        raise ValueError(f"Fe-HCl-317 columns changed; missing {missing}")
    return pd.DataFrame({
        "name": "FeHCl317-" + raw["mole_id"].astype(str),
        "smiles": raw["canonical_SMILES"].astype(str).str.strip(),
        "ie_percent": pd.to_numeric(raw["IE_exp"], errors="coerce"),
        "log_conc_M": pd.to_numeric(raw["logc"], errors="coerce"),
        "temp_C": "25-30",
        "method": "EIS",
        "metal": "carbon steel",
        "medium": "1 M HCl",
        "source": "Fe-HCl-317 (Pham et al. 2024)",
        "doi": "10.1039/d4ra02159b",
        "licence_note": "CC BY-NC paper; repo unlicensed; demo use only",
        "primary_family": True,
    })


def load_ijms_drugs(p) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a stray date-formatted cell triggers openpyxl warnings
        raw = pd.read_excel(p)
    raw.columns = [str(c).strip() for c in raw.columns]
    ie_col = next(c for c in raw.columns if c.startswith("IEFe"))
    return pd.DataFrame({
        "name": raw["Common_name"].astype(str).str.strip(),
        "smiles": raw["Canonical_smile"].astype(str).str.strip(),
        "ie_percent": pd.to_numeric(raw[ie_col], errors="coerce"),
        "log_conc_M": float("nan"),
        "temp_C": "unknown",
        "method": "unknown",
        "metal": "Fe/steel (unspecified)",
        "medium": "unknown",
        "source": "QSAR-ARX drugs (IJMS 2022)",
        "doi": "10.3390/ijms23095086",
        "licence_note": "CC BY 4.0",
        "primary_family": False,
    })


def collect() -> pd.DataFrame:
    fe = path("raw", "b", "Fe-HCl-317_dataset.xlsx")
    ij = path("raw", "b", "ijms-2022-drugs_supplementary.xlsx")
    missing = [p.name for p in (fe, ij) if not p.exists()]
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)} in {fe.parent}. These third-party files are not "
                         "redistributed; see data/raw/b/README.md for where to download them.")
    df = pd.concat([load_fe_hcl_317(fe), load_ijms_drugs(ij)], ignore_index=True)[COLUMNS]

    n0 = len(df)
    df = df[df["ie_percent"].notna() & df["smiles"].ne("") & df["smiles"].ne("nan")]
    log.info("dropped %d rows without IE%% or SMILES", n0 - len(df))
    out_of_range = ~df["ie_percent"].between(0, 100)
    if out_of_range.any():
        log.warning("dropping %d rows with IE%% outside 0-100", int(out_of_range.sum()))
        df = df[~out_of_range]

    out = path("raw", "b", "inhibitors_collected.csv")
    save_table(df, out, inputs=[fe, ij])
    log.info("wrote %s: %s", out, df.groupby("source").size().to_dict())
    return df


if __name__ == "__main__":
    collect()
