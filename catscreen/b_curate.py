"""B2 — Curate inhibitor structures and targets.

Steps, each logged to curation_log.csv so every dropped molecule has a reason:
  1. Parse SMILES; keep the largest organic fragment (drops Br-/Cl- counter-ions of
     quaternary ammonium salts, keeping the active cation), neutralise where chemically
     possible, canonical tautomer, canonical SMILES, InChIKey.
  2. Reject inorganics, metal-containing species and fragments under 4 heavy atoms.
  3. Merge duplicates by InChIKey: mean IE if the spread is within tolerance, else drop.
  4. Remove the demo molecule(s) and close analogues (Morgan Tanimoto above threshold)
     into demo_holdout.csv, so the demo comparison is a genuine out-of-sample prediction.
  5. Split off rows outside the primary condition family into inhibitors_secondary.csv.

    python -m catscreen.b_curate
"""

from __future__ import annotations

import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

from catscreen.common.io import get_logger, load_config, path, save_table

RDLogger.DisableLog("rdApp.*")
log = get_logger("b_curate")

ORGANIC = {"C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "Si", "Se"}
SALT_METALS = {"Li", "Na", "K", "Rb", "Cs", "Mg", "Ca"}
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_UNCHARGER = rdMolStandardize.Uncharger()
_CHOOSER = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
_TAUTOMER = rdMolStandardize.TautomerEnumerator()
_TAUTOMER.SetMaxTautomers(200)


class CurationError(ValueError):
    """Raised with a human-readable reason when a molecule is rejected."""


def counterions(smiles: str) -> str:
    """Fragments other than the largest organic one, e.g. '[Br-]' or the TFSI anion ('' if none).

    Kept as its own column because for ionic liquids the anion changes IE% (Fe-HCl-317 has the
    same imidazolium cation with FSI- and TFSI- differing by ~13 points), so salts must not be
    merged on the parent cation alone.
    """
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return ""
    frags = Chem.GetMolFrags(mol, asMols=True)
    if len(frags) < 2:
        return ""
    parent = Chem.MolToSmiles(_CHOOSER.choose(mol))
    return ".".join(sorted(Chem.MolToSmiles(f) for f in frags if Chem.MolToSmiles(f) != parent))


def standardise(smiles: str) -> tuple[str, str]:
    """Return (standardised parent SMILES, parent InChIKey) or raise CurationError."""
    if not isinstance(smiles, str) or not smiles.strip():
        raise CurationError("missing SMILES")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise CurationError("invalid SMILES")
    # Element check on the largest fragment BEFORE Cleanup: Cleanup's metal disconnector would
    # silently turn an organometallic (e.g. CC[Fe]) into its organic ligand.
    # Alkali/alkaline-earth atoms drawn covalently (e.g. losartan potassium, N-K) are salts and
    # are disconnected by Cleanup; transition metals mean a genuine complex and are rejected.
    elements = {a.GetSymbol() for a in _CHOOSER.choose(mol).GetAtoms()}
    if not elements <= ORGANIC | SALT_METALS:
        raise CurationError(f"non-organic element(s): {sorted(elements - ORGANIC - SALT_METALS)}")
    mol = rdMolStandardize.Cleanup(mol)
    mol = _CHOOSER.choose(mol)
    elements = {a.GetSymbol() for a in mol.GetAtoms()}
    if "C" not in elements:
        raise CurationError("no carbon (inorganic)")
    if not elements <= ORGANIC:
        raise CurationError(f"non-organic element(s): {sorted(elements - ORGANIC)}")
    if mol.GetNumHeavyAtoms() < 4:
        raise CurationError("fewer than 4 heavy atoms")
    mol = _UNCHARGER.uncharge(mol)
    try:
        mol = _TAUTOMER.Canonicalize(mol)
    except Exception as exc:  # noqa: BLE001 — enumeration can fail on exotic rings; keep input form
        log.debug("tautomer canonicalisation skipped for %s: %s", smiles, exc)
    return Chem.MolToSmiles(mol), Chem.MolToInchiKey(mol)


def fingerprint(smiles: str):
    return _MORGAN.GetFingerprint(Chem.MolFromSmiles(smiles))


def merge_duplicates(df: pd.DataFrame, tol: float, log_rows: list) -> pd.DataFrame:
    out = []
    for _, g in df.groupby(["inchikey", "counterion"], sort=False):
        spread = g["ie_percent"].max() - g["ie_percent"].min()
        if len(g) > 1 and spread > tol:
            for _, r in g.iterrows():
                log_rows.append((r["name"], r["smiles"], f"duplicate with IE spread {spread:.1f} > {tol}"))
            continue
        row = g.iloc[0].copy()
        row["ie_percent"] = g["ie_percent"].mean()
        row["n_merged"] = len(g)
        row["ie_spread"] = spread
        if len(g) > 1:
            row["name"] = " | ".join(g["name"].astype(str))
        out.append(row)
    return pd.DataFrame(out).reset_index(drop=True)


def split_demo_holdout(df: pd.DataFrame, demo: list[dict], threshold: float):
    demo_fps = [(d["name"], fingerprint(standardise(d["smiles"])[0])) for d in demo]
    best = [max((DataStructs.TanimotoSimilarity(fingerprint(s), dfp), n) for n, dfp in demo_fps)
            for s in df["std_smiles"]]
    df = df.assign(sim_to_demo=[b[0] for b in best], nearest_demo=[b[1] for b in best])
    hold = df["sim_to_demo"] > threshold
    return df[~hold].drop(columns=["sim_to_demo", "nearest_demo"]), df[hold]


def curate() -> None:
    cfg = load_config()["module_b"]
    src = path("raw", "b", "inhibitors_collected.csv")
    df = pd.read_csv(src)
    log_rows: list[tuple[str, str, str]] = []

    std, keys = [], []
    for _, r in df.iterrows():
        try:
            s, k = standardise(r["smiles"])
        except CurationError as exc:
            log_rows.append((r["name"], r["smiles"], str(exc)))
            s, k = None, None
        std.append(s)
        keys.append(k)
    df = df.assign(std_smiles=std, inchikey=keys, counterion=df["smiles"].map(counterions))
    df = df[df["inchikey"].notna()]
    log.info("standardised %d / %d", len(df), len(std))

    is_primary = df["primary_family"].astype(str).str.lower().eq("true")
    primary = merge_duplicates(df[is_primary], cfg["duplicate_ie_tolerance"], log_rows)
    secondary = merge_duplicates(df[~is_primary], cfg["duplicate_ie_tolerance"], log_rows)
    secondary = secondary.assign(in_primary=secondary["inchikey"].isin(primary["inchikey"]))

    primary, holdout = split_demo_holdout(primary, cfg["demo_molecules"], cfg["demo_holdout_similarity"])
    for _, r in holdout.iterrows():
        log_rows.append((r["name"], r["smiles"],
                         f"demo holdout (Tanimoto {r['sim_to_demo']:.2f} to {r['nearest_demo']})"))
    secondary, sec_hold = split_demo_holdout(secondary, cfg["demo_molecules"], cfg["demo_holdout_similarity"])

    save_table(primary, path("processed", "inhibitors_curated.csv"), inputs=[src],
               condition="carbon steel, 1 M HCl, 25-30 C, 1 mM, EIS")
    save_table(secondary, path("processed", "inhibitors_secondary.csv"), inputs=[src],
               note="mixed/unknown conditions; not for training the primary model")
    save_table(pd.concat([holdout, sec_hold]), path("processed", "demo_holdout.csv"), inputs=[src])
    pd.DataFrame(log_rows, columns=["name", "smiles", "reason"]).to_csv(
        path("processed", "curation_log.csv"), index=False)

    log.info("primary %d | secondary %d (%d overlap primary) | demo holdout %d | rejected/held %d",
             len(primary), len(secondary), int(secondary["in_primary"].sum()),
             len(holdout) + len(sec_hold), len(log_rows))
    print(primary["ie_percent"].describe().round(2).to_string())


if __name__ == "__main__":
    curate()
