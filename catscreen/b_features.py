"""B3 — Descriptors for Module B (corrosion inhibitor IE%).

Blocks per molecule (standardised parent from b_curate):
  * rd_*   : RDKit 2D descriptors (CalcMolDescriptors; Ipc dropped: unbounded and numerically unstable).
  * xtb_*  : GFN2-xTB (tblite) in ALPB water on the lowest-energy of N ETKDGv3/MMFF conformers
             (GFN2 single points; tblite has no optimiser): HOMO, LUMO, gap, dipole, chi, eta,
             dN (electron transfer to Fe, convention in config.yaml), condensed Fukui f- (from
             Mulliken charges of the N-1 electron system on the same geometry), max over N/S/O.
  * xtbH_* : the same for the form protonated at the most basic site (in 1 M HCl most amines,
             imidazoles, pyridines and anilines are protonated; BUILD_PLAN review #9), plus
             dE_prot = E(protonated) - E(neutral) in solution as a relative basicity descriptor.

Results are cached per InChIKey in data/cache/xtb/ so reruns and the app never recompute.
Failures and timeouts are logged and leave NaN (the RDKit-only fallback model covers them).

    python -m catscreen.b_features
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from catscreen.common.io import get_logger, load_config, path, save_table

log = get_logger("b_features")
RDLogger.DisableLog("rdApp.*")

HARTREE_EV = 27.211386245988
BOHR_A = 0.529177210903
EAU_DEBYE = 2.541746473
DROP_RD = {"Ipc"}
XTB_KEYS = ["homo_eV", "lumo_eV", "gap_eV", "dipole_D", "chi_eV", "eta_eV", "dN",
            "fminus_max_NSO", "fminus_max_N", "fminus_max_S", "fminus_max_O"]

# Most basic site first; approximate aqueous pKa(BH+) order. The first match is protonated.
BASIC_SITES = [
    ("aliphatic_amine", "[NX3;+0;!$(N-[!#6;!#1]);!$(N-[#6]=[#7,#8,#16]);!$(N-a);!$(N-[CX3]);!$(N-[CX2])]"),
    ("amidine_guanidine", "[NX2;+0;!a;!$(N-[#7,#8])]=[CX3]-[NX3]"),
    ("imidazole_like", "[nX2;+0;H0;r5;$(n:c:[nX3])]"),
    ("pyridine_like", "[nX2;+0;H0;r6]"),
    ("aniline", "[NX3;+0;H2,H1;$(N-a);!$(N-[#6]=[#7,#8,#16])]"),
    ("imine", "[NX2;+0;!a]=[#6]"),
]
_BASIC = [(name, Chem.MolFromSmarts(s)) for name, s in BASIC_SITES]


# --------------------------------------------------------------------------- RDKit
def rdkit_descriptors(smiles: str) -> dict[str, float]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smiles!r}")
    d = Descriptors.CalcMolDescriptors(mol)
    return {f"rd_{k}": (float(v) if v is not None and np.isfinite(v) else np.nan)
            for k, v in d.items() if k not in DROP_RD}


def scaffold(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol) if mol is not None else ""


def protonate(smiles: str) -> tuple[str | None, str | None]:
    """Protonate the most basic site. Returns (SMILES, site type) or (None, None)."""
    mol = Chem.MolFromSmiles(smiles)
    if Chem.GetFormalCharge(mol) > 0:  # permanent cations (ionic liquids, dyes) are already charged
        return None, "already_cationic"
    for name, patt in _BASIC:
        hits = mol.GetSubstructMatches(patt)
        if hits:
            rw = Chem.RWMol(mol)
            atom = rw.GetAtomWithIdx(hits[0][0])
            atom.SetNumExplicitHs(atom.GetTotalNumHs() + 1)
            atom.SetFormalCharge(atom.GetFormalCharge() + 1)
            atom.SetNoImplicit(True)
            Chem.SanitizeMol(rw)
            return Chem.MolToSmiles(rw), name
    return None, None


# --------------------------------------------------------------------------- xTB
def conformers(smiles: str, n: int, seed: int):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n, params=params))
    if not cids:
        params.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n, params=params))
    if not cids:
        raise RuntimeError("conformer embedding failed")
    if AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=2000)
    else:
        AllChem.UFFOptimizeMoleculeConfs(mol, maxIters=2000)
    return mol, cids


def singlepoint(numbers, pos_A, charge: int, solvent: str):
    from tblite.interface import Calculator
    uhf = int((numbers.sum() - charge) % 2)
    calc = Calculator("GFN2-xTB", numbers, pos_A / BOHR_A, charge=float(charge), uhf=uhf)
    calc.set("verbosity", 0)
    calc.add("alpb-solvation", solvent)
    return calc.singlepoint()


def xtb_variant(smiles: str, n_conf: int, solvent: str, phi: float, eta_fe: float, seed: int) -> dict:
    mol, cids = conformers(smiles, n_conf, seed)
    charge = Chem.GetFormalCharge(mol)
    z = np.array([a.GetAtomicNum() for a in mol.GetAtoms()])
    best = None
    for cid in cids:
        pos = mol.GetConformer(cid).GetPositions()
        res = singlepoint(z, pos, charge, solvent)
        e = float(res.get("energy"))
        if best is None or e < best[0]:
            best = (e, pos, res)
    energy, pos, res = best
    eps = np.asarray(res.get("orbital-energies")) * HARTREE_EV
    # xTB treats valence electrons only: count occupied orbitals from the occupations, not from Z.
    n_occ = round(float(np.sum(res.get("orbital-occupations"))) / 2)
    homo, lumo = float(eps[n_occ - 1]), float(eps[n_occ])
    chi, eta = -(homo + lumo) / 2, (lumo - homo) / 2
    q_n = np.asarray(res.get("charges"))
    q_cat = np.asarray(singlepoint(z, pos, charge + 1, solvent).get("charges"))
    fminus = q_cat - q_n  # electron population lost from atom k on removing one electron

    def fmax(symbols):
        sel = [i for i, a in enumerate(mol.GetAtoms()) if a.GetSymbol() in symbols]
        return float(fminus[sel].max()) if sel else 0.0

    return {
        "energy_Eh": energy, "homo_eV": homo, "lumo_eV": lumo, "gap_eV": lumo - homo,
        "dipole_D": float(np.linalg.norm(res.get("dipole")) * EAU_DEBYE),
        "chi_eV": chi, "eta_eV": eta, "dN": (phi - chi) / (2 * (eta_fe + eta)),
        "fminus_max_NSO": fmax({"N", "S", "O"}), "fminus_max_N": fmax({"N"}),
        "fminus_max_S": fmax({"S"}), "fminus_max_O": fmax({"O"}),
    }


def xtb_molecule(smiles: str, fcfg: dict, seed: int) -> dict:
    """Neutral + protonated xTB descriptors for one molecule (worker entry point)."""
    out = {"status": "ok", "error": ""}
    args = (fcfg["n_conformers"], fcfg["solvent"], fcfg["phi_Fe_eV"], fcfg["eta_Fe_eV"], seed)
    neutral = xtb_variant(smiles, *args)
    out |= {f"xtb_{k}": neutral[k] for k in XTB_KEYS}
    psmi, site = protonate(smiles)
    out["basic_site"] = site or "none"
    if psmi is None:  # no basic site: protonated features = neutral ones, flagged by basic_site
        out |= {f"xtbH_{k}": neutral[k] for k in XTB_KEYS}
        out["xtbH_dE_prot_eV"] = np.nan
    else:
        prot = xtb_variant(psmi, *args)
        out |= {f"xtbH_{k}": prot[k] for k in XTB_KEYS}
        out["xtbH_dE_prot_eV"] = (prot["energy_Eh"] - neutral["energy_Eh"]) * HARTREE_EV
    return out


def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"


def _safe(args):
    smiles, fcfg, seed = args
    try:
        return xtb_molecule(smiles, fcfg, seed)
    except Exception as exc:  # noqa: BLE001 — any failure becomes a logged NaN row, never a crash
        return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def cached_xtb(table: pd.DataFrame, fcfg: dict, seed: int) -> pd.DataFrame:
    """xTB features for every (inchikey, std_smiles); computes only what the cache lacks."""
    cache_dir = path("cache", "xtb")
    cache_dir.mkdir(parents=True, exist_ok=True)
    todo = list(dict.fromkeys(
        (k, s) for k, s in zip(table["inchikey"], table["std_smiles"], strict=True)
        if not (cache_dir / f"{k}.json").exists()))
    failed: dict[str, dict] = {}
    if todo:
        workers = min(fcfg["workers"], len(todo))
        log.info("xTB: %d molecules to compute (%d workers)", len(todo), workers)
        # "spawn", not "fork": the caller (e.g. predict() after a random forest has run) may hold
        # OpenMP/joblib threads, and forking a multithreaded process can deadlock the child.
        with mp.get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
            jobs = [(k, pool.apply_async(_safe, ((s, fcfg, seed),))) for k, s in todo]
            for i, (key, job) in enumerate(jobs, 1):
                try:
                    res = job.get(timeout=fcfg["timeout_s"])
                except mp.TimeoutError:
                    res = {"status": "failed", "error": f"timeout after {fcfg['timeout_s']} s"}
                if res["status"] == "ok":
                    (cache_dir / f"{key}.json").write_text(json.dumps(res, default=float))
                else:  # never cached: a failure may be transient, so the next call retries
                    log.warning("xTB failed for %s: %s", key, res["error"])
                    failed[key] = res
                if i % 50 == 0:
                    log.info("xTB %d/%d", i, len(jobs))
    rows = [(failed[k] if k in failed else json.loads((cache_dir / f"{k}.json").read_text())) | {"inchikey": k}
            for k in table["inchikey"]]
    return pd.DataFrame(rows).rename(columns={"status": "xtb_status", "error": "xtb_error"})


def featurize(table: pd.DataFrame, with_xtb: bool = True) -> pd.DataFrame:
    """table needs std_smiles and inchikey. Returns one feature row per input row (same index)."""
    cfg = load_config()
    parts = [pd.DataFrame([rdkit_descriptors(s) for s in table["std_smiles"]], index=table.index)]
    if with_xtb:
        x = cached_xtb(table, cfg["module_b"]["features"], cfg["seed"])
        x.index = table.index
        parts.append(x.drop(columns="inchikey"))
    return pd.concat(parts, axis=1)


def main() -> None:
    src = path("processed", "inhibitors_curated.csv")
    df = pd.read_csv(src)
    feats = featurize(df)
    meta = df[["name", "std_smiles", "inchikey", "ie_percent", "counterion"]].copy()
    meta["scaffold"] = df["std_smiles"].map(scaffold)
    out = pd.concat([meta, feats], axis=1)
    n_fail = int((out["xtb_status"] != "ok").sum())
    save_table(out, path("processed", "b_features.parquet"), inputs=[src],
               n_rdkit=int(feats.filter(like="rd_").shape[1]), n_xtb_failed=n_fail,
               xtb=load_config()["module_b"]["features"])
    log.info("features: %d molecules, %d columns, xTB failed for %d; basic sites: %s", len(out),
             feats.shape[1], n_fail, out["basic_site"].value_counts().to_dict())


if __name__ == "__main__":
    main()
