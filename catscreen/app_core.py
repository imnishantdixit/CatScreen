"""Service layer for the Streamlit app: pure functions over saved artifacts. Never trains, never
downloads. The pages only render what these return, and tests call them directly.

Workdir = CATSCREEN_WORKDIR (default: repo root). A `SYNTHETIC` marker file in it means Module A is
trained on synthetic data (catscreen.preview) and every page must say so.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from catscreen.common.io import ROOT, load_config, path, workdir

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the app never reaches the network

ENERGY_LABEL = "ΔE_ads (eV) vs gas-phase references"
SITE_ORDER = {"ontop": 0, "bridge": 1, "hollow": 2, "4fold": 3}


class InputError(ValueError):
    """A user-facing, plain-language input problem."""


# --------------------------------------------------------------------------- status
def is_synthetic() -> bool:
    return (workdir() / "SYNTHETIC").exists()


def status() -> dict:
    p = {
        "a_model": path("models", "a_xgb.joblib"), "a_card": path("models", "a_model_card.json"),
        "a_clean": path("processed", "mamun_clean.parquet"),
        "a_map": path("processed", "screening_map.parquet"),
        "b_model": path("models", "b_model.joblib"), "b_card": path("models", "b_model_card.json"),
        "uma_cache": path("cache", "uma_cache.parquet"), "uma_card": path("models", "uma_calibration.json"),
    }
    have = {k: v.exists() for k, v in p.items()}
    return {
        "synthetic": is_synthetic(), "workdir": str(workdir()),
        "module_a": have["a_model"] and have["a_clean"] and have["a_card"],
        "screening_map": have["a_map"], "module_b": have["b_model"] and have["b_card"],
        "uma_cache": have["uma_cache"], "uma_calibration": have["uma_card"],
        "uma_weights": uma_checkpoint() is not None,
    }


def read_json(rel_key: str, name: str) -> dict | None:
    p = path(rel_key, name)
    return json.loads(p.read_text()) if p.exists() else None


def figure(name: str) -> Path | None:
    p = workdir() / "reports" / "figures" / name
    return p if p.exists() else None


# --------------------------------------------------------------------------- Module A
def load_a() -> dict:
    import joblib

    from catscreen.a_features import featurize
    bundle = joblib.load(path("models", "a_xgb.joblib"))
    clean = pd.read_parquet(path("processed", "mamun_clean.parquet"))
    card = json.loads(path("models", "a_model_card.json").read_text())
    featurize(clean.head(1))  # warm matminer/pymatgen so the first prediction is fast
    return {"bundle": bundle, "clean": clean, "card": card,
            "train_elements": set(clean["element_A"]) | set(clean["element_B"])}


def _formula(comp, order) -> str:
    return "".join(f"{e}{'' if comp[e] == 1 else int(comp[e])}" for e in order)


def _case_fix(s: str) -> str:
    """'cuni3' -> 'CuNi3' (two-letter symbols preferred). Strings already in normal case are kept."""
    import re

    from pymatgen.core.periodic_table import Element
    if re.fullmatch(r"([A-Z][a-z]?\d*)+", s):
        return s
    out, i, low = [], 0, s.lower()
    while i < len(low):
        if low[i].isdigit():
            out.append(low[i])
            i += 1
        elif Element.is_valid_symbol(low[i:i + 2].capitalize()) and len(low[i:i + 2]) == 2:
            out.append(low[i:i + 2].capitalize())
            i += 2
        else:
            out.append(low[i].upper())
            i += 1
    return "".join(out)


def normalise_surface(text: str, clean: pd.DataFrame) -> dict:
    """'CuNi3' / 'Ni3Cu' / ' ni3cu ' -> the surface row the model expects. Raises InputError."""
    from pymatgen.core.periodic_table import Element

    from catscreen.a_clean import bulk_structure, parse_composition
    from catscreen.a_slabs import FACET
    from catscreen.a_structures import composition_key
    raw = (text or "").strip()
    if not raw:
        raise InputError("Enter a surface composition, e.g. Ni3Cu, NiCu or Pt.")
    raw = _case_fix(raw.replace(" ", ""))
    comp = parse_composition(raw)
    if not comp or _formula(comp, comp).lower() != raw.lower().replace(" ", ""):
        raise InputError(f"Could not read {text!r} as a composition. Use element symbols, e.g. Ni3Cu.")
    for el in comp:
        if not Element.is_valid_symbol(el):
            raise InputError(f"{el!r} is not an element symbol.")
    struct = bulk_structure(comp)
    if struct == "other":
        raise InputError(f"{raw}: only pure metals (A1), A3B (L1₂) and AB (L1₀) are in scope, as in the "
                         "Mamun dataset.")
    key = composition_key(raw)
    known = clean.loc[clean["composition"].map(composition_key) == key, "composition"]
    if len(known):
        name = known.iloc[0]  # the dataset's own spelling fixes which element is 'A'
    else:  # majority element first (A3B); for AB keep the order typed
        name = _formula(comp, sorted(comp, key=lambda e: -comp[e]) if struct == "L1_2" else list(comp))
    c = parse_composition(name)
    els = list(c)
    return {"composition": name, "element_A": els[0], "element_B": els[1] if len(els) > 1 else els[0],
            "frac_A": c[els[0]] / sum(c.values()), "bulk_structure": struct, "facet": FACET[struct],
            "element_pair": ",".join(sorted(c)), "in_dataset": bool(len(known))}


def site_rows(surface: dict, clean: pd.DataFrame, adsorbate: str) -> pd.DataFrame:
    from catscreen.a_screen import site_templates
    t = site_templates(clean)
    t = t[(t["bulk_structure"] == surface["bulk_structure"]) & (t["facet"].astype(str) == surface["facet"])]
    if t.empty:
        raise InputError(f"No site templates for {surface['bulk_structure']}({surface['facet']}) in the data.")
    extra = {k: v for k, v in surface.items() if k not in ("bulk_structure", "facet", "in_dataset")}
    return t.assign(**extra, adsorbate=adsorbate).reset_index(drop=True)


def predict_surface(text: str, adsorbate: str, a: dict) -> dict:
    """Site-resolved prediction: every site, the minimum, its interval, domain verdict with a reason,
    and the nearest training rows with their DFT energies."""
    from catscreen.a_features import featurize
    from catscreen.a_structures import composition_key
    t0 = time.perf_counter()
    bundle, clean, card = a["bundle"], a["clean"], a["card"]
    if adsorbate not in bundle["conformal_halfwidth_eV"]:
        raise InputError(f"{adsorbate} is not covered by the trained model.")
    surface = normalise_surface(text, clean)
    rows = site_rows(surface, clean, adsorbate)
    X = featurize(rows)[bundle["features"]].astype(float)
    rows["pred_eV"] = bundle["model"].predict(X)
    dom = bundle["domain"]
    rows["ad_distance"] = dom.distance(X)
    rows["site"] = rows["site_type"] + "|" + rows["site_ensemble"].fillna("")
    i_min = int(rows["pred_eV"].idxmin())
    best = rows.loc[i_min]
    hw = float(bundle["conformal_halfwidth_eV"][adsorbate])
    in_dom = bool(best["ad_distance"] <= dom.threshold)
    unseen = sorted({surface["element_A"], surface["element_B"]} - a["train_elements"])
    if unseen:
        in_dom = False
        reason = f"element(s) {', '.join(unseen)} never appear in the training data"
    elif in_dom:
        reason = (f"similar surfaces exist in the training data (distance {best['ad_distance']:.2f} ≤ "
                  f"threshold {dom.threshold:.2f}, the 95th percentile for held-out surfaces)")
    else:
        reason = (f"this surface is farther from the training data than 95 % of held-out test surfaces "
                  f"(distance {best['ad_distance']:.2f} > {dom.threshold:.2f})")
    # Nearest training rows in the same feature space as the domain check.
    d, idx = dom.nn.kneighbors(dom.prep.transform(X.loc[[i_min]]), n_neighbors=min(50, dom.nn.n_samples_fit_))
    tr = bundle["train_index"].reset_index(drop=True).iloc[idx[0]].assign(distance=d[0])
    tr = tr[tr["adsorbate"] == adsorbate].drop_duplicates("composition").head(5)
    tr = tr.assign(site=tr["site_type"] + "|" + tr["site_ensemble"].fillna(""))
    # DFT for this surface, if Mamun computed it.
    key = composition_key(surface["composition"])
    dft = clean[(clean["composition"].map(composition_key) == key) & (clean["adsorbate"] == adsorbate)
                & ~clean["is_subsurface"].astype(bool)]
    dft_sites = dft.assign(site=dft["site_type"] + "|" + dft["site_ensemble"].fillna("")) \
        .groupby("site")["energy_eV"].min()
    rows["dft_eV"] = rows["site"].map(dft_sites)
    rows["_o"] = rows["site_type"].map(SITE_ORDER)
    per_site = rows.sort_values(["_o", "site"])[["site", "pred_eV", "dft_eV", "ad_distance"]]
    gate = card.get("gate", {}).get(adsorbate, {})
    return {
        "surface": surface, "adsorbate": adsorbate, "pred_min_eV": float(best["pred_eV"]),
        "best_site": best["site"], "halfwidth_eV": hw,
        "interval_eV": [float(best["pred_eV"]) - hw, float(best["pred_eV"]) + hw],
        "in_domain": in_dom, "reason": reason, "ad_distance": float(best["ad_distance"]),
        "ad_threshold": float(dom.threshold), "per_site": per_site.reset_index(drop=True),
        "neighbours": tr[["composition", "site", "energy_eV", "distance"]].reset_index(drop=True),
        "dft_min_eV": float(dft["energy_eV"].min()) if len(dft) else None,
        "model_ok_for_adsorbate": bool(gate.get("show_in_app", False)),
        "model_mae_eV": gate.get("mae"), "seconds": time.perf_counter() - t0,
    }


# --------------------------------------------------------------------------- UMA
def uma_checkpoint() -> Path | None:
    model = load_config()["module_a"]["uma"]["model"]
    roots = [os.environ.get("CATSCREEN_UMA_DIR"), Path.home() / ".cache" / "fairchem",
             os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")]
    for r in roots:
        if r and Path(r).exists():
            hit = next(iter(Path(r).rglob(f"{model}*.pt")), None)
            if hit:
                return hit
    return None


def uma_cached(composition: str, facet: str, adsorbate: str) -> dict | None:
    from catscreen.a_structures import composition_key
    p = path("cache", "uma_cache.parquet")
    if not p.exists():
        return None
    c = pd.read_parquet(p)
    c = c[(c["composition"].map(composition_key) == composition_key(composition))
          & (c["facet"].astype(str) == str(facet)) & (c["adsorbate"] == adsorbate)]
    return None if c.empty else c.iloc[0].to_dict() | {"source": "cached"}


def uma_live(surface: dict, adsorbate: str, calc=None) -> dict:
    """Run UMA now on every site (demo-speed fmax). Needs the local checkpoint; raises InputError
    with a plain message otherwise. Calibrated with the saved per-adsorbate offset when available."""
    from catscreen.a_uma import Checkpoint, gas_references, get_calculator, run_surface, summarise
    ucfg = dict(load_config()["module_a"]["uma"])
    if calc is None:
        if uma_checkpoint() is None:
            raise InputError("UMA weights are not installed on this machine, so only cached results "
                             "can be shown.")
        calc = get_calculator("uma", ucfg)
    mu = gas_references(calc, ucfg["reference"])
    with tempfile.TemporaryDirectory() as tmp:
        ck = Checkpoint(Path(tmp) / "live.jsonl")
        t0 = time.perf_counter()
        run_surface(surface["composition"], [adsorbate], calc, "uma", ucfg, mu, True, ck, "live")
        seconds = time.perf_counter() - t0
    if not ck.rows:
        raise InputError("UMA could not run on this surface.")
    runs = pd.DataFrame(ck.rows)
    s = summarise(runs).iloc[0].to_dict()
    from catscreen.a_uma import calibrated_energy
    cal = (read_json("models", "uma_calibration.json") or {}).get("calibration", {}).get(adsorbate)
    e = calibrated_energy(s["raw_min_eV"], cal)
    ok = not np.isnan(e)
    s.update(source="live", seconds=seconds, calibrated=bool(cal),
             uma_eV=float(e) if ok else None,
             per_site=runs[["site", "raw_eV", "anomaly", "n_steps"]])
    return s


# --------------------------------------------------------------------------- screening map
def load_map() -> pd.DataFrame:
    return pd.read_parquet(path("processed", "screening_map.parquet"))


def pivot_map(sm: pd.DataFrame, x_ads: str, y_ads: str) -> pd.DataFrame:
    cols = ["pred_min_eV", "halfwidth_eV", "in_domain", "dft_min_eV", "best_site"]
    key = ["composition", "facet", "bulk_structure", "element_pair"]
    a = sm[sm["adsorbate"] == x_ads].set_index(key)[cols].add_prefix("x_")
    b = sm[sm["adsorbate"] == y_ads].set_index(key)[cols].add_prefix("y_")
    w = a.join(b, how="inner").reset_index()
    w["in_domain"] = w["x_in_domain"] & w["y_in_domain"]
    return w


def highlight_mask(element_pairs: pd.Series, families: list[str]) -> pd.Series:
    """True where the surface's element set equals one of the families, e.g. ['Ni', 'Ni-Cu']."""
    fam = {frozenset(f.split("-")) for f in families}
    return element_pairs.map(lambda s: frozenset(s.split(",")) in fam)


def rank(sm: pd.DataFrame, adsorbate: str, n: int = 10, target: float | None = None,
         in_domain_only: bool = True) -> pd.DataFrame:
    s = sm[sm["adsorbate"] == adsorbate]
    if in_domain_only:
        s = s[s["in_domain"].astype(bool)]
    if target is not None:
        s = s.iloc[np.argsort((s["pred_min_eV"] - target).abs().to_numpy(), kind="stable")]
    else:
        s = s.sort_values("pred_min_eV", kind="stable")
    return s.head(n).reset_index(drop=True)


def export_zip(adsorbate: str, surfaces: pd.DataFrame) -> bytes:
    from catscreen.a_export import export
    return export(adsorbate, surfaces=surfaces[["composition", "facet", "pred_min_eV"]]).read_bytes()


# --------------------------------------------------------------------------- Module B
def b_examples() -> pd.DataFrame:
    """Five examples: the demo molecule plus four real test-set molecules chosen by rule (highest,
    lowest and median measured IE, and an out-of-domain one if any), with their measured values."""
    cfg = load_config()["module_b"]
    rows = [{"label": f"{m['name']} (demo)", "smiles": m["smiles"], "measured": None, "set": "demo"}
            for m in cfg["demo_molecules"]]
    p = path("processed", "b_predictions.parquet")
    if p.exists():
        te = pd.read_parquet(p).query("set == 'test'").sort_values("ie_percent").reset_index(drop=True)
        picks = {"highest measured IE": te.iloc[-1], "lowest measured IE": te.iloc[0],
                 "median measured IE": te.iloc[len(te) // 2]}
        ood = te[~te["in_domain"].astype(bool)]
        if len(ood):
            picks["outside the domain"] = ood.iloc[len(ood) // 2]
        rows += [{"label": f"{r['name']}: test set, {why}", "smiles": r["std_smiles"],
                  "measured": float(r["ie_percent"]), "set": "test"} for why, r in picks.items()]
    return pd.DataFrame(rows).drop_duplicates("smiles").head(5).reset_index(drop=True)


def b_predict(smiles: str) -> dict:
    from catscreen.b_curate import CurationError
    from catscreen.b_domain import predict
    try:
        return predict(smiles)
    except CurationError as exc:
        raise InputError(str(exc)) from None


XTB_LABELS = {"homo_eV": "HOMO (eV)", "lumo_eV": "LUMO (eV)", "gap_eV": "HOMO–LUMO gap (eV)",
              "dipole_D": "dipole (D)", "chi_eV": "χ (eV)", "eta_eV": "η (eV)", "dN": "ΔN (e)",
              "fminus_max_NSO": "max f⁻ on N/S/O", "fminus_max_N": "max f⁻ on N",
              "fminus_max_S": "max f⁻ on S", "fminus_max_O": "max f⁻ on O"}


def xtb_table(inchikey: str) -> pd.DataFrame | None:
    from catscreen.b_features import XTB_KEYS
    f = path("cache", "xtb", f"{inchikey}.json")
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    if d.get("status") != "ok":
        return None
    return pd.DataFrame({"descriptor": [XTB_LABELS[k] for k in XTB_KEYS],
                         "neutral": [d[f"xtb_{k}"] for k in XTB_KEYS],
                         f"protonated ({d.get('basic_site', '?')})": [d[f"xtbH_{k}"] for k in XTB_KEYS]})


def mol_svg(smiles: str, size: tuple[int, int] = (360, 240)) -> str:
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D
    d = rdMolDraw2D.MolDraw2DSVG(*size)
    d.drawOptions().clearBackground = False
    d.DrawMolecule(Chem.MolFromSmiles(smiles))
    d.FinishDrawing()
    return d.GetDrawingText()


def licence_text() -> str:
    p = ROOT / "licenses" / "LICENSE-UMA.txt"
    return p.read_text() if p.exists() else "LICENSE-UMA.txt missing"
