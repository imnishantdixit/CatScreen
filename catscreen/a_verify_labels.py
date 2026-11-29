"""A2b — Check the one open assumption in Module A: which element Mamun's site labels call "A".

a_clean assumes A = the first element written in surfaceComposition (paper example Ru3Mo ->
hollow|A_A_A). If that is wrong for some bulk structure (most likely L1_0, where neither element is
a majority), every site feature for those alloys is swapped. This script tests it on the real DFT
geometries downloaded in Phase 1: for each alloy adsorbate structure, the metal atoms nearest the
adsorbate should match the labelled ensemble (e.g. hollow|A_A_B on NiPt -> 2 Ni + 1 Pt).

    python -m catscreen.a_verify_labels      # exits 1 if any structure type looks swapped

Writes reports/site_label_check.json with the agreement under both readings per bulk structure.
"""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pandas as pd
from ase.io import read

from catscreen.a_clean import bulk_structure, parse_composition
from catscreen.common.io import get_logger, path, workdir

log = get_logger("a_verify_labels")
HEAVY = {"C": "C", "CH": "C", "CH2": "C", "CH3": "C", "O": "O", "OH": "O", "N": "N", "S": "S", "H": "H"}


def nearest_metals(atoms, adsorbate: str, metals: set[str], k: int) -> list[str]:
    syms = np.array(atoms.get_chemical_symbols())
    cand = np.where(syms == HEAVY[adsorbate])[0]
    if not len(cand):
        raise ValueError(f"no {HEAVY[adsorbate]} atom in the structure")
    a = cand[np.argmax(atoms.positions[cand, 2])]  # the adsorbate sits on top of the slab
    m = np.where(np.isin(syms, list(metals)))[0]
    d = atoms.get_distances(a, m, mic=True)
    return list(syms[m[np.argsort(d)[:k]]])


def judge(found: list[str], ensemble: str, el_a: str, el_b: str) -> tuple[bool, bool]:
    """(matches with A = first element, matches with A = second element)."""
    tokens = ensemble.split("_")
    as_is = Counter(el_a if t == "A" else el_b for t in tokens)
    swapped = Counter(el_b if t == "A" else el_a for t in tokens)
    got = Counter(found)
    return got == as_is, got == swapped


def check(manifest: pd.DataFrame, structures_dir) -> dict:
    rows = []
    m = manifest[(manifest["kind"] == "adsorbate") & manifest["site_ensemble"].notna()]
    for r in m.drop_duplicates("file").itertuples():
        comp = parse_composition(r.composition)
        els = list(comp)
        if len(els) < 2 or r.site_type == "subsurface":
            continue
        try:
            atoms = read(structures_dir / r.file)
            found = nearest_metals(atoms, r.adsorbate, set(els), len(r.site_ensemble.split("_")))
        except (OSError, ValueError) as exc:
            log.warning("skip %s: %s", r.file, exc)
            continue
        ok, sw = judge(found, r.site_ensemble, els[0], els[1])
        rows.append({"composition": r.composition, "bulk_structure": bulk_structure(comp),
                     "adsorbate": r.adsorbate, "site": f"{r.site_type}|{r.site_ensemble}",
                     "nearest_metals": found, "matches_assumption": ok, "matches_swapped": sw})
    df = pd.DataFrame(rows)
    summary = {}
    for struct, g in (df.groupby("bulk_structure") if len(df) else []):
        a, s = float(g["matches_assumption"].mean()), float(g["matches_swapped"].mean())
        verdict = ("assumption holds" if a >= 0.8 and a > s else
                   "SWAPPED: A is the second element" if s >= 0.8 and s > a else "inconclusive")
        summary[struct] = {"n": len(g), "agree_A_first": a, "agree_A_second": s, "verdict": verdict}
    return {"summary": summary, "rows": rows}


def main() -> None:
    mf = path("processed", "structures_manifest.parquet")
    if not mf.exists():
        raise SystemExit("no structures manifest: run `make structures-a` (needs the Catalysis-Hub key)")
    res = check(pd.read_parquet(mf), path("structures"))
    out = workdir() / "reports" / "site_label_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    for struct, s in res["summary"].items():
        log.info("%-5s n=%-3d A=first %.0f%%  A=second %.0f%%  -> %s", struct, s["n"],
                 100 * s["agree_A_first"], 100 * s["agree_A_second"], s["verdict"])
    if not res["summary"]:
        raise SystemExit("no alloy adsorbate structures to check")
    if any(s["verdict"].startswith("SWAPPED") for s in res["summary"].values()):
        raise SystemExit("Site labels look swapped for at least one structure type: fix element_A/B in "
                         "a_clean.clean() for it before training (see reports/site_label_check.json).")


if __name__ == "__main__":
    main()
