"""A1b — Download the real Mamun slab geometries for the surfaces Phase 3 will use.

Why: building alloy slabs by atom substitution only approximates the L1_2/L1_0 ordering
(BUILD_PLAN review #5). Catalysis-Hub stores every relaxed structure, so UMA can start from
exactly the 2x2x3 cell, site and coverage that produced the DFT label (docs/mamun_setup.md).

Selection (config.yaml -> module_a.structures):
  * calibration : pure metals (A1), for the per-adsorbate UMA offset fit
  * test        : alloys disjoint from calibration, for the Spearman rank check
  * demo        : surfaces shown live in the demo script
For each surface and adsorbate we take the minimum-energy surface site, plus its empty slab
and the gas-phase references, which are needed to rebuild E_ads with UMA.

    python -m catscreen.a_structures            # needs data/processed/mamun_clean.parquet
    python -m catscreen.a_structures --schema   # print the System type's fields (day-1 check)
    python -m catscreen.a_structures --offline  # manifest from geometries already on disk, no network
"""

from __future__ import annotations

import argparse
import io
import json

import pandas as pd
from ase.io import read, write

from catscreen.a_clean import parse_composition
from catscreen.a_fetch import CatHubClient
from catscreen.common.io import get_logger, load_config, path, save_table

log = get_logger("a_structures")

SCHEMA_QUERY = '{ __type(name: "System") { fields { name args { name } } } }'
SYSTEM_QUERY = """query($id: String!) {
  systems(uniqueId: $id) { edges { node { uniqueId Formula energy InputFile(format: "json") } } }
}"""


def composition_key(formula: str) -> tuple:
    """Order-independent key: 'Ni3Cu' and 'CuNi3' -> (('Cu', 1.0), ('Ni', 3.0))."""
    return tuple(sorted(parse_composition(formula).items()))


def select_targets(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Rows (one per role/surface/adsorbate) whose structures we need."""
    s = cfg["structures"]
    surf = df[df["is_min_site"] & df["adsorbate"].isin(s["adsorbates"])]
    surf = surf.assign(_key=surf["composition"].map(composition_key))
    picks = []
    for role in ("calibration", "test", "demo"):
        wanted = {composition_key(c): c for c in s[role]}
        sub = surf[surf["_key"].isin(wanted)].assign(role=role)
        missing = {wanted[k] for k in set(wanted) - set(sub["_key"])}
        if missing:
            log.warning("%s surfaces not in cleaned data: %s", role, sorted(missing))
        picks.append(sub)
    out = pd.concat(picks, ignore_index=True).drop(columns="_key")
    cal = {composition_key(c) for c in s["calibration"]}
    test = {composition_key(c) for c in s["test"]}
    if cal & test:
        raise ValueError(f"calibration and test surfaces overlap: {sorted(cal & test)} (review #6)")
    return out


def systems_for_row(row) -> list[dict]:
    """reactionSystems is JSON text: [{'name': 'Cstar'|'star'|'CH4gas', 'aseId': ...}, ...]."""
    raw = row["reaction_systems"]
    systems = json.loads(raw) if isinstance(raw, str) else []
    return [s for s in systems if s.get("aseId")]


def kind_of(name: str) -> str:
    if name == "star":
        return "slab"
    if name.endswith("gas"):
        return "gas"
    if name == "bulk":  # each Mamun reaction also lists its bulk reference structure
        return "bulk"
    return "adsorbate"


def fetch_atoms(client: CatHubClient, ase_id: str):
    edges = client.query(SYSTEM_QUERY, {"id": ase_id})["systems"]["edges"]
    if not edges:
        raise LookupError(f"no system for aseId {ase_id}")
    node = edges[0]["node"]
    return read(io.StringIO(node["InputFile"]), format="json"), node.get("energy")


def stem_for(r, s: dict, kind: str) -> str:
    stem = s["name"] if kind == "gas" else f"{r['composition']}_{r['facet']}_{s['name']}"
    return stem + f"_{r['site_type']}" if kind == "adsorbate" else stem


def main(schema: bool = False, offline: bool = False) -> None:
    full = load_config()
    client = None if offline else CatHubClient(full["catalysis_hub"])
    if schema:
        print(json.dumps(client.query(SCHEMA_QUERY, {}), indent=2))
        return

    src = path("processed", "mamun_clean.parquet")
    targets = select_targets(pd.read_parquet(src), full["module_a"])
    outdir = path("structures")
    # Resume: geometries already on disk are not requested again (index written after each fetch).
    index_f = outdir / "_ase_index.json"
    index = json.loads(index_f.read_text()) if index_f.exists() else {}
    rows, seen = [], {k: (outdir / v["file"], v["n_atoms"], v["energy"]) for k, v in index.items()
                      if (outdir / v["file"]).exists()}
    failures, missing = 0, []
    for _, r in targets.iterrows():
        for s in systems_for_row(r):
            kind = kind_of(s["name"])
            if s["aseId"] in seen:  # gas references and empty slabs are shared
                f, n, energy = seen[s["aseId"]]
            elif offline:  # use what an earlier (online) run saved; skip the rest
                f = outdir / f"{stem_for(r, s, kind)}.traj"
                if not f.exists():
                    missing.append(f"{r['role']}:{r['composition']}:{r['adsorbate']}:{kind}")
                    continue
                atoms = read(f)
                n, energy = len(atoms), None
                seen[s["aseId"]] = (f, n, energy)
            else:
                try:
                    atoms, energy = fetch_atoms(client, s["aseId"])
                except (LookupError, RuntimeError, ValueError) as exc:
                    log.error("skip %s %s %s: %s", r["composition"], r["adsorbate"], s["name"], exc)
                    failures += 1
                    if failures >= 10:
                        raise SystemExit("10 structure downloads failed; stopping (rerun resumes)")
                    continue
                f = outdir / f"{stem_for(r, s, kind)}.traj"
                write(f, atoms)
                n = len(atoms)
                seen[s["aseId"]] = (f, n, energy)
                index[s["aseId"]] = {"file": f.name, "n_atoms": n, "energy": energy}
                index_f.write_text(json.dumps(index))
            rows.append({
                "role": r["role"], "composition": r["composition"], "facet": r["facet"],
                "adsorbate": r["adsorbate"], "site_type": r["site_type"],
                "site_ensemble": r.get("site_ensemble"), "energy_eV_label": r["energy_eV"],
                "kind": kind, "system_name": s["name"], "ase_id": s["aseId"],
                "dft_total_energy_eV": energy, "file": f.name, "n_atoms": n,
            })
    manifest = pd.DataFrame(rows)
    save_table(manifest, path("processed", "structures_manifest.parquet"), inputs=[src])
    log.info("saved %d structures for %d target rows", len(seen), len(targets))
    if missing:
        log.warning("%d structures not on disk (offline run): %s", len(missing), ", ".join(missing))

    # Sanity: Mamun slabs are 3 layers x 2x2 = 12 metal atoms (docs/mamun_setup.md).
    if len(manifest):
        slabs = manifest[manifest["kind"] == "slab"]
        odd = slabs[slabs["n_atoms"] != 12]
        if len(odd):
            log.warning("%d empty slabs do not have 12 atoms; inspect before Phase 3:\n%s", len(odd),
                        odd[["composition", "n_atoms"]].drop_duplicates().to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="A1b: download Mamun structures for Phase 3 surfaces")
    ap.add_argument("--schema", action="store_true", help="print the GraphQL System type fields")
    ap.add_argument("--offline", action="store_true", help="build the manifest from files on disk")
    a = ap.parse_args()
    main(a.schema, a.offline)
