"""A2 — Clean the raw Mamun table into one row per (surface, adsorbate, site).

Scientific choices (see BUILD_PLAN.md, review items #1 and #3):
  * Every site row is kept; `is_min_site` marks the lowest-energy site per surface/adsorbate.
    The model must predict all sites and take the minimum, not be told the winning site.
  * `element_pair` (unordered element set) is stored for the strict element-pair split,
    next to `composition` for the composition-grouped split.
  * The gas-phase reference set is parsed from `reactants` and recorded, so the app can
    state what the energy is referenced to.

    python -m catscreen.a_clean
"""

from __future__ import annotations

import json
import re
from collections import Counter

import pandas as pd

from catscreen.common.io import get_logger, load_config, path, save_table

log = get_logger("a_clean")

_ELEMENT = re.compile(r"([A-Z][a-z]?)(\d*\.?\d*)")


def parse_species_dict(raw) -> dict[str, float]:
    """Catalysis-Hub stores reactants/products as JSON text, e.g. '{"CH4gas": 1.0, "star": 1.0}'."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return {}
    if isinstance(raw, dict):
        return {str(k): float(v) for k, v in raw.items()}
    return {str(k): float(v) for k, v in json.loads(raw).items()}


def adsorbate_from_products(products: dict[str, float]) -> str | None:
    """Return the single adsorbed species, e.g. {'CH2star': 1.0} -> 'CH2'. None if ambiguous."""
    ads = [k[: -len("star")] for k in products if k.endswith("star") and k != "star"]
    return ads[0] if len(ads) == 1 else None


def gas_references(reactants: dict[str, float]) -> str:
    """Canonical text of the gas references used, e.g. 'CH4,H2' (sorted, coefficients dropped)."""
    return ",".join(sorted(k[: -len("gas")] for k in reactants if k.endswith("gas")))


def parse_composition(formula: str) -> Counter:
    """'Ni3Cu' -> Counter({'Ni': 3, 'Cu': 1}); 'Pt' -> Counter({'Pt': 1})."""
    counts: Counter = Counter()
    for el, n in _ELEMENT.findall(formula or ""):
        if el:
            counts[el] += float(n) if n else 1.0
    return counts


def bulk_structure(comp: Counter) -> str:
    """A1 (pure host), L1_2 (A3B), L1_0 (AB); 'other' flags unexpected stoichiometry."""
    if len(comp) == 1:
        return "A1"
    if len(comp) == 2:
        a, b = sorted(comp.values(), reverse=True)
        if abs(a / b - 3) < 1e-6:
            return "L1_2"
        if abs(a / b - 1) < 1e-6:
            return "L1_0"
    return "other"


def parse_site(sites_raw, adsorbate: str | None) -> tuple[str | None, str | None]:
    """Mamun site labels look like 'hollow|A_A_B|FCC' or 'ontop|A'.

    Catalysis-Hub stores `sites` as JSON text keyed by adsorbate, e.g. '{"C": "hollow|A_A_B|FCC"}'.
    Returns (site_type, site_ensemble). Unknown formats return (None, None) and are counted in
    the log rather than guessed.
    """
    if sites_raw is None or (isinstance(sites_raw, float) and pd.isna(sites_raw)):
        return None, None
    try:
        sites = json.loads(sites_raw) if isinstance(sites_raw, str) else sites_raw
    except json.JSONDecodeError:
        sites = {adsorbate: sites_raw}
    label = sites.get(adsorbate) if isinstance(sites, dict) else None
    if label is None and isinstance(sites, dict) and len(sites) == 1:
        label = next(iter(sites.values()))
    if not isinstance(label, str):
        return None, None
    parts = label.replace("*", "").split("|")
    site_type = parts[0].strip().lower() or None
    site_type = {"top": "ontop", "atop": "ontop"}.get(site_type, site_type)
    ensemble = parts[1].strip() if len(parts) > 1 else None
    return site_type, ensemble


def energy_window(cfg: dict, adsorbate) -> tuple[float, float]:
    """Plausible label range for one adsorbate: the default window unless config overrides it."""
    lo, hi = cfg.get("energy_window_overrides_eV", {}).get(adsorbate, cfg["energy_window_eV"])
    return float(lo), float(hi)


def in_window(cfg: dict, energy: pd.Series, adsorbate: pd.Series) -> pd.Series:
    bounds = adsorbate.map(lambda a: energy_window(cfg, a))
    return pd.Series([lo <= e <= hi for e, (lo, hi) in zip(energy, bounds)], index=energy.index)


def clean(raw: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    keep = set(cfg["adsorbates"])
    lo, hi = cfg["energy_window_eV"]
    wide = cfg.get("energy_window_overrides_eV", {})

    df = pd.DataFrame({"id": raw["id"], "energy_eV": pd.to_numeric(raw["reactionEnergy"], errors="coerce")})
    reactants = raw["reactants"].map(parse_species_dict)
    products = raw["products"].map(parse_species_dict)
    df["adsorbate"] = products.map(adsorbate_from_products)
    df["gas_references"] = reactants.map(gas_references)
    df["equation"] = raw.get("Equation")
    df["composition"] = raw["surfaceComposition"].astype(str)
    comp = df["composition"].map(parse_composition)
    df["elements"] = comp.map(lambda c: ",".join(sorted(c)))
    df["element_pair"] = df["elements"]  # unordered element set = strict split group
    df["n_elements"] = comp.map(len)
    # Mamun site labels use A/B. Assumption (paper example 'Ru3Mo' -> 'hollow|A_A_A'): A is the
    # first element written in surfaceComposition. VERIFY on the probe for L1_0 (AB) alloys.
    order = comp.map(list)
    df["element_A"] = order.map(lambda e: e[0] if e else None)
    df["element_B"] = order.map(lambda e: e[1] if len(e) > 1 else e[0] if e else None)
    df["frac_A"] = comp.map(lambda c: next(iter(c.values())) / sum(c.values()) if c else None)
    df["bulk_structure"] = comp.map(bulk_structure)
    df["facet"] = raw["facet"].astype(str).str.strip("()")
    site = [parse_site(s, a) for s, a in zip(raw["sites"], df["adsorbate"])]
    df["site_type"] = [s[0] for s in site]
    df["site_ensemble"] = [s[1] for s in site]
    # Mamun labels adsorbates that sank below the top layer as 'subsurface'; kept for the record
    # but excluded from the surface minimum and from screening (docs/mamun_setup.md).
    df["is_subsurface"] = df["site_type"].eq("subsurface")
    df["dft_functional"] = raw.get("dftFunctional")
    df["reaction_systems"] = raw.get("reactionSystems")

    n0 = len(df)
    steps = [
        ("unparsed adsorbate", df["adsorbate"].notna()),
        ("adsorbate not in scope", df["adsorbate"].isin(keep)),
        ("missing energy", df["energy_eV"].notna()),
        (f"energy outside [{lo}, {hi}] eV (overrides: {wide})", in_window(cfg, df["energy_eV"], df["adsorbate"])),
        ("unexpected stoichiometry", df["bulk_structure"] != "other"),
    ]
    mask = pd.Series(True, index=df.index)
    for reason, cond in steps:
        log.info("drop %-32s %6d", reason, int((mask & ~cond).sum()))
        mask &= cond
    df = df[mask].copy()

    unknown_site = int(df["site_type"].isna().sum())
    if unknown_site:
        log.warning("%d rows have an unparsed site label; kept, site features will be NaN", unknown_site)

    key = ["composition", "facet", "adsorbate"]
    surface_min = df["energy_eV"].where(~df["is_subsurface"]).groupby([df[k] for k in key]).transform("min")
    df["is_min_site"] = (df["energy_eV"] == surface_min) & ~df["is_subsurface"]
    log.info("kept %d / %d rows; %d unique surfaces", len(df), n0, df.groupby(["composition", "facet"]).ngroups)
    return df.reset_index(drop=True)


MAMUN_SURFACES = 2035  # 37 A1 + 1332 L1_2 + 666 L1_0 (Mamun et al. 2019)


def phase1_gate(df: pd.DataFrame, cfg: dict, server_total: int | None, raw_rows: int) -> tuple[bool, str]:
    """Phase 1 exit check, defined on surface coverage (exactly known from the paper) rather
    than on row counts (which depend on how many sites converged and are kept)."""
    surf = df[~df["is_subsurface"]]
    n_surf = surf.groupby(["composition", "facet"]).ngroups
    lines, ok = [], True
    if server_total is not None:
        good = raw_rows == server_total
        ok &= good
        lines.append(f"[{'PASS' if good else 'FAIL'}] fetched rows {raw_rows} == server totalCount {server_total}")
    good = n_surf >= 0.9 * MAMUN_SURFACES
    ok &= good
    lines.append(f"[{'PASS' if good else 'FAIL'}] surfaces {n_surf} >= 90% of {MAMUN_SURFACES}")
    for ads in cfg["atomic"]:
        n = surf[surf["adsorbate"] == ads].groupby(["composition", "facet"]).ngroups
        good = n >= 0.9 * n_surf
        ok &= good
        lines.append(f"[{'PASS' if good else 'FAIL'}] {ads:>2} covers {n} / {n_surf} surfaces")
    hydro = [a for a in cfg["adsorbates"] if a not in cfg["atomic"]]
    for ads in hydro:  # hydrogenated species were computed on a subset only: report, don't gate
        n = surf[surf["adsorbate"] == ads].groupby(["composition", "facet"]).ngroups
        lines.append(f"[INFO] {ads:>3} covers {n} surfaces (subset by design)")
    return ok, "\n".join(lines)


def report(df: pd.DataFrame, cfg: dict) -> str:
    atomic = df["adsorbate"].isin(cfg["atomic"])
    return "\n\n".join([
        f"rows: {len(df)}  (atomic {int(atomic.sum())}, hydrogenated {int((~atomic).sum())})",
        f"surfaces: {df.groupby(['composition', 'facet']).ngroups}, element pairs: {df['element_pair'].nunique()}",
        "rows per adsorbate:\n" + df["adsorbate"].value_counts().to_string(),
        "bulk structure x facet:\n" + pd.crosstab(df["bulk_structure"], df["facet"]).to_string(),
        "site types:\n" + df["site_type"].value_counts(dropna=False).to_string(),
        "gas reference sets:\n" + df["gas_references"].value_counts().to_string(),
        "functional:\n" + df["dft_functional"].value_counts(dropna=False).to_string(),
    ])


def main() -> None:
    full_cfg = load_config()
    cfg = full_cfg["module_a"]
    src = path("raw", "mamun_raw.parquet")
    raw = pd.read_parquet(src)
    df = clean(raw, cfg)
    out = path("processed", "mamun_clean.parquet")
    meta_file = src.with_suffix(src.suffix + ".meta.json")
    server_total = json.loads(meta_file.read_text()).get("server_total") if meta_file.exists() else None
    gate_ok, gate_text = phase1_gate(df, cfg, server_total, len(raw))
    save_table(df, out, inputs=[src], phase1_gate="PASS" if gate_ok else "FAIL")
    rep = "PHASE 1 GATE\n" + gate_text + "\n\n" + report(df, cfg)
    path("processed", "mamun_clean.report.txt").write_text(rep)
    print(rep)

    # 20-row hand-check sheet for the chemist (Phase 1 exit gate): 15 random + 5 magnetic hosts.
    seed = full_cfg["seed"]
    magnetic = df[df["elements"].str.contains(r"\b(?:Fe|Co|Ni)\b", regex=True)]
    sample = pd.concat([df.sample(min(15, len(df)), random_state=seed),
                        magnetic.sample(min(5, len(magnetic)), random_state=seed)])
    cols = ["id", "equation", "composition", "facet", "site_type", "site_ensemble", "energy_eV"]
    sample[cols].assign(checked_on_web="", matches="", note="").to_csv(
        path("processed", "mamun_handcheck.csv"), index=False
    )


if __name__ == "__main__":
    main()
