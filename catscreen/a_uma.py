"""A5 — Physics verification of the surrogate with UMA (BUILD_PLAN Phase 3).

For each surface x adsorbate: relax the empty slab, place the adsorbate on every distinct site
(a_slabs.find_sites), relax with LBFGS (bottom 2 layers fixed), reject anomalous relaxations, and
take the minimum over the rest, matching how the Mamun label is defined (lowest-energy site).

    raw_eV = E(slab+ads) - E(slab) - sum_i n_i mu_i        (mu_i = 0 in the default "offset" mode)

Calibration: per adsorbate, on the pure-metal calibration surfaces, which must be disjoint from the
alloy test surfaces. `module_a.uma.calibration`: "linear" (default; DFT = slope*raw + intercept) or
"offset" (slope fixed to 1). Leave-one-out MAE is reported for both. Validation: Spearman rho, sign agreement and MAE against Mamun DFT on the test surfaces, plus
rho against the XGBoost surrogate.

Calculators: "uma" (uma-s-1p2p1, task oc20; needs the gated Hugging Face weights) or "emt" (ASE EMT,
for tests and plumbing only; written to emt_* files, never to the app's uma_cache.parquet).

    python -m catscreen.a_uma --calc uma                  # calibrate + validate + demo cache
    python -m catscreen.a_uma --calc uma --fast --benchmark
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from ase.data import atomic_numbers, covalent_radii
from ase.optimize import LBFGS

from catscreen.a_slabs import ADSORBATE_SHAPES, classify_xy, find_sites, get_slab, place_adsorbate
from catscreen.a_structures import composition_key
from catscreen.common.io import get_logger, git_sha, load_config, path, save_table, workdir

log = get_logger("a_uma")

# Mamun et al. 2019 gas references (docs/mamun_setup.md), as molecule coefficients per element.
REFERENCE_SCHEME = {
    "H": {"H2": 0.5}, "C": {"CH4": 1.0, "H2": -2.0}, "O": {"H2O": 1.0, "H2": -1.0},
    "N": {"N2": 0.5}, "S": {"H2S": 1.0, "H2": -1.0},
}
G2_NAME = {"H2S": "SH2"}  # ASE g2 collection names
RUN_KEY = ["composition", "facet", "slab_source", "adsorbate", "site", "calculator", "fmax"]
CALC_ERRORS = (NotImplementedError, KeyError)  # e.g. EMT has no parameters for an element


# --------------------------------------------------------------------------- calculators
def local_checkpoint(model: str) -> Path | None:
    """`<model>.pt` in $CATSCREEN_UMA_DIR (the Docker image sets it), else None."""
    import os
    d = os.environ.get("CATSCREEN_UMA_DIR")
    if not d or not Path(d).is_dir():
        return None
    return next(iter(sorted(Path(d).rglob(f"{model}*.pt"))), None)


def get_calculator(name: str, cfg: dict):
    if name == "emt":
        from ase.calculators.emt import EMT
        return EMT()
    if name == "uma":
        import torch
        from fairchem.core import FAIRChemCalculator, pretrained_mlip
        device = cfg["device"]
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        local = local_checkpoint(cfg["model"])
        if local is not None:  # offline image / pre-copied weights: no Hugging Face lookup at all
            unit = pretrained_mlip.load_predict_unit(local, device=device)
        else:
            unit = pretrained_mlip.get_predict_unit(cfg["model"], device=device)
        return FAIRChemCalculator(unit, task_name=cfg["task"])
    raise ValueError(f"unknown calculator {name!r} (uma | emt)")


def relax(atoms, calc, fmax: float, steps: int) -> tuple[float, int, bool]:
    atoms.calc = calc
    opt = LBFGS(atoms, logfile=None)
    converged = bool(opt.run(fmax=fmax, steps=steps))
    return float(atoms.get_potential_energy()), int(opt.get_number_of_steps()), converged


def gas_references(calc, mode: str) -> dict[str, float]:
    """mu per element. 'offset' -> zeros (absorbed by calibration); 'gas' -> Mamun scheme."""
    if mode == "offset":
        return dict.fromkeys(REFERENCE_SCHEME, 0.0)
    if mode != "gas":
        raise ValueError(f"reference must be offset|gas, not {mode!r}")
    from ase.build import molecule
    energies = {}
    for name in ("H2", "CH4", "H2O", "N2", "H2S"):
        m = molecule(G2_NAME.get(name, name), vacuum=7.0)
        try:
            energies[name], _, _ = relax(m, calc, 0.02, 200)
        except CALC_ERRORS as exc:
            log.warning("no gas reference %s with this calculator: %s", name, exc)
    return {el: sum(c * energies[m] for m, c in recipe.items())
            for el, recipe in REFERENCE_SCHEME.items() if all(m in energies for m in recipe)}


def reference_energy(adsorbate: str, mu: dict[str, float]) -> float:
    heavy, n_h, _ = ADSORBATE_SHAPES[adsorbate]
    if heavy not in mu or (n_h and "H" not in mu):
        raise KeyError(f"no gas reference for {adsorbate}")
    return mu[heavy] + n_h * mu.get("H", 0.0)


# --------------------------------------------------------------------------- anomalies
def anomalies(initial, final, n_slab: int, init_site, sites, acfg: dict) -> list[str]:
    """Desorbed, dissociated, migrated to another site class, or slab reconstruction."""
    flags = []
    heavy = n_slab
    r_x = covalent_radii[final.numbers[heavy]]
    d_metal = final.get_distances(heavy, list(range(n_slab)), mic=True)
    if d_metal.min() > acfg["desorbed_factor"] * (r_x + covalent_radii[final.numbers[:n_slab]].min()):
        flags.append("desorbed")
    r_xh = r_x + covalent_radii[atomic_numbers["H"]]
    if any(final.get_distance(heavy, h, mic=True) > acfg["dissociated_factor"] * r_xh
           for h in range(n_slab + 1, len(final))):
        flags.append("dissociated")
    end_site = classify_xy(final, final.positions[heavy, :2], sites)
    if end_site.site_type != init_site.site_type:
        flags.append(f"migrated:{end_site.label}")
    disp = np.linalg.norm(final.positions[:n_slab] - initial.positions[:n_slab], axis=1).max()
    if disp > acfg["max_slab_disp_A"]:
        flags.append("reconstructed")
    return flags


# --------------------------------------------------------------------------- per-surface runs
class Checkpoint:
    """JSONL of finished site relaxations so multi-hour UMA runs resume after interruption."""

    def __init__(self, file: Path):
        self.file = file
        self.rows = [json.loads(x) for x in file.read_text().splitlines() if x.strip()] if file.exists() else []
        self.done = {tuple(r[k] for k in RUN_KEY) for r in self.rows}

    def add(self, row: dict) -> None:
        self.rows.append(row)
        self.done.add(tuple(row[k] for k in RUN_KEY))
        with open(self.file, "a") as fh:
            fh.write(json.dumps(row) + "\n")


def _copy(atoms):
    c = atoms.copy()
    c.set_constraint([k.copy() for k in atoms.constraints])
    return c


def run_surface(composition: str, adsorbates: list[str], calc, calc_name: str, ucfg: dict, mu: dict,
                fast: bool, ckpt: Checkpoint, role: str) -> None:
    fmax = ucfg["fast_fmax"] if fast else ucfg["fmax"]
    slab0 = get_slab(composition, vacuum=ucfg["vacuum_A"])
    facet, source = slab0.info["facet"], slab0.info["slab_source"]
    sites = find_sites(slab0)
    if ucfg.get("max_sites"):
        sites = sites[: ucfg["max_sites"]]
    todo = [(a, s) for a in adsorbates for s in sites
            if (composition, facet, source, a, s.label, calc_name, fmax) not in ckpt.done]
    if not todo:
        return
    slab = _copy(slab0)
    try:
        t0 = time.perf_counter()
        e_slab, n_slab_steps, slab_conv = relax(slab, calc, fmax, ucfg["steps"])
        t_slab = time.perf_counter() - t0
    except CALC_ERRORS as exc:
        log.error("skip %s: calculator cannot handle it (%s)", composition, exc)
        return
    if not slab_conv:
        log.warning("%s: empty slab not converged in %d steps", composition, n_slab_steps)
    for ads, site in todo:
        try:
            e_ref = reference_energy(ads, mu)
        except KeyError as exc:
            log.warning("skip %s on %s: %s", ads, composition, exc)
            continue
        start = place_adsorbate(slab, site, ads)
        atoms = _copy(start)
        t0 = time.perf_counter()
        try:
            e_tot, n_steps, conv = relax(atoms, calc, fmax, ucfg["steps"])
        except CALC_ERRORS as exc:
            log.warning("skip %s on %s: %s", ads, composition, exc)
            continue
        flags = anomalies(start, atoms, len(slab), site, sites, ucfg["anomaly"])
        if not conv:
            flags.append("unconverged")
        raw = e_tot - e_slab - e_ref
        ckpt.add({
            "role": role, "composition": composition, "facet": facet, "slab_source": source,
            "bulk_structure": slab0.info["bulk_structure"], "adsorbate": ads, "site": site.label,
            "site_type": site.site_type, "calculator": calc_name, "fmax": fmax,
            "E_slab_eV": e_slab, "E_total_eV": e_tot, "raw_eV": raw,
            "n_steps": n_steps, "converged": conv, "anomaly": ";".join(flags),
            "time_s": time.perf_counter() - t0, "slab_time_s": t_slab,
        })
        log.info("%-8s %-4s %-18s raw %8.3f eV %4d steps  %s", composition, ads, site.label, raw, n_steps,
                 ";".join(flags) or "ok")


def prefer_mamun(runs: pd.DataFrame) -> pd.DataFrame:
    """Where a surface has runs on the real Mamun slab, drop its runs on the approximate slab."""
    has = set(runs.loc[runs["slab_source"] == "mamun", ["composition", "facet"]].itertuples(index=False))
    keep = [(r.slab_source == "mamun") or ((r.composition, r.facet) not in has) for r in runs.itertuples()]
    return runs[keep]


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per surface x adsorbate: min over non-anomalous sites."""
    runs = prefer_mamun(runs)
    out = []
    for (role, comp, facet, ads), g in runs.groupby(["role", "composition", "facet", "adsorbate"], sort=False):
        ok = g[g["anomaly"] == ""]
        best = ok.loc[ok["raw_eV"].idxmin()] if len(ok) else None
        out.append({
            "role": role, "composition": comp, "facet": facet, "adsorbate": ads,
            "slab_source": g["slab_source"].iloc[0], "calculator": g["calculator"].iloc[0],
            "fmax": g["fmax"].iloc[0],
            "raw_min_eV": float(best["raw_eV"]) if best is not None else np.nan,
            "best_site": best["site"] if best is not None else None,
            "n_sites": len(g), "n_anomalous": int((g["anomaly"] != "").sum()),
            "time_s": float(g["time_s"].sum() + g["slab_time_s"].iloc[0]),
            "median_site_time_s": float(g["time_s"].median()),
        })
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- DFT, calibration, validation
def dft_minima(clean: pd.DataFrame) -> dict[tuple, float]:
    """(composition_key, facet, adsorbate) -> Mamun site-min energy (subsurface excluded upstream)."""
    m = clean[clean["is_min_site"]] if "is_min_site" in clean else clean
    m = m.assign(_k=m["composition"].map(composition_key), facet=m["facet"].astype(str))
    return m.groupby(["_k", "facet", "adsorbate"])["energy_eV"].min().to_dict()


def attach_dft(summary: pd.DataFrame, dft: dict) -> pd.DataFrame:
    s = summary.copy()
    s["dft_min_eV"] = [dft.get((composition_key(c), str(f), a), np.nan)
                       for c, f, a in zip(s["composition"], s["facet"], s["adsorbate"], strict=True)]
    return s


def _linear_ok(x: np.ndarray) -> bool:
    return len(x) >= 3 and float(np.std(x)) > 0


def calibrate(cal: pd.DataFrame, mode: str = "linear") -> dict[str, dict]:
    """Per adsorbate, fitted on the calibration surfaces only.

    offset : DFT = raw + offset              (offset = mean(DFT - raw))
    linear : DFT = slope * raw + intercept   (least squares; falls back to offset below 3 points)
    Leave-one-out MAE is reported for both, so the choice can be judged on calibration data alone.
    """
    if mode not in ("offset", "linear"):
        raise ValueError(f"calibration must be offset|linear, not {mode!r}")
    out = {}
    for ads, g in cal.dropna(subset=["raw_min_eV", "dft_min_eV"]).groupby("adsorbate"):
        x, y = g["raw_min_eV"].to_numpy(), g["dft_min_eV"].to_numpy()
        n, resid = len(x), y - x
        offset = float(resid.mean())
        loo_off = [abs(resid[i] - np.delete(resid, i).mean()) for i in range(n)] if n > 1 else []
        slope = intercept = None
        loo_lin = []
        if _linear_ok(x):
            slope, intercept = (float(v) for v in np.polyfit(x, y, 1))
            for i in range(n):
                xi, yi = np.delete(x, i), np.delete(y, i)
                if _linear_ok(xi):
                    a, b = np.polyfit(xi, yi, 1)
                    loo_lin.append(abs(y[i] - (a * x[i] + b)))
        used = "linear" if mode == "linear" and slope is not None else "offset"
        a, b = (slope, intercept) if used == "linear" else (1.0, offset)
        loo_used = loo_lin if used == "linear" else loo_off
        out[ads] = {"n": n, "mode": used, "slope": a, "intercept_eV": b, "offset_eV": offset,
                    "mae_in_sample_eV": float(np.abs(y - (a * x + b)).mean()),
                    "mae_loo_eV": float(np.mean(loo_used)) if loo_used else None,
                    "mae_loo_offset_eV": float(np.mean(loo_off)) if loo_off else None,
                    "mae_loo_linear_eV": float(np.mean(loo_lin)) if loo_lin else None,
                    "slope_diagnostic": slope, "intercept_diagnostic": intercept}
    return out


def calibrated_energy(raw, c: dict | None):
    """Apply one adsorbate's calibration entry; NaN when there is none. Older offset-only cards
    (no slope/intercept_eV) are read as slope 1, intercept = offset."""
    if not c:
        return np.nan
    slope = c.get("slope", 1.0)
    intercept = c.get("intercept_eV", c.get("offset_eV"))
    if slope is None or intercept is None:
        return np.nan
    return slope * raw + intercept


def apply_calibration(summary: pd.DataFrame, calib: dict) -> pd.DataFrame:
    s = summary.copy()
    s["offset_eV"] = s["adsorbate"].map(lambda a: calib.get(a, {}).get("offset_eV", np.nan))
    s["uma_eV"] = [calibrated_energy(r, calib.get(a)) for r, a in zip(s["raw_min_eV"], s["adsorbate"], strict=True)]
    return s


def validate(test: pd.DataFrame, target: float, surrogate: pd.DataFrame | None = None) -> dict:
    from scipy.stats import spearmanr
    per = {}
    for ads, g in test.groupby("adsorbate"):
        d = g.dropna(subset=["uma_eV", "dft_min_eV"])
        row = {"n": len(d)}
        if len(d) >= 3:
            rho, p = spearmanr(d["uma_eV"], d["dft_min_eV"])
            row |= {"spearman": float(rho), "spearman_p": float(p),
                    "sign_agreement": float((np.sign(d["uma_eV"]) == np.sign(d["dft_min_eV"])).mean()),
                    "mae_eV": float((d["uma_eV"] - d["dft_min_eV"]).abs().mean())}
            if surrogate is not None:
                m = d.merge(surrogate, on=["_key", "facet", "adsorbate"], how="inner")
                if len(m) >= 3:
                    row["spearman_vs_surrogate"] = float(spearmanr(m["uma_eV"], m["pred_min_eV"])[0])
        per[ads] = row
    rhos = {a: r.get("spearman") for a, r in per.items()}
    n_runs = int(test["n_sites"].sum()) if len(test) else 0
    return {
        "per_adsorbate": per,
        "gate": {
            "spearman_target": target,
            "pass": {a: (r is not None and r >= target) for a, r in rhos.items()},
            "all_pass": bool(rhos) and all(r is not None and r >= target for r in rhos.values()),
            "anomaly_rate": float(test["n_anomalous"].sum() / n_runs) if n_runs else None,
        },
    }


def load_surrogate() -> pd.DataFrame | None:
    p = path("processed", "screening_map.parquet")
    if not p.exists():
        return None
    sm = pd.read_parquet(p)
    sm["_key"] = sm["composition"].map(composition_key)
    sm["facet"] = sm["facet"].astype(str)
    return sm[["_key", "facet", "adsorbate", "pred_min_eV"]]


# --------------------------------------------------------------------------- driver
def outputs(calc_name: str) -> dict[str, Path]:
    return {"runs": path("cache", f"{calc_name}_runs.jsonl"), "cache": path("cache", f"{calc_name}_cache.parquet"),
            "card": path("models", f"{calc_name}_calibration.json"),
            "report": workdir() / "reports" / f"{calc_name}_validation.json"}


def run(calc_name: str = "uma", roles: dict[str, list[str]] | None = None, adsorbates: list[str] | None = None,
        fast: bool = False, max_sites: int | None = None, reference: str | None = None, calc=None) -> dict:
    cfg = load_config()["module_a"]
    ucfg = dict(cfg["uma"])
    if max_sites is not None:
        ucfg["max_sites"] = max_sites
    if reference is not None:
        ucfg["reference"] = reference
    s = cfg["structures"]
    roles = roles or {"calibration": s["calibration"], "test": s["test"], "demo": s["demo"]}
    if {composition_key(c) for c in roles.get("calibration", [])} & {composition_key(c) for c in roles.get("test", [])}:
        raise ValueError("calibration and test surfaces overlap (BUILD_PLAN review #6)")
    adsorbates = adsorbates or s["adsorbates"]
    out = outputs(calc_name)
    calc = calc or get_calculator(calc_name, ucfg)
    mu = gas_references(calc, ucfg["reference"])
    ckpt = Checkpoint(out["runs"])
    for role, comps in roles.items():
        for comp in comps:
            run_surface(comp, adsorbates, calc, calc_name, ucfg, mu, fast, ckpt, role)
    fmax = ucfg["fast_fmax"] if fast else ucfg["fmax"]
    runs = pd.DataFrame(ckpt.rows)
    if runs.empty:
        raise RuntimeError("no relaxations finished; check the calculator supports these elements")
    runs = runs[(runs["fmax"] == fmax) & runs["adsorbate"].isin(adsorbates)]
    summary = summarise(runs)

    clean_p = path("processed", "mamun_clean.parquet")
    dft = dft_minima(pd.read_parquet(clean_p)) if clean_p.exists() else {}
    if not dft:
        log.warning("no mamun_clean.parquet: raw energies only, no calibration or validation")
    summary = attach_dft(summary, dft)
    calib = calibrate(summary[summary["role"] == "calibration"], ucfg.get("calibration", "linear"))
    summary = apply_calibration(summary, calib)
    summary["_key"] = summary["composition"].map(composition_key)
    report = validate(summary[summary["role"] == "test"], ucfg["spearman_target"], load_surrogate())
    summary["status"] = np.where(summary["raw_min_eV"].isna(), "all_sites_anomalous", "ok")
    model = ucfg["model"] if calc_name == "uma" else calc_name
    save_table(summary.drop(columns="_key"), out["cache"], inputs=[clean_p] if clean_p.exists() else [],
               calculator=calc_name, model=model, reference_mode=ucfg["reference"], fmax=fmax)
    flags = runs["anomaly"].str.split(";").explode()
    flags = flags[flags != ""].str.split(":").str[0]
    card = {
        "calculator": calc_name, "model": model, "task": ucfg["task"] if calc_name == "uma" else None,
        "reference_mode": ucfg["reference"], "mu_eV": mu, "fmax": fmax,
        "calibration": calib, "validation": report,
        "n_relaxations": len(runs), "anomaly_rate_all": float((runs["anomaly"] != "").mean()),
        "anomaly_counts": flags.value_counts().to_dict(),
        "median_site_time_s": float(runs["time_s"].median()),
        "median_surface_adsorbate_time_s": float(summary["time_s"].median()),
        "slab_sources": summary["slab_source"].value_counts().to_dict(),
        "git_sha": git_sha(),
    }
    out["card"].write_text(json.dumps(card, indent=2, default=str))
    out["report"].parent.mkdir(parents=True, exist_ok=True)
    out["report"].write_text(json.dumps(report, indent=2, default=str))
    log.info("calibration (slope, intercept eV, LOO MAE offset -> used): %s",
             {a: (c["mode"], round(c["slope"], 3), round(c["intercept_eV"], 3),
                  c["mae_loo_offset_eV"] and round(c["mae_loo_offset_eV"], 3),
                  c["mae_loo_eV"] and round(c["mae_loo_eV"], 3)) for a, c in calib.items()})
    log.info("validation gate: %s", report["gate"])
    return card


def benchmark(calc_name: str, composition: str, adsorbate: str, fast: bool) -> dict:
    """Time one live query (all sites of one surface x adsorbate) the way the app would run it."""
    ucfg = load_config()["module_a"]["uma"]
    calc = get_calculator(calc_name, ucfg)
    mu = gas_references(calc, ucfg["reference"])
    bench = path("cache", f"benchmark_{calc_name}.jsonl")
    bench.unlink(missing_ok=True)
    ckpt = Checkpoint(bench)
    t0 = time.perf_counter()
    run_surface(composition, [adsorbate], calc, calc_name, ucfg, mu, fast, ckpt, "benchmark")
    total = time.perf_counter() - t0
    res = {"calculator": calc_name, "composition": composition, "adsorbate": adsorbate, "fast": fast,
           "total_s": total, "median_site_s": float(np.median([r["time_s"] for r in ckpt.rows])),
           "n_sites": len(ckpt.rows), "live_budget_s": ucfg["live_budget_s"],
           "demo_uses_cache_only": total > ucfg["live_budget_s"]}
    (workdir() / "reports").mkdir(exist_ok=True)
    (workdir() / "reports" / f"{calc_name}_benchmark.json").write_text(json.dumps(res, indent=2))
    log.info("benchmark: %s", res)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calc", default="uma", choices=["uma", "emt"])
    ap.add_argument("--fast", action="store_true", help="demo-speed fmax")
    ap.add_argument("--max-sites", type=int, default=None)
    ap.add_argument("--reference", choices=["offset", "gas"], default=None)
    ap.add_argument("--benchmark", action="store_true", help="time one live query on the last demo surface")
    a = ap.parse_args()
    if a.benchmark:
        demo = load_config()["module_a"]["structures"]["demo"]
        benchmark(a.calc, demo[-1], "O", a.fast)
        return
    run(a.calc, fast=a.fast, max_sites=a.max_sites, reference=a.reference)


if __name__ == "__main__":
    main()
