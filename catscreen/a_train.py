"""A4 — Train and validate the Module A adsorption-energy surrogate.

Validation design (BUILD_PLAN Phase 2, review items #1, #3, #4, #11):
  * Splits      : GroupKFold by composition (headline), by element pair (strict extrapolation),
                  and leave-one-metal-out for a few metals (stress test). Subsurface rows excluded.
  * Metrics     : per adsorbate MAE / RMSE / R2 on all sites, and site-min MAE (predict every
                  site of a surface, take the minimum, compare with the DFT minimum), which is
                  the quantity the app reports.
  * Baselines   : adsorbate mean; linear ridge on site + structure descriptors; for CHx/OH a
                  scaling relation on the parent atom's DFT minimum (Abild-Pedersen 2007; an
                  optimistic baseline because it is given the parent's DFT energy).
  * Uncertainty : split-conformal 90 % half-width per adsorbate, calibrated on other folds and
                  scored on the held-out fold (coverage reported).
  * Domain (AD) : mean distance to the k nearest training rows in scaled feature space,
                  flagged above the training 95th percentile; |error| vs distance reported.

    python -m catscreen.a_train            # full
    python -m catscreen.a_train --quick    # 150 trees, no LOMO (plumbing check)
"""

from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from catscreen.a_features import META
from catscreen.common.io import get_logger, git_sha, load_config, path, save_table, workdir, write_meta

log = get_logger("a_train")

SCALING_PARENT = {"CH": "C", "CH2": "C", "CH3": "C", "OH": "O"}


# ---------------------------------------------------------------- data

def load_xy(src) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    df = pd.read_parquet(src)
    df = df[~df["is_subsurface"].astype(bool)].reset_index(drop=True)
    feats = [c for c in df.columns if c not in META]
    return df, df[feats].astype(float), df["energy_eV"].astype(float)


def folds(groups: pd.Series, n: int, seed: int) -> np.ndarray:
    fold = np.full(len(groups), -1)
    n = min(n, groups.nunique())
    splitter = GroupKFold(n, shuffle=True, random_state=seed)
    for k, (_, te) in enumerate(splitter.split(groups, groups=groups)):
        fold[te] = k
    return fold


def lomo_masks(df: pd.DataFrame, metals: list[str]) -> dict[str, np.ndarray]:
    """Test mask per metal: every surface containing it, so training never sees that metal."""
    els = df["element_pair"].str.split(",")
    out = {}
    for m in metals:
        mask = els.map(lambda e, m=m: m in e).to_numpy()
        if mask.any() and (~mask).any():
            out[m] = mask
    return out


# ---------------------------------------------------------------- models

def xgb(cfg: dict, quick: bool, seed: int) -> XGBRegressor:
    p = dict(cfg["xgb"])
    if quick:
        p["n_estimators"] = 150
    return XGBRegressor(**p, random_state=seed, n_jobs=-1)


def linear_baseline():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))


def linear_cols(cols: list[str]) -> list[str]:
    return [c for c in cols if not c.startswith("mag_")]


def scaling_baseline(df: pd.DataFrame, fold: np.ndarray) -> pd.Series:
    """Out-of-fold scaling-relation prediction for min-site CHx/OH rows (NaN elsewhere)."""
    mins = df[df["is_min_site"].astype(bool)]
    key = ["composition", "facet"]
    parent_e = {a: mins[mins["adsorbate"] == a].groupby(key)["energy_eV"].min()
                for a in set(SCALING_PARENT.values())}
    pred = pd.Series(np.nan, index=df.index)
    for ads, parent in SCALING_PARENT.items():
        rows = mins[mins["adsorbate"] == ads]
        if rows.empty or parent_e[parent].empty:
            continue
        x = parent_e[parent].reindex(pd.MultiIndex.from_frame(rows[key])).to_numpy()
        ok = ~np.isnan(x)
        rows, x = rows[ok], x[ok]
        f = fold[rows.index]
        for k in np.unique(f):
            tr, te = f != k, f == k
            if tr.sum() < 3 or te.sum() == 0:
                continue
            a, b = np.polyfit(x[tr], rows["energy_eV"].to_numpy()[tr], 1)
            pred.loc[rows.index[te]] = a * x[te] + b
    return pred


# ---------------------------------------------------------------- metrics

def per_ads(df: pd.DataFrame, pred: pd.Series, mask: np.ndarray | None = None) -> dict:
    d = df.assign(pred=pred.to_numpy())
    if mask is not None:
        d = d[mask]
    d = d[d["pred"].notna()]
    out = {}
    for ads, g in d.groupby("adsorbate"):
        out[ads] = {"n": len(g), "mae": float(mean_absolute_error(g.energy_eV, g.pred)),
                    "rmse": float(np.sqrt(mean_squared_error(g.energy_eV, g.pred))),
                    "r2": float(r2_score(g.energy_eV, g.pred)) if len(g) > 1 else float("nan")}
    return out


def site_min(df: pd.DataFrame, pred: pd.Series) -> dict:
    """MAE of min-over-sites prediction vs DFT minimum, per adsorbate."""
    g = (df.assign(pred=pred.to_numpy())
         .groupby(["composition", "facet", "adsorbate"])
         .agg(true=("energy_eV", "min"), pred=("pred", "min")).dropna().reset_index())
    return {a: {"n_surfaces": len(x), "mae": float(mean_absolute_error(x.true, x.pred))}
            for a, x in g.groupby("adsorbate")}


def conformal(df: pd.DataFrame, pred: pd.Series, fold: np.ndarray, alpha: float) -> tuple[dict, dict]:
    """Per-adsorbate half-widths (from all OOF residuals) and held-out-fold coverage."""
    res = (df["energy_eV"] - pred).abs().to_numpy()
    width, cover = {}, {}
    for ads in sorted(df["adsorbate"].unique()):
        m = (df["adsorbate"] == ads).to_numpy()
        hits = []
        for k in np.unique(fold):
            cal, te = m & (fold != k), m & (fold == k)
            if cal.sum() < 10 or te.sum() == 0:
                continue
            q = np.quantile(res[cal], min(1.0, (1 - alpha) * (1 + 1 / cal.sum())))
            hits.append(float((res[te] <= q).mean()))
        width[ads] = float(np.quantile(res[m], 1 - alpha))
        cover[ads] = float(np.mean(hits)) if hits else float("nan")
    return width, cover


class Domain:
    """kNN applicability domain in standardised feature space."""

    def __init__(self, k: int, percentile: float):
        self.k, self.percentile = k, percentile

    def fit(self, X: pd.DataFrame, groups: pd.Series) -> Domain:
        """Threshold from GROUP-held-out distances. Rows of the same surface (other sites and
        adsorbates) are near-twins, so leave-self-out distances are far smaller than those of a
        genuinely new surface and would flag every new surface. Instead, distances are measured
        from each inner group fold to the remaining surfaces, mimicking a new-surface query."""
        self.prep = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                  StandardScaler()).fit(X)
        Z = self.prep.transform(X)
        self.nn = NearestNeighbors(n_neighbors=min(self.k, len(Z))).fit(Z)
        g = np.asarray(groups)
        inner = []
        n_inner = min(5, len(np.unique(g)))
        for tr, te in GroupKFold(n_inner).split(Z, groups=g):
            nn = NearestNeighbors(n_neighbors=min(self.k, len(tr))).fit(Z[tr])
            inner.append(nn.kneighbors(Z[te])[0].mean(1))
        self.threshold = float(np.percentile(np.concatenate(inner), self.percentile))
        return self

    def distance(self, X: pd.DataFrame) -> np.ndarray:
        d, _ = self.nn.kneighbors(self.prep.transform(X), n_neighbors=min(self.k, self.nn.n_samples_fit_))
        return d.mean(1)


def ad_vs_error(df, X, pred, fold, cfg) -> dict:
    """Fit AD on train folds, score held-out fold; error should grow with distance."""
    dist = np.full(len(df), np.nan)
    flagged = np.zeros(len(df), bool)
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        dom = Domain(cfg["ad_k"], cfg["ad_percentile"]).fit(X[tr], df.loc[tr, "composition"])
        dist[te] = dom.distance(X[te])
        flagged[te] = dist[te] > dom.threshold
    err = (df["energy_eV"] - pred).abs().to_numpy()
    bins = pd.qcut(dist, 5, labels=False, duplicates="drop")
    return {
        "mae_in_domain": float(err[~flagged].mean()) if (~flagged).any() else float("nan"),
        "mae_flagged": float(err[flagged].mean()) if flagged.any() else float("nan"),
        "frac_flagged": float(flagged.mean()),
        "mae_by_distance_quintile": [float(err[bins == b].mean()) for b in sorted(np.unique(bins))],
        "_dist": dist,
    }


def gate(head: dict, atomic: set[str], targets: dict) -> dict:
    """Phase 2 exit checks on the headline (composition) split."""
    res, all_ok = {}, True
    for ads, m in head["xgb"].items():
        target = targets["atomic"] if ads in atomic else targets["hydrogenated"]
        lin = head["baseline_linear_site"].get(ads, {}).get("mae", np.inf)
        cov = head["conformal_coverage"].get(ads, np.nan)
        ok_mae, ok_base, ok_cov = m["mae"] <= target, m["mae"] < lin, 0.85 <= cov <= 0.95
        res[ads] = {"mae": round(m["mae"], 3), "target": target, "mae_ok": bool(ok_mae),
                    "beats_linear": bool(ok_base), "coverage": round(cov, 3), "coverage_ok": bool(ok_cov),
                    "show_in_app": bool(ok_mae and ok_base)}
        if ads in atomic:
            all_ok &= ok_mae and ok_base and ok_cov
    res["atomic_all_pass"] = bool(all_ok)
    return res


# ---------------------------------------------------------------- figures

def parity_plot(df, pred, title, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ads = sorted(df["adsorbate"].unique())
    cols = min(3, len(ads))
    rows = int(np.ceil(len(ads) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows), squeeze=False)
    for ax, a in zip(axes.flat, ads, strict=False):
        m = ((df["adsorbate"] == a) & pred.notna()).to_numpy()
        yv, pv = df.loc[m, "energy_eV"], pred[m]
        lo, hi = min(yv.min(), pv.min()), max(yv.max(), pv.max())
        ax.plot([lo, hi], [lo, hi], color="0.6", lw=1)
        ax.scatter(yv, pv, s=3, alpha=0.35)
        ax.set_title(f"{a}  MAE {mean_absolute_error(yv, pv):.2f} eV  (n={m.sum()})", fontsize=10)
        ax.set_xlabel("DFT ΔE_ads (eV)")
        ax.set_ylabel("predicted (eV)")
    for ax in list(axes.flat)[len(ads):]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- main

def run(quick: bool = False) -> dict:
    full = load_config()
    cfg, seed = full["module_a"]["model"], full["seed"]
    atomic = set(full["module_a"]["atomic"])
    src = path("processed", "a_features.parquet")
    df, X, y = load_xy(src)
    log.info("training rows %d, features %d", *X.shape)

    card = {"model": "XGBRegressor", "params": cfg["xgb"] | ({"n_estimators": 150} if quick else {}),
            "quick": quick, "n_rows": len(df), "n_features": int(X.shape[1]),
            "n_surfaces": int(df.groupby(["composition", "facet"]).ngroups), "git_sha": git_sha(),
            "splits": {}}
    oof = pd.DataFrame({"id": df["id"]})
    figs = workdir() / "reports" / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    lcols = linear_cols(list(X.columns))

    for split in ("composition", "element_pair"):
        fold = folds(df[split], cfg["n_folds"], seed)
        pred, lin, mean = (pd.Series(np.nan, index=df.index) for _ in range(3))
        for k in np.unique(fold):
            tr, te = fold != k, fold == k
            pred[te] = xgb(cfg, quick, seed).fit(X[tr], y[tr]).predict(X[te])
            lin[te] = linear_baseline().fit(X.loc[tr, lcols], y[tr]).predict(X.loc[te, lcols])
            means = df[tr].groupby("adsorbate")["energy_eV"].mean()
            mean[te] = df.loc[te, "adsorbate"].map(means).to_numpy()
        width, cover = conformal(df, pred, fold, cfg["conformal_alpha"])
        ad = ad_vs_error(df, X, pred, fold, cfg)
        card["splits"][split] = {
            "n_folds": len(np.unique(fold)),
            "xgb": per_ads(df, pred), "xgb_site_min": site_min(df, pred),
            "baseline_adsorbate_mean": per_ads(df, mean),
            "baseline_linear_site": per_ads(df, lin),
            "baseline_scaling_oracle_parent": per_ads(df, scaling_baseline(df, fold)),
            "conformal_halfwidth_eV": width, "conformal_coverage": cover,
            "domain": {k: v for k, v in ad.items() if not k.startswith("_")},
        }
        oof[f"pred_{split}"], oof[f"fold_{split}"], oof[f"ad_dist_{split}"] = pred, fold, ad["_dist"]
        parity_plot(df, pred, f"Module A — GroupKFold by {split.replace('_', ' ')}",
                    figs / f"a_parity_{split}.png")
        log.info("%s split MAE: %s", split, {a: round(v["mae"], 3) for a, v in card["splits"][split]["xgb"].items()})

    if not quick:
        lomo = {}
        for metal, te in lomo_masks(df, cfg["lomo_metals"]).items():
            p = pd.Series(np.nan, index=df.index)
            p[te] = xgb(cfg, quick, seed).fit(X[~te], y[~te]).predict(X[te])
            lomo[metal] = {"n_test": int(te.sum()), "by_adsorbate": per_ads(df, p, te)}
        card["splits"]["leave_one_metal_out"] = lomo

    model = xgb(cfg, quick, seed).fit(X, y)
    domain = Domain(cfg["ad_k"], cfg["ad_percentile"]).fit(X, df["composition"])
    head = card["splits"]["composition"]
    card["gate"] = gate(head, atomic, cfg["targets_eV"])
    card["conformal_halfwidth_eV"] = head["conformal_halfwidth_eV"]
    card["ad_threshold"] = domain.threshold

    out_model = path("models", "a_xgb.joblib")
    joblib.dump({"model": model, "features": list(X.columns), "domain": domain,
                 "conformal_halfwidth_eV": head["conformal_halfwidth_eV"],
                 "train_index": df[["composition", "facet", "adsorbate", "site_type", "site_ensemble",
                                    "energy_eV"]].copy()}, out_model)
    write_meta(out_model, [src], quick=quick)
    save_table(oof, path("processed", "a_oof.parquet"), inputs=[src])
    path("models", "a_model_card.json").write_text(json.dumps(card, indent=2, default=float))
    log.info("gate: %s", json.dumps(card["gate"]))
    return card


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="A4: train/validate Module A surrogate")
    ap.add_argument("--quick", action="store_true", help="150 trees and no LOMO, for plumbing checks")
    run(ap.parse_args().quick)
