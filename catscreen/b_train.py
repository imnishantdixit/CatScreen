"""B4 — Module B QSAR: model selection, Y-randomisation, locked external test (BUILD_PLAN Phase 4).

  * Scaffold split 80/20, seeded, done ONCE. The test-set ids and their sha256 are written to
    data/splits/b_scaffold_split.json (committed). Later runs reuse that file; a changed dataset
    raises instead of silently re-splitting (use --relock deliberately). Every external-test
    evaluation is appended to data/splits/b_test_evaluations.log.
  * Candidates: ridge, PLS (2/3/5/8 components), random forest, gradient boosting, each on IE% and on
    logit(IE/100). Imputation, variance and correlation filtering sit inside the pipeline, so they
    are refitted per fold (review #10).
  * Selection: 5 x 5 repeated scaffold-grouped CV on the training set only; best mean R2.
  * Y-randomisation: 50 label permutations of the selected model; pass = real CV R2 above every
    scrambled R2 (empirical p < 1/51); cR2p reported.
  * External test: R2 (= Q2_F2), Q2_F1, RMSE, MAE, CCC. Split-conformal 90 % half-width from CV.
  * Two models: full (RDKit + xTB) and an RDKit-only fallback for molecules where xTB fails.

    python -m catscreen.b_train            # full run
    python -m catscreen.b_train --quick    # 1 CV repeat, 10 permutations (plumbing)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from catscreen.b_domain import Domain, prep_transform, williams_plot
from catscreen.common.io import ROOT, get_logger, git_sha, load_config, path, save_table, workdir
from catscreen.common.ml import CorrFilter, LogitPct, expit_pct

log = get_logger("b_train")
CONDITIONS = "1 mM inhibitor, carbon steel, 1 M HCl, EIS, 25-30 C (Fe-HCl-317, Pham et al. 2024)"


# --------------------------------------------------------------------------- data and split
def feature_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    rd = [c for c in df.columns if c.startswith("rd_")]
    xtb = [c for c in df.columns if c.startswith(("xtb_", "xtbH_")) and c not in ("xtb_status", "xtb_error")]
    return {"full": rd + xtb, "rdkit": rd}


def scaffold_groups(df: pd.DataFrame) -> pd.Series:
    return df["scaffold"].where(df["scaffold"].fillna("") != "", df["std_smiles"])  # acyclic: own group


def scaffold_split(df: pd.DataFrame, frac: float, seed: int) -> list[str]:
    """Bemis-Murcko scaffold split: scaffold groups too big for the test set go to train; the rest
    are shuffled (seeded) into test until it holds `frac` of the molecules. Returns test names."""
    groups = scaffold_groups(df)
    sizes = groups.value_counts()
    n_test = round(frac * len(df))
    small = np.array(sorted(sizes[sizes <= n_test / 2].index))
    np.random.default_rng(seed).shuffle(small)
    chosen, count = [], 0
    for g in small:
        if count + sizes[g] <= n_test:
            chosen.append(g)
            count += sizes[g]
    return sorted(df.loc[groups.isin(chosen), "name"])


def ids_hash(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


SPLIT_FILE = ROOT / "data" / "splits" / "b_scaffold_split.json"
EVAL_LOG = ROOT / "data" / "splits" / "b_test_evaluations.log"


def locked_split(df: pd.DataFrame, frac: float, seed: int, relock: bool = False, split_file=SPLIT_FILE) -> list[str]:
    fresh = scaffold_split(df, frac, seed)
    if split_file.exists() and not relock:
        s = json.loads(split_file.read_text())
        if ids_hash(s["test_ids"]) != s["sha256"]:
            raise RuntimeError(f"{split_file} was edited: stored hash does not match its ids")
        missing = set(s["test_ids"]) - set(df["name"])
        if missing:
            raise RuntimeError(f"locked test molecules missing from the data ({len(missing)}); "
                               "the dataset changed. Re-split only deliberately with --relock.")
        if ids_hash(fresh) != s["sha256"]:
            log.warning("re-running the split now gives a different test set; keeping the locked one")
        return s["test_ids"]
    split_file.parent.mkdir(parents=True, exist_ok=True)
    split_file.write_text(json.dumps({
        "method": "Bemis-Murcko scaffold split", "seed": seed, "test_fraction": frac,
        "n_total": len(df), "n_test": len(fresh), "sha256": ids_hash(fresh), "test_ids": fresh,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"), "git_sha": git_sha()}, indent=1))
    log.info("locked a new test set: %d molecules -> %s", len(fresh), split_file)
    return fresh


# --------------------------------------------------------------------------- models
def candidates(seed: int) -> dict:
    return {
        "ridge": lambda: RidgeCV(alphas=np.logspace(-2, 4, 25)),
        "pls2": lambda: PLSRegression(2, scale=False),
        "pls3": lambda: PLSRegression(3, scale=False),
        "pls5": lambda: PLSRegression(5, scale=False),
        "pls8": lambda: PLSRegression(8, scale=False),
        "rf": lambda: RandomForestRegressor(500, min_samples_leaf=2, max_features=0.33, n_jobs=-1,
                                            random_state=seed),
        "gbm": lambda: GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                                                 subsample=0.8, random_state=seed),
    }


def make_pipe(est_factory, target: str, corr: float, clip: tuple[float, float]):
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("variance", VarianceThreshold(0.0)),
        ("corr", CorrFilter(corr)),
        ("scale", StandardScaler()),
        ("model", est_factory()),
    ])
    if target == "ie":
        return TransformedTargetRegressor(regressor=pipe)
    return TransformedTargetRegressor(regressor=pipe, func=LogitPct(*clip), inverse_func=expit_pct,
                                      check_inverse=False)


def metrics(y, p, y_train_mean: float | None = None) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    out = {"r2": float(r2_score(y, p)), "rmse": float(np.sqrt(mean_squared_error(y, p))),
           "mae": float(mean_absolute_error(y, p))}
    out["ccc"] = float(2 * np.cov(y, p, bias=True)[0, 1] / (y.var() + p.var() + (y.mean() - p.mean()) ** 2))
    if y_train_mean is not None:
        out["q2_f1"] = float(1 - ((y - p) ** 2).sum() / ((y - y_train_mean) ** 2).sum())
        out["q2_f2"] = out["r2"]
    return out


def cv(make, X, y, groups, folds: int, repeats: int, seed: int):
    """Repeated scaffold-grouped CV. Returns per-fold metrics and the OOF predictions of repeat 0."""
    per_fold, oof0 = [], np.full(len(y), np.nan)
    for r in range(repeats):
        for tr, te in GroupKFold(folds, shuffle=True, random_state=seed + r).split(X, y, groups):
            p = make().fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
            per_fold.append(metrics(y[te], p))
            if r == 0:
                oof0[te] = p
    return per_fold, oof0


def summarise_folds(per_fold: list[dict]) -> dict:
    f = pd.DataFrame(per_fold)
    return {f"{k}_mean": float(f[k].mean()) for k in ("r2", "rmse", "mae")} | \
           {f"{k}_sd": float(f[k].std()) for k in ("r2", "rmse", "mae")}


def y_randomisation(make, X, y, groups, folds, n, seed) -> dict:
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n):
        pf, _ = cv(make, X, rng.permutation(y), groups, folds, 1, seed)
        scores.append(float(np.mean([m["r2"] for m in pf])))
    return {"n": n, "r2_scrambled_mean": float(np.mean(scores)), "r2_scrambled_max": float(np.max(scores)),
            "r2_scrambled": scores}


def conformal_halfwidth(residuals: np.ndarray, alpha: float) -> float:
    r = np.sort(np.abs(residuals[~np.isnan(residuals)]))
    k = int(np.ceil((len(r) + 1) * (1 - alpha))) - 1
    return float(r[min(k, len(r) - 1)])


# --------------------------------------------------------------------------- one model family
def train_family(name: str, df: pd.DataFrame, feats: list[str], test_ids: list[str], cfg: dict,
                 seed: int, quick: bool, only: list[str] | None = None) -> tuple[dict, dict, pd.DataFrame, dict]:
    mcfg = cfg["model"]
    repeats = 1 if quick else mcfg["cv_repeats"]
    n_perm = 10 if quick else mcfg["n_yrandomisation"]
    clip = tuple(mcfg["logit_clip_percent"])
    is_test = df["name"].isin(test_ids).to_numpy()
    tr, te = df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)
    Xtr, Xte = tr[feats], te[feats]
    ytr, yte = tr["ie_percent"].to_numpy(float), te["ie_percent"].to_numpy(float)
    groups = scaffold_groups(tr).to_numpy()

    table, oofs = [], {}
    for est_name, factory in candidates(seed).items():
        if only and est_name not in only:
            continue
        for target in ("ie", "logit"):
            def make(f=factory, t=target):
                return make_pipe(f, t, mcfg["corr_threshold"], clip)
            pf, oof = cv(make, Xtr, ytr, groups, mcfg["cv_folds"], repeats, seed)
            row = {"model": est_name, "target": target} | summarise_folds(pf)
            table.append(row)
            oofs[(est_name, target)] = oof
            log.info("[%s] %-5s %-5s CV R2 %6.3f ± %.3f  MAE %5.2f", name, est_name, target,
                     row["r2_mean"], row["r2_sd"], row["mae_mean"])
    cv_table = pd.DataFrame(table).sort_values("r2_mean", ascending=False)
    best = cv_table.iloc[0]
    est_name, target = best["model"], best["target"]
    factory = candidates(seed)[est_name]

    def make_best():
        return make_pipe(factory, target, mcfg["corr_threshold"], clip)

    yr = y_randomisation(make_best, Xtr, ytr, groups, mcfg["cv_folds"], n_perm, seed)
    r2_real = float(best["r2_mean"])
    yr["cr2p"] = float(np.sqrt(max(r2_real, 0)) * np.sqrt(max(r2_real - yr["r2_scrambled_mean"], 0)))
    yr["pass"] = bool(r2_real > yr["r2_scrambled_max"])

    final = make_best().fit(Xtr, ytr)
    p_te = np.clip(final.predict(Xte), 0, 100)
    test = metrics(yte, p_te, float(ytr.mean()))
    oof = oofs[(est_name, target)]
    hw = conformal_halfwidth(ytr - oof, mcfg["conformal_alpha"])
    test["conformal_coverage"] = float((np.abs(yte - p_te) <= hw).mean())

    # Domain in the space of the top-k descriptors (permutation importance of the final model).
    reg = final.regressor_
    prep_names = [str(f) for f in np.asarray(feats)[reg[1].get_support()][reg[2].keep_]]
    imp = permutation_importance(final, Xtr, ytr, n_repeats=5, random_state=seed, n_jobs=-1)
    top = [feats[i] for i in np.argsort(-imp.importances_mean)[: mcfg["leverage_top_k"]]]
    dom = Domain(top, mcfg["ad_tanimoto_min"]).fit(Xtr, tr["std_smiles"], tr["name"], ytr)
    a_tr, a_te = dom.assess(Xtr, tr["std_smiles"]), dom.assess(Xte, te["std_smiles"])
    rmse_cv = float(np.sqrt(np.nanmean((ytr - oof) ** 2)))
    a_tr["std_residual"] = (ytr - oof) / rmse_cv
    a_te["std_residual"] = (yte - p_te) / rmse_cv
    ind = a_te["in_domain"].to_numpy()
    test["in_domain_fraction"] = float(ind.mean())
    test["mae_in_domain"] = float(np.abs(yte - p_te)[ind].mean()) if ind.any() else None
    test["mae_out_of_domain"] = float(np.abs(yte - p_te)[~ind].mean()) if (~ind).any() else None

    bg = np.random.default_rng(seed).choice(len(Xtr), size=min(50, len(Xtr)), replace=False)
    bundle = {
        "name": "b_model" if name == "full" else f"b_model_{name}", "family": name, "pipeline": final,
        "features": feats, "features_prep": prep_names, "domain": dom,
        "background": prep_transform(final, Xtr.iloc[bg]), "conformal_halfwidth": hw,
        "conditions": CONDITIONS, "model": est_name, "target": target,
    }
    card = {
        "family": name, "n_features_in": len(feats), "n_features_after_filter": len(prep_names),
        "n_train": len(tr), "n_test": len(te),
        "cv": {"folds": mcfg["cv_folds"], "repeats": repeats, "grouping": "Bemis-Murcko scaffold"},
        "cv_table": cv_table.to_dict("records"),
        "selected": {"model": est_name, "target": target} |
                    {k: float(best[k]) for k in ("r2_mean", "r2_sd", "rmse_mean", "mae_mean")},
        "y_randomisation": {k: v for k, v in yr.items() if k != "r2_scrambled"},
        "external_test": test, "conformal_halfwidth_ie": hw,
        "domain": {"descriptors": top, "h_star": dom.h_star, "tanimoto_min": dom.tanimoto_min,
                   "train_in_domain_fraction": float(a_tr["in_domain"].mean())},
    }
    preds = pd.concat([
        tr[["name", "std_smiles", "ie_percent"]].assign(set="train", pred=oof).join(a_tr),
        te[["name", "std_smiles", "ie_percent"]].assign(set="test", pred=p_te).join(a_te)], ignore_index=True)
    return bundle, card, preds, yr


def figures(preds: pd.DataFrame, card: dict, yr: dict, h_star: float, tag: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figdir = workdir() / "reports" / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    williams_plot(preds[preds.set == "train"], preds[preds.set == "test"], h_star, figdir / f"b_williams{tag}.png")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for s, mk in (("train", "o"), ("test", "^")):
        q = preds[preds.set == s]
        ax[0].scatter(q["ie_percent"], q["pred"], s=16, marker=mk, alpha=0.7,
                      label="train (CV)" if s == "train" else "external test")
    ax[0].plot([0, 100], [0, 100], "k--", lw=1)
    t = card["external_test"]
    ax[0].set(xlabel="measured IE %", ylabel="predicted IE %",
              title=f"{card['selected']['model']}/{card['selected']['target']}: test R² {t['r2']:.2f}, MAE {t['mae']:.1f}")
    ax[0].legend(fontsize=8)
    ax[1].hist(yr["r2_scrambled"], bins=15, color="grey")
    ax[1].axvline(card["selected"]["r2_mean"], c="C3", lw=2, label="real CV R²")
    ax[1].set(xlabel="CV R² with scrambled labels", ylabel="count", title=f"Y-randomisation (n={yr['n']})")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figdir / f"b_parity_yrand{tag}.png", dpi=150)
    plt.close(fig)


def run(quick: bool = False, relock: bool = False, only: list[str] | None = None) -> dict:
    full_cfg = load_config()
    cfg, seed = full_cfg["module_b"], full_cfg["seed"]
    src = path("processed", "b_features.parquet")
    df = pd.read_parquet(src)
    # Tests run in a temporary workdir and must never touch the committed lock file.
    split_file = SPLIT_FILE if workdir() == ROOT else workdir() / "data" / "splits" / SPLIT_FILE.name
    eval_log = split_file.parent / EVAL_LOG.name
    test_ids = locked_split(df, cfg["model"]["test_fraction"], seed, relock, split_file)
    sets = feature_sets(df)
    cards = {}
    for fam in ("full", "rdkit"):
        bundle, card, preds, yr = train_family(fam, df, sets[fam], test_ids, cfg, seed, quick, only)
        tag = "" if fam == "full" else "_rdkit"
        figures(preds, card, yr, bundle["domain"].h_star, tag)
        save_table(preds, path("processed", f"b_predictions{tag}.parquet"), inputs=[src])
        joblib.dump(bundle, path("models", f"{bundle['name']}.joblib"))
        cards[fam] = card
    t = cards["full"]["external_test"]
    gate = {
        "external_r2": t["r2"], "r2_target": cfg["model"]["r2_target"],
        "r2_pass": bool(t["r2"] >= cfg["model"]["r2_target"]),
        "cv_r2_mean_sd": [cards["full"]["selected"]["r2_mean"], cards["full"]["selected"]["r2_sd"]],
        "y_randomisation_pass": cards["full"]["y_randomisation"]["pass"],
    }
    created = datetime.now(UTC).isoformat(timespec="seconds")
    card = {"conditions": CONDITIONS, "split": {"sha256": ids_hash(test_ids), "n_test": len(test_ids)},
            "quick": quick, "models": cards, "gate": gate, "git_sha": git_sha(), "created_utc": created}
    path("models", "b_model_card.json").write_text(json.dumps(card, indent=2, default=float))
    sel = cards["full"]["selected"]
    with open(eval_log, "a") as fh:
        fh.write(f"{created}\tgit {card['git_sha']}\tquick={quick}\tsplit {ids_hash(test_ids)[:12]}\t"
                 f"{sel['model']}/{sel['target']}\tR2 {t['r2']:.3f}\tMAE {t['mae']:.2f}\n")
    log.info("gate: %s", gate)
    return card


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--relock", action="store_true", help="re-split deliberately (dataset changed)")
    a = ap.parse_args()
    run(a.quick, a.relock)


if __name__ == "__main__":
    main()
