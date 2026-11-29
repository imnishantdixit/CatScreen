"""B5 — Applicability domain, explanations and the prediction API for Module B.

Domain (OECD principle 3), two independent checks; a molecule is in domain only if it passes both:
  * Leverage: h = x (X^T X)^-1 x^T in the space of the k most important descriptors of the final
    model (standardised, with intercept), warning leverage h* = 3(k+1)/n. A full-descriptor
    leverage is meaningless when p ~ n, hence the top-k space.
  * Structural similarity: max Tanimoto (Morgan r=2, 2048 bits) to the training set >= threshold.
Explanation: top-5 SHAP contributions (permutation explainer on the model's input descriptors, so
values are in IE% units even for the logit-target model).

    from catscreen.b_domain import predict
    predict("NC(=S)N/N=C/C=C/c1ccccc1")

    python -m catscreen.b_domain --demo     # demo molecules: domain verdict first, then prediction
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache

import joblib
import numpy as np
import pandas as pd
from rdkit import DataStructs

from catscreen.b_curate import CurationError, fingerprint, standardise
from catscreen.common.io import get_logger, path

log = get_logger("b_domain")


@dataclass
class Domain:
    features: list[str]
    tanimoto_min: float
    mean_: np.ndarray | None = field(default=None, repr=False)
    scale_: np.ndarray | None = field(default=None, repr=False)
    xtx_inv: np.ndarray | None = field(default=None, repr=False)
    h_star: float = float("nan")
    train_smiles: list[str] = field(default_factory=list, repr=False)
    train_names: list[str] = field(default_factory=list, repr=False)
    train_y: list[float] = field(default_factory=list, repr=False)

    def _design(self, X: pd.DataFrame) -> np.ndarray:
        Z = (X[self.features].to_numpy(float) - self.mean_) / self.scale_
        Z = np.nan_to_num(Z, nan=0.0)  # missing descriptor = training mean
        return np.hstack([np.ones((len(Z), 1)), Z])

    def fit(self, X: pd.DataFrame, smiles, names, y) -> Domain:
        A = X[self.features].to_numpy(float)
        self.mean_ = np.nanmean(A, axis=0)
        self.scale_ = np.nanstd(A, axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        D = self._design(X)
        self.xtx_inv = np.linalg.pinv(D.T @ D)
        self.h_star = 3 * (len(self.features) + 1) / len(D)
        self.train_smiles, self.train_names = list(smiles), list(names)
        self.train_y = [float(v) for v in y]
        return self

    def leverage(self, X: pd.DataFrame) -> np.ndarray:
        D = self._design(X)
        return np.einsum("ij,jk,ik->i", D, self.xtx_inv, D)

    def _fps(self):
        if getattr(self, "_fp_cache", None) is None:
            self._fp_cache = [fingerprint(s) for s in self.train_smiles]
        return self._fp_cache

    def similarity(self, smiles: str, k: int = 3) -> tuple[float, list[dict]]:
        sims = np.array(DataStructs.BulkTanimotoSimilarity(fingerprint(smiles), self._fps()))
        order = np.argsort(-sims)[:k]
        return float(sims[order[0]]), [{"name": self.train_names[i], "smiles": self.train_smiles[i],
                                        "ie_percent": self.train_y[i], "tanimoto": float(sims[i])} for i in order]

    def assess(self, X: pd.DataFrame, smiles) -> pd.DataFrame:
        out = pd.DataFrame({"leverage": self.leverage(X),
                            "max_tanimoto": [self.similarity(s, 1)[0] for s in smiles]}, index=X.index)
        out["in_domain"] = (out["leverage"] <= self.h_star) & (out["max_tanimoto"] >= self.tanimoto_min)
        return out

    def __getstate__(self):  # never pickle the fingerprint cache
        return {k: v for k, v in self.__dict__.items() if k != "_fp_cache"}


# --------------------------------------------------------------------------- explanation
# Pipelines are TransformedTargetRegressor(Pipeline([imputer, variance, corr, scaler, model])).
N_PREP = 3


def prep_transform(pipe, X: pd.DataFrame) -> np.ndarray:
    return pipe.regressor_[:N_PREP].transform(X)


def ie_from_prep(pipe):
    """f(Z) -> IE% for Z in the space after imputation/variance/correlation filtering."""
    tail = pipe.regressor_[N_PREP:]

    def f(Z):
        z = tail.predict(np.asarray(Z, float))
        return pipe.inverse_func(z) if pipe.inverse_func is not None else z
    return f


def shap_top(bundle: dict, X: pd.DataFrame, k: int = 5) -> list[dict]:
    import shap
    pipe = bundle["pipeline"]
    names = bundle["features_prep"]
    Z = prep_transform(pipe, X[bundle["features"]])
    est = pipe.regressor_[-1]
    if bundle.get("target") == "ie" and hasattr(est, "estimators_"):
        # Tree ensemble on IE% directly: exact TreeSHAP on the scaled inputs (scaling is 1:1 per
        # feature, so contributions map to the same names). Milliseconds instead of seconds.
        vals = shap.TreeExplainer(est).shap_values(pipe.regressor_[N_PREP:-1].transform(Z))[0]
    else:  # logit target or linear/PLS: model-agnostic, still in IE% units
        explainer = shap.PermutationExplainer(ie_from_prep(pipe), bundle["background"], seed=0)
        vals = explainer(Z, max_evals=max(2 * Z.shape[1] + 1, 500), silent=True).values[0]
    order = np.argsort(-np.abs(vals))[:k]
    return [{"feature": names[i], "value": float(Z[0, i]), "contribution_ie_percent": float(vals[i])}
            for i in order]


# --------------------------------------------------------------------------- prediction API
@cache
def load_bundle(name: str) -> dict:
    p = path("models", f"{name}.joblib")
    if not p.exists():
        raise FileNotFoundError(f"{p} not found: run `make train-b` first")
    return joblib.load(p)


def featurize_one(std_smiles: str, inchikey: str, with_xtb: bool) -> pd.DataFrame:
    from catscreen.b_features import featurize
    return featurize(pd.DataFrame({"std_smiles": [std_smiles], "inchikey": [inchikey]}), with_xtb=with_xtb)


def predict(smiles: str, explain: bool = True) -> dict:
    """Predict IE% (1 mM, carbon steel, 1 M HCl, EIS, 25-30 C) with interval, domain and explanation.
    Raises CurationError (a ValueError) with a readable message for invalid or out-of-scope input."""
    try:
        std, key = standardise(smiles)
    except CurationError as exc:
        raise CurationError(f"Cannot predict for {smiles!r}: {exc}. Enter a valid organic SMILES, "
                            "e.g. NC(=S)N/N=C/C=C/c1ccccc1") from None
    warnings = []
    bundle = load_bundle("b_model")
    try:
        X = featurize_one(std, key, with_xtb=True)
        if X["xtb_status"].iloc[0] != "ok":
            raise RuntimeError(X["xtb_error"].iloc[0])
    except Exception as exc:  # noqa: BLE001 — any xTB failure falls back to the RDKit-only model
        warnings.append(f"xTB descriptors unavailable ({exc}); used the RDKit-only model")
        bundle = load_bundle("b_model_rdkit")
        X = featurize_one(std, key, with_xtb=False)
    Xf = X.reindex(columns=bundle["features"])
    ie = float(np.clip(bundle["pipeline"].predict(Xf)[0], 0, 100))
    hw = bundle["conformal_halfwidth"]
    dom: Domain = bundle["domain"]
    a = dom.assess(Xf, [std]).iloc[0]
    if not a["in_domain"]:
        warnings.append("outside the applicability domain: treat the number as unreliable")
    return {
        "input": smiles, "std_smiles": std, "inchikey": key, "model": bundle["name"],
        "conditions": bundle["conditions"],
        "ie_percent": ie, "interval_90": [max(0.0, ie - hw), min(100.0, ie + hw)],
        "in_domain": bool(a["in_domain"]), "leverage": float(a["leverage"]), "h_star": float(dom.h_star),
        "max_tanimoto": float(a["max_tanimoto"]), "tanimoto_min": dom.tanimoto_min,
        "neighbours": dom.similarity(std, 3)[1],
        "explanation": shap_top(bundle, Xf) if explain else [],
        "warnings": warnings,
    }


def williams_plot(train: pd.DataFrame, test: pd.DataFrame, h_star: float, out) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.scatter(train["leverage"], train["std_residual"], s=14, alpha=0.6, label="train (CV)")
    ax.scatter(test["leverage"], test["std_residual"], s=24, marker="^", label="external test")
    ax.axvline(h_star, ls="--", c="k", lw=1)
    for y in (-3, 3):
        ax.axhline(y, ls="--", c="grey", lw=1)
    ax.set_xlabel(f"leverage (h* = {h_star:.2f})")
    ax.set_ylabel("standardised residual")
    ax.set_title("Williams plot")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def demo() -> dict:
    """BUILD_PLAN Phase 4 step 5: report the domain verdict BEFORE any comparison with measurement."""
    import json

    from catscreen.common.io import load_config, workdir
    out = []
    for m in load_config()["module_b"]["demo_molecules"]:
        r = predict(m["smiles"])
        verdict = "IN domain" if r["in_domain"] else "OUT of domain"
        log.info("%s: %s (leverage %.3f vs h* %.3f; max Tanimoto %.2f vs %.2f)", m["name"], verdict,
                 r["leverage"], r["h_star"], r["max_tanimoto"], r["tanimoto_min"])
        log.info("%s: predicted IE %.1f %% (90%% interval %.1f-%.1f) with %s", m["name"], r["ie_percent"],
                 *r["interval_90"], r["model"])
        out.append({"name": m["name"], "domain_verdict": verdict, **r,
                    "measured_ie_percent": m.get("measured_ie_percent"),
                    "measured_note": m.get("measured_note", "no measured value under these conditions "
                                           "in the curated data; Chem to supply one from the literature")})
    rep = workdir() / "reports" / "b_demo.json"
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps(out, indent=2, default=float))
    return {"molecules": out}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("smiles", nargs="?")
    a = ap.parse_args()
    if a.demo:
        demo()
    elif a.smiles:
        import json
        print(json.dumps(predict(a.smiles), indent=2, default=float))
