"""Module A applicability domain. Lives in its own module (not a_train) so the pickled model
references `catscreen.a_domain.Domain`; a class defined in a script run with `python -m` pickles
as `__main__.Domain` and cannot be loaded by a_screen or the app."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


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
