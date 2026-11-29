"""Picklable sklearn pieces shared by Module B training and prediction. They live in an importable
module (not in a script run with -m) so saved models load anywhere."""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, TransformerMixin


class CorrFilter(BaseEstimator, TransformerMixin):
    """Drop the later column of every pair with |r| > threshold. Fitted per CV fold."""

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.abs(np.nan_to_num(np.corrcoef(X, rowvar=False)))
        keep: list[int] = []
        for j in range(X.shape[1]):
            if all(r[j, k] <= self.threshold for k in keep):
                keep.append(j)
        self.keep_ = np.array(keep, dtype=int)
        return self

    def transform(self, X):
        return np.asarray(X, float)[:, self.keep_]


def _logit_pct(y, lo: float, hi: float):
    return logit(np.clip(np.asarray(y, float), lo, hi) / 100)


def expit_pct(z):
    return 100 * expit(np.asarray(z, float))


class LogitPct:
    """Picklable forward transform with the configured clip."""

    def __init__(self, lo: float, hi: float):
        self.lo, self.hi = lo, hi

    def __call__(self, y):
        return _logit_pct(y, self.lo, self.hi)
