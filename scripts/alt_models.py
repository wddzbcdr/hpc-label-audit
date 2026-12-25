"""The other model settings of plans SR11 (L, S, R) and SR12 (F, Q)."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression


class Forest:
    """Random forest. A missing reading becomes a value below all others."""

    def fit(self, X, y):
        self.model = RandomForestClassifier(
            200, min_samples_leaf=20, max_features="sqrt", class_weight="balanced", random_state=0, n_jobs=1
        ).fit(self._fill(X), y)
        return self

    @staticmethod
    def _fill(X):
        return np.where(np.isfinite(X), X, -1e6).astype("f4")

    def predict_proba(self, X):
        return self.model.predict_proba(self._fill(X))


class Linear:
    """Logistic regression on standardised, clipped inputs. A missing reading becomes the mean, with a flag of its own."""

    def __init__(self, C=0.1):
        self.C = C

    def _prepare(self, X):
        gone = ~np.isfinite(X)
        z = np.clip((np.where(gone, self.mean, X) - self.mean) / self.std, -5, 5)
        return np.concatenate([z, gone[:, self.flags]], 1).astype("f4")

    def fit(self, X, y):
        X = np.asarray(X, "f8")
        X[~np.isfinite(X)] = np.nan
        self.mean = np.nan_to_num(np.nanmean(X, 0))
        s = np.nanstd(X, 0)
        self.std = np.where(np.isfinite(s) & (s > 1e-9), s, 1)
        self.flags = np.flatnonzero(np.isnan(X).any(0))
        self.model = LogisticRegression(C=self.C, class_weight="balanced", max_iter=500).fit(self._prepare(X), y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(self._prepare(np.asarray(X, "f4")))


def make(name):
    shared = dict(max_features=0.3, early_stopping=False, class_weight="balanced", random_state=0)
    if name == "L":
        return HistGradientBoostingClassifier(
            max_iter=600, learning_rate=0.03, max_leaf_nodes=63, min_samples_leaf=30, l2_regularization=1, **shared
        )
    if name == "S":
        return HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.05, max_leaf_nodes=7, min_samples_leaf=500, l2_regularization=10, **shared
        )
    if name == "F":
        return Forest()
    return Linear(0.001 if name == "Q" else 0.1)
