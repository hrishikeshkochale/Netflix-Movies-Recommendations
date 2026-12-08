"""Hybrid: collaborative filtering where there is data, content where there is not.

Collaborative models are accurate for movies with many ratings and blind to movies
with none. The hybrid standardises both models' scores for the user and blends them
per movie, trusting content more when a movie has few ratings:

    w_i = gamma * beta / (beta + n_i),   score_i = (1 - w_i) z_cf,i + w_i z_content,i

where n_i is the movie's number of training ratings and gamma caps the content share.
For a movie the collaborative model cannot score, z_cf is set to its lowest value, so
a movie nobody has rated can still rise on content alone (with gamma = 1 it gets the
pure content score).
"""

from __future__ import annotations

import numpy as np

from ..data import Interactions, MovieLens
from .base import NEG, Recommender


def _z(s: np.ndarray) -> np.ndarray:
    out = np.full_like(s, np.nan, dtype=np.float64)
    f = np.isfinite(s)
    if f.sum() > 1:
        sd = s[f].std()
        out[f] = (s[f] - s[f].mean()) / (sd if sd > 0 else 1.0)
    elif f.any():
        out[f] = 0.0
    return out


class Hybrid(Recommender):
    name = "hybrid"
    label = "Hybrid (CF + content)"

    def __init__(self, cf: Recommender, content: Recommender, beta: float = 2.0, gamma: float = 1.0):
        self.cf, self.content, self.beta, self.gamma = cf, content, beta, gamma

    def fit(self, train: Interactions, data: MovieLens) -> "Hybrid":
        # Components may already be fitted (evaluation reuses them); fit only if needed.
        for m in (self.cf, self.content):
            if not getattr(m, "_fitted_on", None) is train:
                m.fit(train, data)
                m._fitted_on = train
        self.n = train.item_counts.astype(np.float64)
        self.w = self.gamma * self.beta / (self.beta + self.n)
        return self

    def score(self, items, ratings):
        zc = _z(self.cf.score(items, ratings))
        zt = _z(self.content.score(items, ratings))
        cf_known, ct_known = np.isfinite(zc), np.isfinite(zt)
        if cf_known.any():
            zc[~cf_known] = zc[cf_known].min()  # the collaborative model has nothing to say
        s = np.full(len(self.n), NEG)
        both = ct_known & (cf_known | (self.n == 0))
        s[both] = (1 - self.w[both]) * zc[both] + self.w[both] * zt[both]
        only_cf = cf_known & ~ct_known
        s[only_cf] = zc[only_cf]
        return s

    def explain(self, items, ratings, target, n=3):
        if self.n[target] > 0:
            out = self.cf.explain(items, ratings, target, n)
            if out:
                return out
        return self.content.explain(items, ratings, target, n)

    def similar(self, item, n=10):
        return self.cf.similar(item, n) if self.n[item] > 0 else self.content.similar(item, n)
