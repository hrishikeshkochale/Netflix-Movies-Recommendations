"""EASE: a linear item-to-item model with a closed-form solution (Steck, WWW 2019).

It learns a weight matrix B so that each user's history, multiplied by B, reproduces
that history as well as possible, with B's diagonal forced to zero (a movie may not
predict itself). The solution needs one matrix inverse:

    P = (X'X + lambda I)^-1,   B = -P / diag(P),   diag(B) = 0

No training loop, one hyperparameter, and on MovieLens it is consistently among the
most accurate top-N methods, including against deep models. Unlike cosine
item-to-item, the weights can be negative ("people who watch X rarely watch Y") and
account for overlap between the history movies.

Memory grows with the square of the number of movies, so only the ``max_items`` most
rated movies (with at least ``min_count`` ratings) are modelled.
"""

from __future__ import annotations

import numpy as np

from ..data import Interactions, MovieLens
from .base import NEG, Recommender, shares


class EASE(Recommender):
    name = "ease"
    label = "EASE (linear autoencoder)"

    def __init__(self, lam: float = 300.0, min_count: int = 2, max_items: int = 20000):
        self.lam, self.min_count, self.max_items = lam, min_count, max_items

    def fit(self, train: Interactions, data: MovieLens) -> "EASE":
        counts = train.item_counts
        order = np.argsort(-counts, kind="stable")
        keep = order[counts[order] >= self.min_count][: self.max_items]
        self.sub = np.sort(keep)  # catalogue indices modelled
        self.pos = np.full(len(counts), -1)
        self.pos[self.sub] = np.arange(len(self.sub))
        X = train.X[:, self.sub]
        G = (X.T @ X).toarray().astype(np.float64)
        G[np.diag_indices_from(G)] += self.lam
        P = np.linalg.inv(G)
        B = P / (-np.diag(P))
        B[np.diag_indices_from(B)] = 0.0
        self.B = B
        self.n_items = len(counts)
        return self

    def score(self, items, ratings):
        s = np.full(self.n_items, NEG)
        p = self.pos[np.asarray(items, dtype=int)]
        p = p[p >= 0]
        s[self.sub] = self.B[p].sum(axis=0) if len(p) else 0.0
        return s

    def explain(self, items, ratings, target, n=3):
        t = self.pos[target]
        if t < 0:
            return []
        return shares({int(i): float(self.B[self.pos[i], t]) for i in items if self.pos[i] >= 0}, n)

    def similar(self, item, n=10):
        p = self.pos[item]
        if p < 0:
            return []
        row = self.B[p]
        order = np.argsort(-row)[:n]
        return [(int(self.sub[o]), float(row[o])) for o in order if row[o] > 0]
