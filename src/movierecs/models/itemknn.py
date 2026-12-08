"""Item-to-item collaborative filtering ("people who watched this also watched").

Two movies are similar when the same people rate both: cosine similarity between
their columns of the user-movie matrix, shrunk toward zero when few people rated
both (a pair seen together twice should not look as similar as one seen together 200
times). Each movie keeps only its ``k`` most similar neighbours. A user's score for a
movie is the summed similarity to the movies they have rated, so every recommendation
comes with the movies that caused it.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..data import Interactions, MovieLens
from .base import NEG, Recommender, shares


class ItemKNN(Recommender):
    name = "itemknn"
    label = "Item-to-item"

    def __init__(self, k: int = 100, shrink: float = 10.0, block: int = 2048):
        self.k, self.shrink, self.block = k, shrink, block

    def fit(self, train: Interactions, data: MovieLens) -> "ItemKNN":
        X = train.X.tocsc().astype(np.float32)
        n = X.shape[1]
        counts = np.asarray(X.sum(axis=0)).ravel()
        norms = np.sqrt(counts)
        rows, cols, vals = [], [], []
        XT = X.T.tocsr()
        for start in range(0, n, self.block):
            stop = min(n, start + self.block)
            co = np.asarray((XT @ X[:, start:stop]).todense())  # n x block co-occurrence counts
            with np.errstate(divide="ignore", invalid="ignore"):
                sim = co / np.outer(norms, norms[start:stop])
                sim = np.nan_to_num(sim, nan=0.0, posinf=0.0)
                sim *= np.nan_to_num(co / (co + self.shrink))  # 0/0 when shrink is 0 and the pair never co-occurs
            for c in range(stop - start):
                sim[start + c, c] = 0.0
            kk = min(self.k, n - 1)
            top = np.argpartition(-sim, kk - 1, axis=0)[:kk]  # neighbours of each column item
            for c in range(stop - start):
                nb = top[:, c]
                v = sim[nb, c]
                keep = v > 0
                rows.extend(nb[keep])
                cols.extend([start + c] * int(keep.sum()))
                vals.extend(v[keep])
        # S[j, i] = similarity of neighbour j to item i
        self.S = sp.csc_matrix((np.asarray(vals, dtype=np.float32), (rows, cols)), shape=(n, n))
        self.known = counts > 0
        return self

    def score(self, items, ratings):
        x = np.zeros(self.S.shape[0], dtype=np.float32)
        x[np.asarray(items, dtype=int)] = 1.0
        s = np.asarray(self.S.T @ x).ravel().astype(np.float64)
        s[~self.known] = NEG
        return s

    def explain(self, items, ratings, target, n=3):
        col = self.S.getcol(target)
        sims = dict(zip(col.indices.tolist(), col.data.tolist()))
        return shares({int(i): sims.get(int(i), 0.0) for i in items}, n)

    def similar(self, item, n=10):
        col = self.S.getcol(item)
        order = np.argsort(-col.data)[:n]
        return [(int(col.indices[o]), float(col.data[o])) for o in order]
