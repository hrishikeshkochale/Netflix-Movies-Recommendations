"""Matrix factorization for implicit feedback (Hu, Koren and Volinsky, ICDM 2008).

Every user and movie gets a vector of ``factors`` numbers ("taste dimensions") such
that their dot product predicts whether the user watched the movie. Watched movies
carry confidence 1 + alpha, unwatched ones confidence 1, so the model learns from
everything a user did not watch as well. Alternating least squares solves for all user
vectors with the movie vectors fixed, then the reverse, a few times.

A new user needs no retraining: their vector is solved directly from the movies they
pick ("fold-in"). The same algebra gives an exact explanation of each score as a sum
of contributions from the history movies (section 5 of the paper).
"""

from __future__ import annotations

import numpy as np

from ..data import Interactions, MovieLens
from .base import NEG, Recommender, shares


class ImplicitALS(Recommender):
    name = "als"
    label = "Matrix factorization (ALS)"

    def __init__(self, factors: int = 64, alpha: float = 10.0, reg: float = 5.0, iterations: int = 12, seed: int = 7):
        self.factors, self.alpha, self.reg, self.iterations, self.seed = factors, alpha, reg, iterations, seed

    def _solve(self, fixed: np.ndarray, gram: np.ndarray, indptr: np.ndarray, indices: np.ndarray) -> np.ndarray:
        out = np.zeros((len(indptr) - 1, self.factors))
        base = gram + self.reg * np.eye(self.factors)
        for r in range(len(indptr) - 1):
            idx = indices[indptr[r]:indptr[r + 1]]
            if len(idx) == 0:
                continue
            F = fixed[idx]
            A = base + self.alpha * (F.T @ F)
            b = (1.0 + self.alpha) * F.sum(axis=0)
            out[r] = np.linalg.solve(A, b)
        return out

    def fit(self, train: Interactions, data: MovieLens) -> "ImplicitALS":
        X = train.X
        rng = np.random.default_rng(self.seed)
        n_users, n_items = X.shape
        U = rng.normal(0, 0.01, (n_users, self.factors))
        V = rng.normal(0, 0.01, (n_items, self.factors))
        Xr, Xc = X.tocsr(), X.tocsc()
        for _ in range(self.iterations):
            U = self._solve(V, V.T @ V, Xr.indptr, Xr.indices)
            V = self._solve(U, U.T @ U, Xc.indptr, Xc.indices)
        self.U, self.V = U, V
        self.known = train.item_counts > 0
        self.gram = V.T @ V
        return self

    def _system(self, items):
        F = self.V[np.asarray(items, dtype=int)]
        A = self.gram + self.reg * np.eye(self.factors) + self.alpha * (F.T @ F)
        return F, A

    def user_vector(self, items, ratings):
        if len(items) == 0:
            return np.zeros(self.factors)
        F, A = self._system(items)
        return np.linalg.solve(A, (1.0 + self.alpha) * F.sum(axis=0))

    def score(self, items, ratings):
        s = self.V @ self.user_vector(items, ratings)
        s[~self.known] = NEG
        return s

    def explain(self, items, ratings, target, n=3):
        F, A = self._system(items)
        W = np.linalg.inv(A)
        contrib = (1.0 + self.alpha) * (F @ (W @ self.V[target]))  # one term per history movie, sums to the score
        return shares({int(i): float(c) for i, c in zip(items, contrib)}, n)

    def similar(self, item, n=10):
        norms = np.linalg.norm(self.V, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (self.V @ self.V[item]) / (norms * norms[item])
        s = np.nan_to_num(s, nan=NEG)
        s[item] = NEG
        s[~self.known] = NEG
        top = np.argsort(-s)[:n]
        return [(int(i), float(s[i])) for i in top if np.isfinite(s[i])]
