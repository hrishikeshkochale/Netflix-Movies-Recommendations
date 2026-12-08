"""The interface every recommender implements.

A model is fitted on a training :class:`~movierecs.data.Interactions` table and then
scores the whole catalogue for any *history* (a list of movies with ratings). Scoring
from a history rather than a user id means the same code serves existing users,
brand new users who pick a few movies they like, and evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..data import Interactions, MovieLens

NEG = -np.inf  # score for movies a model cannot rank (e.g. collaborative models on unrated movies)


@dataclass
class Explanation:
    item: int  # the history movie (dense index) that contributed
    weight: float  # its share of the score, between 0 and 1
    reason: str = ""  # optional text such as shared genres and tags


class Recommender:
    name = "base"
    label = "Base"

    def fit(self, train: Interactions, data: MovieLens) -> "Recommender":
        raise NotImplementedError

    def score(self, items: np.ndarray, ratings: np.ndarray) -> np.ndarray:
        """Scores for every catalogue item given a history (dense item indices and ratings)."""
        raise NotImplementedError

    def explain(self, items: np.ndarray, ratings: np.ndarray, target: int, n: int = 3) -> list[Explanation]:
        """Which history movies pushed ``target`` up the list. Empty if the model cannot say."""
        return []

    def similar(self, item: int, n: int = 10) -> list[tuple[int, float]]:
        """Movies most similar to ``item`` according to this model."""
        return []

    # -- helpers shared by all models --------------------------------------------------------
    def recommend(self, items: np.ndarray, ratings: np.ndarray, k: int = 10, exclude: np.ndarray | None = None
                  ) -> list[tuple[int, float]]:
        """Top ``k`` (item, score) pairs, never including the history or ``exclude``."""
        s = np.asarray(self.score(items, ratings), dtype=np.float64).copy()
        s[np.asarray(items, dtype=int)] = NEG
        if exclude is not None and len(exclude):
            s[np.asarray(exclude, dtype=int)] = NEG
        finite = np.isfinite(s)
        if not finite.any():
            return []
        k = min(k, int(finite.sum()))
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.lexsort((top, -s[top]))]  # by score, ties by index: deterministic
        return [(int(i), float(s[i])) for i in top]


def shares(contrib: dict[int, float], n: int) -> list[Explanation]:
    """Turn raw positive contributions into the top ``n`` explanations with weights summing to 1."""
    pos = {k: v for k, v in contrib.items() if v > 0}
    total = sum(pos.values())
    if total <= 0:
        return []
    top = sorted(pos.items(), key=lambda kv: (-kv[1], kv[0]))[:n]
    return [Explanation(i, v / total) for i, v in top]
