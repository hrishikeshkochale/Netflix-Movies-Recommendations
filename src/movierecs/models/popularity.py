"""Most-rated movies: the baseline every recommender has to beat.

It ignores the user entirely, yet it is hard to beat on MovieLens because the
movies people rate next are disproportionately the popular ones.
"""

from __future__ import annotations

import numpy as np

from ..data import Interactions, MovieLens
from .base import Recommender


class Popularity(Recommender):
    name = "popularity"
    label = "Most popular"

    def fit(self, train: Interactions, data: MovieLens) -> "Popularity":
        self.counts = train.item_counts.astype(np.float64)
        return self

    def score(self, items, ratings):
        return self.counts.copy()
