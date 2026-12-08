"""Discovery: re-rank any model's list away from the obvious blockbusters.

Accurate recommenders lean on popular movies because popular movies are what people
watch next. This wrapper standardises a model's scores and subtracts ``delta`` times
the standardised log rating count:

    score'_i = z(score_i) - delta * z(log(1 + n_i))

``delta = 0`` is the original model; larger values surface less known movies. The
evaluation measures exactly how much accuracy each step of discovery costs.
"""

from __future__ import annotations

import numpy as np

from ..data import Interactions, MovieLens
from .base import NEG, Recommender
from .hybrid import _z


class Discovery(Recommender):
    def __init__(self, base: Recommender, delta: float = 0.5):
        self.base, self.delta = base, delta
        self.name = f"{base.name}+discovery{delta:g}"
        self.label = f"{base.label}, discovery {delta:g}"

    def fit(self, train: Interactions, data: MovieLens) -> "Discovery":
        if getattr(self.base, "_fitted_on", None) is not train:
            self.base.fit(train, data)
            self.base._fitted_on = train
        pop = np.log1p(train.item_counts.astype(np.float64))
        self.pop_z = (pop - pop.mean()) / (pop.std() or 1.0)
        return self

    def score(self, items, ratings):
        z = _z(self.base.score(items, ratings))
        out = np.full(len(z), NEG)
        f = np.isfinite(z)
        out[f] = z[f] - self.delta * self.pop_z[f]
        return out

    def explain(self, items, ratings, target, n=3):
        return self.base.explain(items, ratings, target, n)

    def similar(self, item, n=10):
        return self.base.similar(item, n)
