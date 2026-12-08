"""Serve recommendations from models fitted on all ratings (used by the CLI and the app)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import models
from .data import Interactions, MovieLens, data_home, download, links_for, load

LIKE = 5.0  # rating assumed for a movie a new user says they like


@dataclass
class Pick:
    movie: int  # MovieLens id
    title: str
    genres: list[str]
    score: float
    because: list[dict] = field(default_factory=list)  # {"movie", "title", "share", "reason"}
    links: dict[str, str] = field(default_factory=dict)
    ratings: int = 0
    mean_rating: float | None = None


class Engine:
    def __init__(self, data: MovieLens, names: tuple[str, ...] = models.ORDER, params: dict | None = None):
        self.data = data
        self.train = Interactions.build(data.ratings, data.movies.index)
        self.models = models.build(self.train, data, params, names)
        stats = data.ratings.groupby("item").rating.agg(["size", "mean"])
        self.n_ratings = stats["size"]
        self.mean_rating = stats["mean"]
        rated = [i for i in self.n_ratings.sort_values(ascending=False, kind="stable").index if i in self.train.item_index]
        self.titles = [data.title(i) for i in rated]  # most rated first, for pickers
        self.by_title = dict(zip(self.titles, rated))
        self._discovery: dict[tuple[str, float], models.Recommender] = {}

    @classmethod
    def open(cls, dataset: str = "ml-latest-small", names: tuple[str, ...] = models.ORDER, source: str = "grouplens"):
        folder = data_home() / dataset
        if not ((folder / "ratings.csv").exists() or (folder / "ratings.dat").exists()):
            folder = download(dataset, source=source)
        return cls(load(folder, dataset), names)

    # -- lookups ---------------------------------------------------------------------------------
    def find(self, text: str) -> int:
        hits = self.data.search(text, 1)
        if not hits:
            raise LookupError(f"No movie matches '{text}'")
        return hits[0]

    def _pick(self, idx: int, score: float, model, hist_items=None, hist_ratings=None) -> Pick:
        mid = int(self.train.items[idx])
        p = Pick(mid, self.data.title(mid), list(self.data.movies.loc[mid, "genres"]), score,
                 links=links_for(self.data, mid), ratings=int(self.n_ratings.get(mid, 0)),
                 mean_rating=float(self.mean_rating[mid]) if mid in self.mean_rating.index else None)
        if hist_items is not None and len(hist_items):
            for e in model.explain(hist_items, hist_ratings, idx, 3):
                src = int(self.train.items[e.item])
                p.because.append({"movie": src, "title": self.data.title(src), "share": e.weight, "reason": e.reason})
        return p

    def model(self, name: str, discovery: float = 0.0) -> models.Recommender:
        """A fitted model, optionally re-ranked for discovery (wrappers are cached)."""
        if discovery <= 0:
            return self.models[name]
        key = (name, float(discovery))
        if key not in self._discovery:
            self._discovery[key] = models.fit(models.Discovery(self.models[name], discovery), self.train, self.data)
        return self._discovery[key]

    def for_likes(self, movie_ids: list[int], model: str = "ease", k: int = 10, ratings: list[float] | None = None,
                  discovery: float = 0.0) -> list[Pick]:
        """Recommendations for someone who tells us a few movies they like."""
        items = np.asarray([self.train.item_index[m] for m in movie_ids if m in self.train.item_index], dtype=int)
        r = np.asarray(ratings if ratings is not None else [LIKE] * len(items), dtype=float)
        m = self.model(model, discovery)
        return [self._pick(i, s, m, items, r) for i, s in m.recommend(items, r, k)]

    def for_user(self, user: int, model: str = "ease", k: int = 10) -> list[Pick]:
        items, r = self.train.history(user)
        m = self.models[model]
        return [self._pick(i, s, m, items, r) for i, s in m.recommend(items, r, k)]

    def similar(self, movie_id: int, model: str = "ease", k: int = 10) -> list[Pick]:
        m = self.models[model]
        return [self._pick(i, s, m) for i, s in m.similar(self.train.item_index[movie_id], k)]

    def user_history(self, user: int, top: int = 10) -> pd.DataFrame:
        h = self.data.ratings[self.data.ratings.user == user].sort_values(["rating", "timestamp"], ascending=False).head(top)
        return pd.DataFrame({"Movie": [self.data.title(i) for i in h.item], "Rating": h.rating.to_numpy()})
