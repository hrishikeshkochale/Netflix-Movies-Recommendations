"""Content-based recommendations: movies described by genres, decade and user tags.

Each movie becomes a TF-IDF vector over tokens such as ``genre:sci-fi``,
``decade:1990s`` and ``tag:time travel``. A user's taste profile is the sum of the
movies they rated, weighted by how far each rating sits above or below their own
average (so a 2-star rating pushes away from similar movies). Recommendations are the
movies closest to that profile.

The original R notebook used genres alone, which makes every action-crime-drama
equally similar to The Dark Knight. Tags (written by MovieLens users: "dark",
"nonlinear", "Christopher Nolan") break those ties. Because it needs no ratings for the
movie being recommended, this is the only model here that can suggest a movie nobody
has rated yet.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from ..data import Interactions, MovieLens
from .base import Explanation, NEG, Recommender, shares

TIE_BREAK = 1e-6  # orders movies with identical content by popularity, nothing more


def _norm_tag(tag: str) -> str:
    return re.sub(r"\s+", " ", str(tag).strip().lower())


class ContentTFIDF(Recommender):
    name = "content"
    label = "Content (genres + tags)"

    def __init__(self, min_tag_movies: int = 1, exclude_tags: set[tuple[int, int]] | None = None):
        self.min_tag_movies = min_tag_movies
        self.exclude_tags = exclude_tags or set()  # (user, movie) pairs whose tags must not be used

    def fit(self, train: Interactions, data: MovieLens) -> "ContentTFIDF":
        movies = data.movies
        tags = data.tags
        if len(tags) and self.exclude_tags:
            keep = [(u, i) not in self.exclude_tags for u, i in zip(tags.user, tags.item)]
            tags = tags[keep]
        tag_lists: dict[int, Counter] = {}
        if len(tags):
            norm = tags.assign(tag=tags.tag.map(_norm_tag))
            per_tag = norm.groupby("tag").item.nunique()
            usable = set(per_tag[per_tag >= self.min_tag_movies].index)
            for item, group in norm[norm.tag.isin(usable)].groupby("item"):
                tag_lists[int(item)] = Counter(group.tag)
        docs = []
        self.tokens: list[list[str]] = []
        for mid in train.items:
            toks = []
            if mid in movies.index:
                row = movies.loc[mid]
                toks += [f"genre:{g.lower()}" for g in row["genres"]]
                if pd.notna(row["year"]):
                    toks.append(f"decade:{int(row['year']) // 10 * 10}s")
            for t, c in tag_lists.get(int(mid), {}).items():
                toks += [f"tag:{t}"] * c
            self.tokens.append(sorted(set(toks)))
            docs.append(toks)
        self.vectorizer = TfidfVectorizer(analyzer=lambda d: d, sublinear_tf=True, norm="l2")
        self.V = self.vectorizer.fit_transform(docs).tocsr()  # items x tokens
        self.has_content = np.asarray(self.V.getnnz(axis=1) > 0)
        self.prior = np.log1p(train.item_counts) * TIE_BREAK
        return self

    def _weights(self, ratings: np.ndarray) -> np.ndarray:
        r = np.asarray(ratings, dtype=float)
        w = r - r.mean() if len(r) > 1 else np.ones_like(r)
        if not (w > 0).any():  # every rating the same: treat them all as likes
            w = np.ones_like(r)
        return w

    def profile(self, items, ratings):
        w = self._weights(ratings)
        return np.asarray(self.V[np.asarray(items, dtype=int)].T @ w).ravel()

    def score(self, items, ratings):
        if len(items) == 0:
            return self.prior.copy()
        s = np.asarray(self.V @ self.profile(items, ratings)).ravel() + self.prior
        s[~self.has_content] = NEG
        return s

    def explain(self, items, ratings, target, n=3):
        items = np.asarray(items, dtype=int)
        sims = np.asarray((self.V[items] @ self.V[target].T).todense()).ravel()
        contrib = {int(i): float(s * w) for i, s, w in zip(items, sims, self._weights(ratings))}
        out = shares(contrib, n)
        target_toks = set(self.tokens[target])
        for e in out:
            common = [t.split(":", 1)[1] for t in self.tokens[e.item] if t in target_toks and not t.startswith("decade")]
            e.reason = ", ".join(common[:4])
        return out

    def similar(self, item, n=10):
        s = np.asarray((self.V @ self.V[item].T).todense()).ravel() + self.prior
        s[item] = NEG
        s[~self.has_content] = NEG
        top = np.argsort(-s)[:n]
        return [(int(i), float(s[i])) for i in top if np.isfinite(s[i])]
