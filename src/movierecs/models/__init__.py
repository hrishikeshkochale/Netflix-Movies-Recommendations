"""The recommenders, from the simplest baseline to the hybrid."""

from __future__ import annotations

from ..data import Interactions, MovieLens
from .als import ImplicitALS
from .base import Explanation, Recommender
from .content import ContentTFIDF
from .discovery import Discovery
from .ease import EASE
from .hybrid import Hybrid
from .itemknn import ItemKNN
from .popularity import Popularity

ORDER = ("popularity", "content", "itemknn", "als", "ease", "hybrid")
LABELS = {"popularity": Popularity.label, "content": ContentTFIDF.label, "itemknn": ItemKNN.label,
          "als": ImplicitALS.label, "ease": EASE.label, "hybrid": Hybrid.label}

# Defaults are the values chosen on validation data for ml-latest-small (see reports/).
DEFAULTS: dict[str, dict] = {
    "popularity": {},
    "content": {"min_tag_movies": 2},
    "itemknn": {"k": 400, "shrink": 10.0},
    "als": {"factors": 32, "alpha": 0.5, "reg": 5.0, "iterations": 12},
    "ease": {"lam": 1000.0},
    "hybrid": {"beta": 8.0, "gamma": 0.5},
}


def fit(model: Recommender, train: Interactions, data: MovieLens) -> Recommender:
    model.fit(train, data)
    model._fitted_on = train
    return model


def build(train: Interactions, data: MovieLens, params: dict[str, dict] | None = None,
          names: tuple[str, ...] = ORDER, exclude_tags: set | None = None) -> dict[str, Recommender]:
    """Fit the named models (the hybrid reuses the fitted EASE and content models)."""
    p = {k: dict(v) for k, v in DEFAULTS.items()}
    for k, v in (params or {}).items():
        p[k].update(v)
    out: dict[str, Recommender] = {}
    need = set(names) | ({"ease", "content"} if "hybrid" in names else set())
    if "popularity" in need:
        out["popularity"] = fit(Popularity(), train, data)
    if "content" in need:
        out["content"] = fit(ContentTFIDF(exclude_tags=exclude_tags, **p["content"]), train, data)
    if "itemknn" in need:
        out["itemknn"] = fit(ItemKNN(**p["itemknn"]), train, data)
    if "als" in need:
        out["als"] = fit(ImplicitALS(**p["als"]), train, data)
    if "ease" in need:
        out["ease"] = fit(EASE(**p["ease"]), train, data)
    if "hybrid" in need:
        out["hybrid"] = fit(Hybrid(out["ease"], out["content"], **p["hybrid"]), train, data)
    return {k: out[k] for k in ORDER if k in names}


__all__ = ["Recommender", "Explanation", "Discovery", "Popularity", "ContentTFIDF", "ItemKNN", "ImplicitALS", "EASE", "Hybrid",
           "ORDER", "LABELS", "DEFAULTS", "build", "fit"]
