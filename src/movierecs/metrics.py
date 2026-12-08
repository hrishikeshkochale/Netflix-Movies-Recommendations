"""Ranking metrics, beyond-accuracy metrics and bootstrap confidence intervals.

Accuracy (per user, then averaged over users):

* hit@k: 1 if any liked held-out movie is in the top k
* precision@k: liked movies in the top k, divided by k
* recall@k: liked movies in the top k, divided by min(k, number liked)
  (the min keeps users with many liked movies from capping recall below 1)
* ndcg@k: like recall but hits near the top count more (log2 position discount)
* mrr: 1 / rank of the first liked movie (0 if none in the list)

Beyond accuracy (over the whole set of lists):

* coverage: share of the catalogue that appears in anyone's top k
* novelty: mean self-information -log2(p) of recommended movies, where p is the share of
  users who rated the movie; recommending only blockbusters scores low
* diversity: mean pairwise genre dissimilarity (1 - Jaccard) inside a list
* popularity: mean rating count of recommended movies
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def user_metrics(recs: Sequence[int], relevant: set[int], k: int) -> dict[str, float]:
    top = list(recs[:k])
    hits = [1.0 if i in relevant else 0.0 for i in top]
    n_hit = sum(hits)
    dcg = sum(h / math.log2(pos + 2) for pos, h in enumerate(hits))
    ideal = sum(1.0 / math.log2(pos + 2) for pos in range(min(k, len(relevant))))
    first = next((pos for pos, h in enumerate(hits) if h), None)
    return {
        "hit": 1.0 if n_hit else 0.0,
        "precision": n_hit / k,
        "recall": n_hit / min(k, len(relevant)) if relevant else 0.0,
        "ndcg": dcg / ideal if ideal else 0.0,
        "mrr": 1.0 / (first + 1) if first is not None else 0.0,
    }


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean, resampling users."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def paired_difference(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict[str, float]:
    """Mean of a - b over the same users with a bootstrap interval and the share of resamples below zero."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return {"diff": float(d.mean()), "low": float(np.quantile(means, 0.025)), "high": float(np.quantile(means, 0.975)),
            "p_le_0": float((means <= 0).mean())}


def coverage(lists: Sequence[Sequence[int]], catalogue_size: int) -> float:
    return len({i for lst in lists for i in lst}) / catalogue_size if catalogue_size else 0.0


def novelty(lists: Sequence[Sequence[int]], item_users: np.ndarray, n_users: int) -> float:
    """Mean -log2(share of users who rated the item); unrated items count as rated by one user."""
    vals = [-math.log2(max(item_users[i], 1) / n_users) for lst in lists for i in lst]
    return float(np.mean(vals)) if vals else 0.0


def diversity(lists: Sequence[Sequence[int]], genres: Sequence[frozenset]) -> float:
    per_list = []
    for lst in lists:
        pairs = [(a, b) for x, a in enumerate(lst) for b in lst[x + 1:]]
        if not pairs:
            continue
        d = []
        for a, b in pairs:
            ga, gb = genres[a], genres[b]
            union = len(ga | gb)
            d.append(1 - len(ga & gb) / union if union else 0.0)
        per_list.append(np.mean(d))
    return float(np.mean(per_list)) if per_list else 0.0


def mean_popularity(lists: Sequence[Sequence[int]], item_users: np.ndarray) -> float:
    vals = [item_users[i] for lst in lists for i in lst]
    return float(np.mean(vals)) if vals else 0.0
