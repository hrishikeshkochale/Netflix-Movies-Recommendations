"""Train/test splits that respect time.

For every user, ratings are sorted by timestamp and the most recent share is held
out: the model sees what you watched before and must predict what you watched
next, which is the job a recommender actually has. A random split would let a model
learn from your future ratings, which flatters every method (and popularity most).

Validation comes from splitting the training part again the same way, so tuning
never looks at the test ratings.
"""

from __future__ import annotations

import math

import pandas as pd

LIKED = 4.0  # a held-out rating of 4 stars or more counts as a movie the user liked


def temporal_split(ratings: pd.DataFrame, test_frac: float = 0.2, min_ratings: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out each user's latest ``test_frac`` of ratings (at least one).

    Users with fewer than ``min_ratings`` ratings stay entirely in training.
    Ties in time are broken by movie id so the split is deterministic.
    """
    if not 0 < test_frac < 1:
        raise ValueError("test_frac must be between 0 and 1")
    df = ratings.sort_values(["user", "timestamp", "item"], kind="mergesort").copy()
    n = df.groupby("user")["item"].transform("size")
    pos = df.groupby("user").cumcount()
    n_test = n.map(lambda k: max(1, math.ceil(k * test_frac)) if k >= min_ratings else 0)
    is_test = pos >= (n - n_test)
    return df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)


def liked(test: pd.DataFrame, threshold: float = LIKED) -> dict[int, set[int]]:
    """Per user, the held-out movies they rated at or above ``threshold``."""
    pos = test[test.rating >= threshold]
    return {int(u): set(map(int, g.item)) for u, g in pos.groupby("user")}
