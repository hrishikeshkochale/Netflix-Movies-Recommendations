import math

import numpy as np
import pandas as pd
import pytest

from movierecs import metrics
from movierecs.data import Interactions, _clean_title, load
from movierecs.split import liked, temporal_split


def test_titles_and_years(sample):
    dk = sample.search("the dark knight", 1)[0]
    assert sample.title(dk) == "The Dark Knight (2008)"
    assert _clean_title("Amelie (Fabuleux destin d'Amélie Poulain, Le) (2001)").startswith("Amelie")
    assert _clean_title("Matrix, The (1999)") == "The Matrix"


def test_search_prefers_exact_then_popular_then_fuzzy(sample):
    first = sample.search("toy story", 3)
    assert sample.title(first[0]) == "Toy Story (1995)"
    assert sample.title(sample.search("dark knigth", 1)[0]).startswith("The Dark Knight")  # typo
    assert sample.search("", 3) == []


def test_catalogue_includes_unrated_movies(sample):
    inter = Interactions.build(sample.ratings, sample.movies.index)
    assert inter.R.shape[1] == len(sample.movies)
    assert (inter.item_counts == 0).sum() == 40
    items, ratings = inter.history(int(sample.ratings.user.iloc[0]))
    assert len(items) == len(ratings) > 0 and set(np.unique(inter.X.data)) == {1.0}


def test_fingerprint_is_stable_and_sensitive(sample):
    from conftest import SAMPLE

    again = load(SAMPLE, "x")
    assert again.fingerprint == sample.fingerprint
    changed = sample.ratings.copy()
    changed.loc[0, "rating"] = 0.5 if changed.loc[0, "rating"] != 0.5 else 1.0
    assert type(sample)(changed, sample.movies).fingerprint != sample.fingerprint


def test_ml1m_layout(tmp_path):
    (tmp_path / "ratings.dat").write_text("1::10::5::100\n1::20::3::200\n2::10::4::150\n")
    (tmp_path / "movies.dat").write_text("10::Heat (1995)::Action|Crime\n20::Casino (1995)::Drama\n", encoding="latin-1")
    d = load(tmp_path, "ml-1m")
    assert len(d.ratings) == 3 and d.movies.loc[10, "genres"] == ["Action", "Crime"] and d.title(20) == "Casino (1995)"


def test_temporal_split_holds_out_each_users_latest_ratings():
    rows = [(1, i, 4.0, 100 + i) for i in range(10)] + [(2, i, 3.0, 50) for i in range(3)]
    train, test = temporal_split(pd.DataFrame(rows, columns=["user", "item", "rating", "timestamp"]), 0.2, 5)
    assert sorted(test.item) == [8, 9] and set(test.user) == {1}  # user 2 has too few ratings to split
    assert train[train.user == 1].timestamp.max() < test.timestamp.min()


def test_split_breaks_time_ties_deterministically():
    rows = [(1, i, 4.0, 7) for i in (5, 3, 9, 1, 7)]
    _, test = temporal_split(pd.DataFrame(rows, columns=["user", "item", "rating", "timestamp"]), 0.2, 5)
    assert list(test.item) == [9]


def test_liked_threshold():
    test = pd.DataFrame({"user": [1, 1, 2], "item": [10, 11, 12], "rating": [4.0, 3.5, 2.0], "timestamp": [1, 2, 3]})
    assert liked(test) == {1: {10}}


def test_ranking_metrics_by_hand():
    m = metrics.user_metrics([5, 1, 7, 2], {1, 2, 9}, k=4)
    assert m["hit"] == 1 and m["precision"] == 0.5 and m["recall"] == pytest.approx(2 / 3)
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert m["ndcg"] == pytest.approx(dcg / idcg) and m["mrr"] == 0.5
    assert metrics.user_metrics([1, 2], {3}, 2)["ndcg"] == 0
    # recall divides by min(k, relevant): finding 2 of 50 liked movies in a top 2 is perfect recall
    assert metrics.user_metrics([1, 2], set(range(1, 51)), 2)["recall"] == 1


def test_bootstrap_and_paired_difference():
    rng = np.random.default_rng(0)
    a = rng.normal(0.3, 0.1, 500)
    lo, hi = metrics.bootstrap_ci(a)
    assert lo < a.mean() < hi and hi - lo < 0.03
    d = metrics.paired_difference(a + 0.05, a)
    assert d["diff"] == pytest.approx(0.05) and d["p_le_0"] == 0


def test_beyond_accuracy_metrics():
    lists = [[0, 1], [0, 2]]
    assert metrics.coverage(lists, 4) == 0.75
    users = np.array([100, 10, 1, 0])
    assert metrics.novelty([[0]], users, 100) == 0 and metrics.novelty([[2]], users, 100) == pytest.approx(math.log2(100))
    g = [frozenset({"a"}), frozenset({"a"}), frozenset({"b"})]
    assert metrics.diversity([[0, 1]], g) == 0 and metrics.diversity([[0, 2]], g) == 1
