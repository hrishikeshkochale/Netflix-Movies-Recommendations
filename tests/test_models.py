import numpy as np
import pytest
from sklearn.linear_model import Ridge

from movierecs import models
from movierecs.models import EASE, ContentTFIDF, Discovery, Hybrid, ImplicitALS, ItemKNN, Popularity

CF = [ItemKNN(k=20), EASE(lam=10.0, min_count=1), ImplicitALS(factors=4, alpha=5.0, reg=0.5, iterations=10)]


def comedy_history(inter, n=5):
    items = np.array([inter.item_index[i] for i in range(1, n + 1)])
    return items, np.full(len(items), 5.0)


@pytest.mark.parametrize("model", CF + [ContentTFIDF()], ids=lambda m: m.name)
def test_models_keep_tastes_apart(toy, model):
    data, inter = toy
    models.fit(model, inter, data)
    items, ratings = comedy_history(inter)
    recs = [int(inter.items[i]) for i, _ in model.recommend(items, ratings, 8)]
    comedies = sum(1 for m in recs if m <= 20 or m == 41)
    assert comedies >= 7, recs
    assert not set(recs) & set(range(1, 6))  # history is never recommended


def test_popularity_ignores_the_user(toy):
    data, inter = toy
    pop = models.fit(Popularity(), inter, data)
    a = pop.recommend(*comedy_history(inter), 5)
    b = pop.recommend(np.array([inter.item_index[25]]), np.array([5.0]), 5)
    assert a[0][1] >= a[-1][1] and {i for i, _ in a} & {i for i, _ in b}


def test_only_content_and_hybrid_reach_unrated_movies(toy):
    data, inter = toy
    built = models.build(inter, data, {"ease": {"lam": 10.0, "min_count": 1}, "itemknn": {"k": 20},
                                       "als": {"factors": 4}, "hybrid": {"beta": 2.0, "gamma": 1.0}})
    unrated = inter.item_index[41]
    items, ratings = comedy_history(inter)
    for name in ("itemknn", "ease", "als"):
        assert not np.isfinite(built[name].score(items, ratings)[unrated])
    assert np.isfinite(built["content"].score(items, ratings)[unrated])
    hybrid = built["hybrid"].score(items, ratings)
    assert np.isfinite(hybrid[unrated]) and hybrid[unrated] > hybrid[inter.item_index[42]]


def test_ease_matches_ridge_regression():
    """Each column of B is a ridge regression of that movie on all other movies."""
    from movierecs.data import Interactions, MovieLens
    import pandas as pd

    rng = np.random.default_rng(1)
    X = (rng.random((60, 8)) < 0.4).astype(float)
    rows = [(u, i + 1, 4.0, 0) for u, i in zip(*np.nonzero(X))]
    ratings = pd.DataFrame(rows, columns=["user", "item", "rating", "timestamp"])
    movies = pd.DataFrame({"item": range(1, 9), "title": "x", "name": "x", "year": 2000, "genres": [[]] * 8}).set_index("item")
    inter = Interactions.build(ratings, movies.index)
    lam = 3.0
    ease = EASE(lam=lam, min_count=1).fit(inter, MovieLens(ratings, movies))
    Xm = inter.X.toarray()
    for j in range(8):
        others = [c for c in range(8) if c != j]
        ridge = Ridge(alpha=lam, fit_intercept=False).fit(Xm[:, others], Xm[:, j])
        assert np.allclose(ease.B[others, j], ridge.coef_, atol=1e-8)
        assert ease.B[j, j] == 0


def test_itemknn_shrinks_rare_pairs(toy):
    data, inter = toy
    loose = models.fit(ItemKNN(k=40, shrink=0.0), inter, data)
    tight = models.fit(ItemKNN(k=40, shrink=50.0), inter, data)
    assert tight.S.sum() < loose.S.sum()
    assert all(s > 0 for _, s in loose.similar(inter.item_index[1], 5))


def test_als_explanation_adds_up_to_the_score(toy):
    data, inter = toy
    als = models.fit(ImplicitALS(factors=6, alpha=4.0, reg=0.3, iterations=8), inter, data)
    items, ratings = comedy_history(inter)
    target = inter.item_index[10]
    F, A = als._system(items)
    contrib = (1 + als.alpha) * (F @ (np.linalg.inv(A) @ als.V[target]))
    assert contrib.sum() == pytest.approx(als.score(items, ratings)[target])
    ex = als.explain(items, ratings, target)
    assert ex and sum(e.weight for e in ex) <= 1 + 1e-9 and all(inter.items[e.item] <= 5 for e in ex)


@pytest.mark.parametrize("model", CF + [ContentTFIDF()], ids=lambda m: m.name)
def test_explanations_point_at_history(toy, model):
    data, inter = toy
    models.fit(model, inter, data)
    items, ratings = comedy_history(inter)
    top = model.recommend(items, ratings, 1)[0][0]
    ex = model.explain(items, ratings, top)
    assert ex and all(e.item in set(items) for e in ex) and 0 < sum(e.weight for e in ex) <= 1 + 1e-9


def test_content_explains_with_shared_genres(toy):
    data, inter = toy
    c = models.fit(ContentTFIDF(), inter, data)
    items, ratings = comedy_history(inter)
    ex = c.explain(items, ratings, inter.item_index[41])
    assert "comedy" in ex[0].reason


def test_content_uses_ratings_as_direction(toy):
    data, inter = toy
    c = models.fit(ContentTFIDF(), inter, data)
    # Loved comedies, hated horror: horror must sink to the bottom.
    items = np.array([inter.item_index[i] for i in (1, 2, 21, 22)])
    s = c.score(items, np.array([5.0, 5.0, 1.0, 1.0]))
    assert s[inter.item_index[3]] > s[inter.item_index[23]]


def test_discovery_trades_popularity(sample):
    from movierecs.data import Interactions

    inter = Interactions.build(sample.ratings, sample.movies.index)
    ease = models.fit(EASE(lam=100.0), inter, sample)
    items, ratings = inter.history(int(sample.ratings.user.iloc[0]))
    base = [i for i, _ in ease.recommend(items, ratings, 10)]
    same = [i for i, _ in models.fit(Discovery(ease, 0.0), inter, sample).recommend(items, ratings, 10)]
    bold = [i for i, _ in models.fit(Discovery(ease, 2.0), inter, sample).recommend(items, ratings, 10)]
    counts = inter.item_counts
    assert same == base
    assert counts[bold].mean() < counts[base].mean()


def test_recommend_is_sorted_and_respects_exclude(toy):
    data, inter = toy
    ease = models.fit(EASE(lam=10.0, min_count=1), inter, data)
    items, ratings = comedy_history(inter)
    first = ease.recommend(items, ratings, 3)
    scores = [s for _, s in first]
    assert scores == sorted(scores, reverse=True)
    again = ease.recommend(items, ratings, 3, exclude=np.array([first[0][0]]))
    assert first[0][0] not in [i for i, _ in again]


def test_build_reuses_fitted_parts_for_the_hybrid(toy):
    data, inter = toy
    built = models.build(inter, data, {"ease": {"min_count": 1}}, names=("hybrid",))
    assert list(built) == ["hybrid"] and isinstance(built["hybrid"], Hybrid)
    assert built["hybrid"].cf._fitted_on is inter
