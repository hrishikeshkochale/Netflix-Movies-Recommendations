"""Tune on validation data, then measure every model on held-out test ratings.

Protocol (the same for every model):

1. Split each user's ratings by time: the latest 20% are the test set.
2. Split the remaining 80% the same way again: the latest 20% of it is validation.
3. Choose each model's hyperparameters by NDCG@10 on validation.
4. Refit on the full 80% with those settings and recommend 10 movies per user,
   excluding everything they already rated.
5. A recommendation is a hit if the user rated it 4 stars or more in the test period.
   Users with no such movie in their test period are skipped (they cannot score).
6. Report the mean over users with 95% bootstrap intervals, paired differences against
   the popularity baseline, coverage, novelty and diversity, and results by how many
   ratings a user had and for rarely rated movies.
"""

from __future__ import annotations

import itertools
import json
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from . import metrics, models
from .data import Interactions, MovieLens
from .split import LIKED, liked, temporal_split

GRID: dict[str, dict[str, list]] = {
    "content": {"min_tag_movies": [1, 2]},
    "itemknn": {"k": [50, 100, 200, 400, 800], "shrink": [10.0]},
    "als": {"factors": [16, 32, 64], "alpha": [0.5, 1.0, 2.0, 5.0, 20.0], "reg": [5.0]},
    "ease": {"lam": [100.0, 300.0, 1000.0, 3000.0]},
    "hybrid": {"beta": [0.5, 2.0, 8.0], "gamma": [0.25, 0.5, 1.0]},
}
DISCOVERY = [0.0, 0.25, 0.5, 1.0, 2.0]  # popularity penalties measured on the best single model
SEGMENTS = [(0, 30, "under 30 ratings"), (30, 100, "30 to 99"), (100, 10**9, "100 or more")]
RARE = 5  # a movie with fewer training ratings than this counts as rarely rated


@dataclass
class Config:
    k: int = 10
    test_frac: float = 0.2
    min_ratings: int = 5
    liked: float = LIKED
    n_boot: int = 1000
    seed: int = 0
    tune: bool = True


@dataclass
class RunResult:
    per_user: pd.DataFrame  # model, user, hit, precision, recall, ndcg, mrr, n_train
    lists: dict[str, dict[int, list[int]]]  # model -> user -> recommended dense item indices
    beyond: dict[str, dict[str, float]] = field(default_factory=dict)
    rare: dict[str, float] = field(default_factory=dict)


def run(train_df: pd.DataFrame, test_df: pd.DataFrame, data: MovieLens, params: dict[str, dict],
        cfg: Config, names: tuple[str, ...] = models.ORDER) -> RunResult:
    """Fit the named models on ``train_df`` and score them on ``test_df``."""
    train = Interactions.build(train_df, data.movies.index)
    exclude_tags = set(zip(test_df.user.astype(int), test_df.item.astype(int)))
    fitted = models.build(train, data, params, names, exclude_tags=exclude_tags)
    return score_models(fitted, train, test_df, data, cfg)


def score_models(fitted: dict, train: Interactions, test_df: pd.DataFrame, data: MovieLens, cfg: Config) -> RunResult:
    targets = liked(test_df, cfg.liked)
    counts = train.item_counts
    rows, lists = [], {m: {} for m in fitted}
    rare_hits = {m: 0 for m in fitted}
    rare_total = 0
    for user, rel_ids in sorted(targets.items()):
        if user not in train.user_index:
            continue
        items, ratings = train.history(user)
        relevant = {train.item_index[i] for i in rel_ids if i in train.item_index}
        if not relevant:
            continue
        rare_rel = {i for i in relevant if counts[i] < RARE}
        rare_total += len(rare_rel)
        for name, model in fitted.items():
            recs = [i for i, _ in model.recommend(items, ratings, cfg.k)]
            lists[name][user] = recs
            rows.append({"model": name, "user": user, "n_train": len(items), **metrics.user_metrics(recs, relevant, cfg.k)})
            rare_hits[name] += len(rare_rel & set(recs))
    per_user = pd.DataFrame(rows)
    res = RunResult(per_user, lists)
    users_per_item = counts.astype(float)
    genres = [frozenset(data.movies.loc[i, "genres"]) if i in data.movies.index else frozenset() for i in train.items]
    n_users = train.R.shape[0]
    for name in fitted:
        L = list(lists[name].values())
        res.beyond[name] = {
            "coverage": metrics.coverage(L, int((counts > 0).sum())),
            "novelty": metrics.novelty(L, users_per_item, n_users),
            "diversity": metrics.diversity(L, genres),
            "mean_popularity": metrics.mean_popularity(L, users_per_item),
        }
        res.rare[name] = rare_hits[name] / rare_total if rare_total else float("nan")
    res.rare["_count"] = rare_total
    return res


def tune(train_df: pd.DataFrame, data: MovieLens, cfg: Config, log=print) -> tuple[dict[str, dict], dict]:
    """Grid search on a validation split carved out of the training data."""
    inner, valid = temporal_split(train_df, cfg.test_frac, cfg.min_ratings)
    chosen: dict[str, dict] = {}
    trace: dict[str, list] = {}
    for name in ("content", "itemknn", "als", "ease"):
        grid = GRID[name]
        best, best_score = None, -1.0
        trace[name] = []
        for combo in itertools.product(*grid.values()):
            p = dict(zip(grid.keys(), combo))
            t0 = time.time()
            r = run(inner, valid, data, {name: p}, cfg, names=(name,))
            score = float(r.per_user.ndcg.mean())
            trace[name].append({**p, "ndcg": round(score, 4), "seconds": round(time.time() - t0, 1)})
            log(f"  {name} {p}: ndcg@{cfg.k} {score:.4f}")
            if score > best_score:
                best, best_score = p, score
        chosen[name] = best
    # The hybrid only blends two fitted models, so fit them once and vary the blend.
    train = Interactions.build(inner, data.movies.index)
    base = models.build(train, data, chosen, ("ease", "content"),
                        exclude_tags=set(zip(valid.user.astype(int), valid.item.astype(int))))
    trace["hybrid"] = []
    best, best_score = None, -1.0
    grid = GRID["hybrid"]
    for combo in itertools.product(*grid.values()):
        p = dict(zip(grid.keys(), combo))
        hybrid = models.fit(models.Hybrid(base["ease"], base["content"], **p), train, data)
        r = score_models({"hybrid": hybrid}, train, valid, data, cfg)
        score = float(r.per_user.ndcg.mean())
        trace["hybrid"].append({**p, "ndcg": round(score, 4)})
        log(f"  hybrid {p}: ndcg@{cfg.k} {score:.4f}")
        if score > best_score:
            best, best_score = p, score
    chosen["hybrid"] = best
    return chosen, trace


def summarize(res: RunResult, cfg: Config, baseline: str = "popularity", reference: str = "ease") -> pd.DataFrame:
    rows = []
    pu = res.per_user
    base = pu[pu.model == baseline].set_index("user")
    for name in [m for m in models.ORDER if m in res.lists]:
        d = pu[pu.model == name].set_index("user")
        row = {"model": name, "label": models.LABELS[name], "users": len(d)}
        for metric in ("hit", "precision", "recall", "ndcg", "mrr"):
            lo, hi = metrics.bootstrap_ci(d[metric].to_numpy(), cfg.n_boot, cfg.seed)
            row[metric] = d[metric].mean()
            row[f"{metric}_low"], row[f"{metric}_high"] = lo, hi
        if name != baseline and len(base):
            diff = metrics.paired_difference(d.ndcg.loc[base.index].to_numpy(), base.ndcg.to_numpy(), cfg.n_boot, cfg.seed)
            row.update({"ndcg_vs_pop": diff["diff"], "ndcg_vs_pop_low": diff["low"], "ndcg_vs_pop_high": diff["high"]})
        ref = pu[pu.model == reference].set_index("user")
        if name != reference and len(ref):
            diff = metrics.paired_difference(d.ndcg.loc[ref.index].to_numpy(), ref.ndcg.to_numpy(), cfg.n_boot, cfg.seed)
            row.update({"ndcg_vs_ease": diff["diff"], "ndcg_vs_ease_low": diff["low"], "ndcg_vs_ease_high": diff["high"]})
        row.update(res.beyond[name])
        row["rare_recall"] = res.rare[name]
        rows.append(row)
    return pd.DataFrame(rows)


def by_segment(res: RunResult) -> pd.DataFrame:
    pu = res.per_user
    out = []
    for lo, hi, label in SEGMENTS:
        seg = pu[(pu.n_train >= lo) & (pu.n_train < hi)]
        for name, g in seg.groupby("model"):
            out.append({"segment": label, "model": name, "users": len(g), "ndcg": g.ndcg.mean()})
    return pd.DataFrame(out)


def evaluate(data: MovieLens, cfg: Config | None = None, log=print) -> dict:
    cfg = cfg or Config()
    t0 = time.time()
    train_df, test_df = temporal_split(data.ratings, cfg.test_frac, cfg.min_ratings)
    log(f"Data: {data.summary()}")
    log(f"Train {len(train_df):,} ratings, test {len(test_df):,}")
    if cfg.tune:
        log("Tuning on validation (latest 20% of each user's training ratings)")
        params, trace = tune(train_df, data, cfg, log)
    else:
        params, trace = {k: dict(v) for k, v in models.DEFAULTS.items()}, {}
    log(f"Chosen settings: {params}")
    train = Interactions.build(train_df, data.movies.index)
    fitted = models.build(train, data, params, exclude_tags=set(zip(test_df.user.astype(int), test_df.item.astype(int))))
    res = score_models(fitted, train, test_df, data, cfg)
    table = summarize(res, cfg)
    segments = by_segment(res)
    log("Discovery trade-off on EASE")
    disc = []
    for delta in DISCOVERY:
        m = models.fit(models.Discovery(fitted["ease"], delta), train, data)
        r = score_models({"d": m}, train, test_df, data, cfg)
        disc.append({"delta": delta, "ndcg": float(r.per_user.ndcg.mean()), "hit": float(r.per_user.hit.mean()),
                     **r.beyond["d"]})
        log(f"  delta {delta}: ndcg {disc[-1]['ndcg']:.4f}, novelty {disc[-1]['novelty']:.2f}")
    return {
        "dataset": data.summary(), "config": asdict(cfg), "params": params, "tuning": trace,
        "split": {"train_ratings": len(train_df), "test_ratings": len(test_df),
                  "eval_users": int(table.users.max()), "rare_liked_test_items": res.rare.get("_count", 0)},
        "results": table.to_dict(orient="records"), "segments": segments.to_dict(orient="records"),
        "discovery": disc, "seconds": round(time.time() - t0, 1),
    }


def save(result: dict, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
