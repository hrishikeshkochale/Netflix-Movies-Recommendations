# Movie recommendations, measured and explained

Six recommenders trained on real MovieLens ratings, compared on the job a recommender
actually has: predict what each person goes on to watch and like next. Every
recommendation says which of your movies caused it, a brand new user gets
recommendations from a handful of picks, and a "discovery" dial trades obvious
blockbusters for less known films at a measured cost.

![Recommendations for someone who likes The Dark Knight, Inception and The Matrix](docs/app-taste.png)

## Results

MovieLens ml-latest-small: 100,004 ratings from 671 users. Each user's latest 20% of
ratings is held out; a recommendation is a hit if that user rated it 4 stars or more.
658 users are scored. Every setting was tuned on validation data carved out of the
training period only. Full report: [`reports/`](reports/README.md).

| Model | NDCG@10 | 95% interval | Hit@10 | vs most popular |
|---|---:|---|---:|---|
| Hybrid (EASE + content) | **0.109** | 0.097 to 0.122 | 45% | +0.043 (+0.034 to +0.053) |
| EASE (linear autoencoder) | **0.108** | 0.097 to 0.121 | 45% | +0.043 (+0.033 to +0.052) |
| Matrix factorization (ALS) | 0.101 | 0.089 to 0.112 | 45% | +0.035 (+0.025 to +0.045) |
| Item-to-item | 0.097 | 0.085 to 0.109 | 41% | +0.031 (+0.020 to +0.042) |
| Most popular | 0.066 | 0.056 to 0.075 | 30% | baseline |
| Content (genres + tags) | 0.012 | 0.009 to 0.016 | 9% | -0.053 (-0.064 to -0.043) |

![NDCG by model](reports/ndcg.png)

What the numbers say:

* **Every collaborative model beats popularity**, and the paired intervals exclude zero.
  EASE finds a movie the user goes on to love in the top 10 for 45% of users, against 30%
  for the best-seller list.
* **EASE wins among single models** and does so with one matrix inverse and one
  hyperparameter. It beats ALS by 0.008 (0.001 to 0.014) and item-to-item by 0.012
  (0.005 to 0.019), both paired over the same users.
* **The hybrid ties EASE** (+0.0005, interval -0.0005 to +0.0016). It is the only model
  besides content that ever recommends a rarely rated movie the user later liked, but on
  this data that is a handful of cases. Being honest about a tie is part of the result.
* **Genre similarity, the method of the original notebook, is about five times worse
  than recommending the most popular movies.** Content features are still useful: they
  are the only way to reach movies nobody has rated yet.
* **Discovery is free up to a point.** Pushing EASE's list away from blockbusters by half
  a standard deviation keeps NDCG at 0.109 while raising novelty and catalogue coverage
  (5.5% to 6.9%); at 1.0 it costs 2% of NDCG, at 2.0 it costs 43%.

| Discovery | NDCG@10 | Novelty (bits) | Catalogue coverage | Ratings of a typical pick |
|---:|---:|---:|---:|---:|
| 0 | 0.108 | 2.19 | 5.5% | 164 |
| 0.5 | 0.109 | 2.31 | 6.9% | 155 |
| 1.0 | 0.106 | 2.67 | 10.0% | 141 |
| 2.0 | 0.062 | 5.38 | 17.0% | 75 |

## Try it

```bash
pip install -e ".[app]"
movierecs download                      # MovieLens ml-latest-small from GroupLens
movierecs recommend --like "The Dark Knight" --like "Inception" --like "The Matrix"
movierecs similar "Toy Story" --model itemknn
movierecs user 15 --model als
streamlit run src/movierecs/app.py
```

```
You like: The Dark Knight (2008), Inception (2010), The Matrix (1999)
 1. The Lord of the Rings: The Fellowship of the Ring (2001)  [Adventure, Fantasy]
      because you liked: The Matrix (1999) 53%; The Dark Knight (2008) 28%; Inception (2010) 19%
 2. Fight Club (1999)  [Action, Crime, Drama]
      because you liked: The Matrix (1999) 50%; The Dark Knight (2008) 30%; Inception (2010) 21%
```

The app has five tabs: your taste (pick movies, choose a model, turn the discovery
dial), compare models side by side, similar movies by four different notions of
similarity, any MovieLens user's history and recommendations, and the evaluation.
Set `TMDB_API_KEY` to show posters.

![The same three movies through every model](docs/app-compare.png)

Larger datasets work the same way: `--dataset ml-1m`, `ml-25m` or `ml-32m`.

## How it works

**Data.** MovieLens from GroupLens: real 0.5 to 5 star ratings with timestamps, genres,
free-text tags and IMDb/TMDB links. The catalogue includes movies nobody has rated, so
content models can recommend them.

**Split.** Ratings are sorted by time within each user and the latest 20% held out. A
random split would let a model learn from a user's future and flatters every method.
Validation for tuning is the same split applied again to the training part. Tags a user
wrote on a movie in their own test period are dropped from the content features.

**Metrics.** NDCG@10 (hits near the top count more), hit rate, recall (divided by
min(10, liked movies)), precision and MRR, averaged over users with 95% bootstrap
intervals; differences between models are paired over the same users. Beyond accuracy:
catalogue coverage, novelty (-log2 of the share of users who rated a movie), genre
diversity within a list, and how often rarely rated liked movies are found.

**Models** (all share one interface: score the catalogue from any history, so existing
users, new users and evaluation run through the same code):

| Model | Idea | Explanation of a pick |
|---|---|---|
| Most popular | Most rated movies | none |
| Content | TF-IDF over genres, decade and user tags; profile = ratings above or below your own average | history movies with the most similar content, plus the shared genres and tags |
| Item-to-item | Cosine similarity of rating patterns, shrunk when few people rated both, top-k neighbours | the neighbours you rated |
| Matrix factorization | Implicit ALS (Hu, Koren, Volinsky 2008); new users folded in by one solve | exact decomposition of the score into history contributions (section 5 of the paper) |
| EASE | Linear autoencoder with a closed form (Steck 2019): B = -P / diag(P), P = (X'X + λI)^-1 | the learned weights from your movies to the pick |
| Hybrid | Blend of standardised EASE and content scores, trusting content more for rarely rated movies: w = γβ/(β + n) | EASE's reasons, or content's for movies without ratings |

Discovery wraps any model: `z(score) - delta × z(log(1 + ratings))`.

**Tuning** (validation NDCG@10): item-to-item k = 400; ALS 32 factors, confidence weight
0.5 (validation is flat between 0.5 and 1); EASE λ = 1000; content keeps tags used on at
least two movies; hybrid β = 8, γ = 0.5. Grids and scores are in `reports/results.json`.

## Reproduce the published numbers

The report uses the October 2016 snapshot of ml-latest-small (data fingerprint
`bf992c3c646f2f49`), which LensKit keeps in its repository:

```bash
movierecs download --source lenskit
movierecs evaluate            # about 2.5 minutes; writes reports/
```

`movierecs download` without `--source` fetches GroupLens' current ml-latest-small
(2018: 100,836 ratings from 610 users), so its numbers will differ slightly.

## Limits worth knowing

* 671 users is small: intervals are about ±0.012 NDCG, so models within 0.01 of each other
  can only be separated by the paired comparison, and sometimes not at all.
* The per-user time split keeps each user's future out of training, but other users'
  later ratings can still be in it. A global time cut is stricter and harder.
* Ratings are treated as "watched" for the collaborative models (implicit feedback);
  the stars only decide what counts as a hit and steer the content profile.
* All accurate models lean toward popular movies; the discovery dial and the coverage
  and novelty columns exist to make that visible rather than hide it.

## Tests

```bash
pip install -e ".[dev]"
pytest -q        # 35 tests, offline, about 15 seconds
```

They check the metrics against hand-computed values, the split against leakage, EASE
against scikit-learn ridge regression column by column, that the ALS explanation adds
up exactly to the score, that every model separates two planted groups of users, that
only content and the hybrid can reach unrated movies, that tuning never sees test
data, the CLI, the report and the Streamlit app. They run on a 90-user sample of
MovieLens in `tests/data/` (redistributed under the MovieLens license).

## Project layout

```
src/movierecs/
  data.py          download, load, search, sparse matrices
  split.py         per-user time split
  metrics.py       ranking and beyond-accuracy metrics, bootstrap
  models/          popularity, content, itemknn, als, ease, hybrid, discovery
  evaluate.py      tuning on validation, test evaluation, segments, discovery sweep
  report.py        Markdown report and charts
  engine.py        recommendations with explanations for the CLI and app
  cli.py, app.py
reports/           the published evaluation
legacy/            the original R notebook
```

## Data and citation

MovieLens is provided by GroupLens Research at the University of Minnesota for
non-commercial research and education. F. Maxwell Harper and Joseph A. Konstan. 2015.
The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent
Systems 5, 4: 19:1-19:19. https://doi.org/10.1145/2827872

## License

Code: MIT (see `LICENSE`). MovieLens data, including the test sample in `tests/data/`, stays under the GroupLens license above.
