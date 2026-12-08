"""MovieLens data: download, load and index.

MovieLens (GroupLens Research, University of Minnesota) is the standard public
dataset for recommender research: real 0.5 to 5 star ratings with timestamps, movie
genres, free-text user tags, and links to IMDb and TMDB. Supported releases:

* ``ml-latest-small``: about 100k ratings, the default (fast, runs anywhere)
* ``ml-1m``: 1M ratings, the classic benchmark
* ``ml-25m`` and ``ml-32m``: the large research releases

Use is free for research and education under the GroupLens license (no commercial
use, cite the dataset, no implied endorsement). The data is downloaded, not bundled.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

GROUPLENS = "https://files.grouplens.org/datasets/movielens/{name}.zip"
# The October 2016 snapshot of ml-latest-small that LensKit keeps in its repository.
# The published results in reports/ use it, so they can be reproduced exactly.
LENSKIT_MIRROR = "https://raw.githubusercontent.com/lenskit/lkpy/main/data/ml-latest-small/{file}"
DATASETS = ("ml-latest-small", "ml-1m", "ml-25m", "ml-32m")
USER_AGENT = "movierecs/2.0 (+https://github.com/hrishikeshkochale/netflix-movies-recommendations)"


def data_home() -> Path:
    return Path(os.environ.get("MOVIERECS_DATA", Path.home() / ".cache" / "movierecs"))


def download(name: str = "ml-latest-small", dest: Path | None = None, source: str = "grouplens") -> Path:
    """Download a MovieLens release (once) and return its folder."""
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name}. Choose from {', '.join(DATASETS)}")
    dest = Path(dest or data_home())
    folder = dest / name
    if (folder / "ratings.csv").exists() or (folder / "ratings.dat").exists():
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    if source == "lenskit":
        if name != "ml-latest-small":
            raise ValueError("The LensKit mirror only has ml-latest-small")
        for f in ("ratings.csv", "movies.csv", "tags.csv", "links.csv", "README.txt"):
            (folder / f).write_bytes(_get(LENSKIT_MIRROR.format(file=f)))
        return folder
    with zipfile.ZipFile(io.BytesIO(_get(GROUPLENS.format(name=name)))) as z:
        for member in z.namelist():
            base = member.split("/")[-1]
            if base.endswith((".csv", ".dat", ".txt")) and base:
                (folder / base).write_bytes(z.read(member))
    return folder


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return resp.read()


def _year(title: str) -> int | None:
    m = re.search(r"\((\d{4})\)\s*$", title.strip())
    return int(m.group(1)) if m else None


def _clean_title(title: str) -> str:
    t = re.sub(r"\s*\(\d{4}\)\s*$", "", title.strip())
    # MovieLens writes "Matrix, The" and "Dark Knight, The": put the article back in front.
    m = re.match(r"^(.*), (The|A|An|Les|Le|La|Il|El|Die|Das|Der)$", t)
    return f"{m.group(2)} {m.group(1)}" if m else t


@dataclass
class MovieLens:
    """Ratings, movies, tags and links, with dense integer indices for users and items."""

    ratings: pd.DataFrame  # user, item, rating, timestamp (original MovieLens ids)
    movies: pd.DataFrame  # item, title, name, year, genres (list), indexed by item
    tags: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["user", "item", "tag", "timestamp"]))
    links: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["item", "imdb", "tmdb"]))
    name: str = ""

    @property
    def fingerprint(self) -> str:
        """Identifies the exact ratings used, so published numbers can be matched to data."""
        h = hashlib.sha256(pd.util.hash_pandas_object(self.ratings[["user", "item", "rating", "timestamp"]],
                                                      index=False).values.tobytes()).hexdigest()
        return h[:16]

    def summary(self) -> dict:
        r = self.ratings
        return {"name": self.name, "ratings": len(r), "users": int(r.user.nunique()), "items_rated": int(r.item.nunique()),
                "movies": len(self.movies), "tags": len(self.tags),
                "first": str(pd.to_datetime(r.timestamp.min(), unit="s").date()),
                "last": str(pd.to_datetime(r.timestamp.max(), unit="s").date()),
                "density": round(len(r) / (r.user.nunique() * r.item.nunique()), 5), "fingerprint": self.fingerprint}

    def title(self, item: int) -> str:
        row = self.movies.loc[item]
        return f"{row['name']} ({int(row['year'])})" if pd.notna(row["year"]) else row["name"]

    def search(self, text: str, limit: int = 10) -> list[int]:
        """Movie ids whose title matches ``text``: exact, then prefix, then substring, then fuzzy."""
        import difflib

        q = text.strip().lower()
        if not q:
            return []
        q_noyear = re.sub(r"\s*\(\d{4}\)\s*$", "", q)
        names = self.movies["name"].str.lower()
        popularity = self.ratings.groupby("item").size().reindex(self.movies.index).fillna(0)
        found: list[int] = []
        for mask in (names == q_noyear, names.str.startswith(q_noyear), names.str.contains(q_noyear, regex=False)):
            ids = self.movies.index[mask]
            found += [i for i in popularity.loc[ids].sort_values(ascending=False).index if i not in found]
            if len(found) >= limit:
                return found[:limit]
        close = difflib.get_close_matches(q_noyear, names.tolist(), n=limit, cutoff=0.75)
        for c in close:
            found += [i for i in self.movies.index[names == c] if i not in found]
        return found[:limit]


def load(folder: str | Path, name: str | None = None) -> MovieLens:
    folder = Path(folder)
    if (folder / "ratings.dat").exists():  # ml-1m layout
        ratings = pd.read_csv(folder / "ratings.dat", sep="::", engine="python", names=["user", "item", "rating", "timestamp"])
        movies = pd.read_csv(folder / "movies.dat", sep="::", engine="python", names=["item", "title", "genres"],
                             encoding="latin-1")
        tags = pd.DataFrame(columns=["user", "item", "tag", "timestamp"])
        links = pd.DataFrame(columns=["item", "imdb", "tmdb"])
    else:
        ratings = pd.read_csv(folder / "ratings.csv").rename(columns={"userId": "user", "movieId": "item"})
        movies = pd.read_csv(folder / "movies.csv").rename(columns={"movieId": "item"})
        tags = (pd.read_csv(folder / "tags.csv").rename(columns={"userId": "user", "movieId": "item"})
                if (folder / "tags.csv").exists() else pd.DataFrame(columns=["user", "item", "tag", "timestamp"]))
        links = (pd.read_csv(folder / "links.csv", dtype={"imdbId": str}).rename(
            columns={"movieId": "item", "imdbId": "imdb", "tmdbId": "tmdb"})
            if (folder / "links.csv").exists() else pd.DataFrame(columns=["item", "imdb", "tmdb"]))
    ratings = ratings[["user", "item", "rating", "timestamp"]].astype({"user": int, "item": int, "rating": float, "timestamp": int})
    movies["year"] = movies["title"].map(_year)
    movies["name"] = movies["title"].map(_clean_title)
    movies["genres"] = movies["genres"].fillna("").map(
        lambda g: [x for x in g.split("|") if x and x != "(no genres listed)"])
    movies = movies.set_index("item")
    tags = tags.dropna(subset=["tag"])
    return MovieLens(ratings, movies, tags, links.set_index("item") if "item" in links else links, name or folder.name)


def links_for(data: MovieLens, item: int) -> dict[str, str]:
    out = {"MovieLens": f"https://movielens.org/movies/{item}"}
    if item in data.links.index:
        row = data.links.loc[item]
        if isinstance(row.get("imdb"), str) and row["imdb"]:
            out["IMDb"] = f"https://www.imdb.com/title/tt{row['imdb']}/"
        if pd.notna(row.get("tmdb")):
            out["TMDB"] = f"https://www.themoviedb.org/movie/{int(row['tmdb'])}"
    return out


# -- training matrices ------------------------------------------------------------------------
@dataclass
class Interactions:
    """A ratings table turned into sparse matrices with dense indices.

    ``items`` covers the whole catalogue (every movie in movies.csv), so content-based
    models can recommend movies nobody has rated yet; collaborative models simply have
    no signal for them.
    """

    users: np.ndarray  # dense index -> MovieLens user id
    items: np.ndarray  # dense index -> MovieLens movie id
    R: sp.csr_matrix  # users x items, explicit ratings (0 = not rated)
    user_index: dict[int, int]
    item_index: dict[int, int]

    @classmethod
    def build(cls, ratings: pd.DataFrame, catalogue: pd.Index | np.ndarray) -> "Interactions":
        items = np.asarray(sorted(set(int(i) for i in catalogue) | set(ratings.item.unique())))
        users = np.asarray(sorted(ratings.user.unique()))
        ui = {int(u): k for k, u in enumerate(users)}
        ii = {int(i): k for k, i in enumerate(items)}
        rows = ratings.user.map(ui).to_numpy()
        cols = ratings.item.map(ii).to_numpy()
        R = sp.csr_matrix((ratings.rating.to_numpy(dtype=np.float64), (rows, cols)), shape=(len(users), len(items)))
        R.sum_duplicates()
        return cls(users, items, R, ui, ii)

    @property
    def X(self) -> sp.csr_matrix:
        """Binary interactions: 1 where the user rated the movie, whatever the rating."""
        X = self.R.copy()
        X.data[:] = 1.0
        return X

    @property
    def item_counts(self) -> np.ndarray:
        return np.diff(self.R.tocsc().indptr)

    def history(self, user_id: int) -> tuple[np.ndarray, np.ndarray]:
        """(item indices, ratings) a user rated in this table."""
        row = self.R.getrow(self.user_index[user_id])
        return row.indices.copy(), row.data.copy()
