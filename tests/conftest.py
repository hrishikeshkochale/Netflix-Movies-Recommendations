import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from movierecs.data import Interactions, MovieLens, load

SAMPLE = Path(__file__).parent / "data" / "ml-latest-small"


@pytest.fixture(autouse=True)
def isolated_data_home(monkeypatch, tmp_path):
    """Point the data folder at a copy of the bundled sample: tests never download."""
    home = tmp_path / "movierecs"
    shutil.copytree(SAMPLE, home / "ml-latest-small", ignore=shutil.ignore_patterns("README.md"))
    monkeypatch.setenv("MOVIERECS_DATA", str(home))
    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    return home


@pytest.fixture(scope="session")
def sample() -> MovieLens:
    return load(SAMPLE, "ml-latest-small")


def planted(n_users: int = 40, seed: int = 0) -> tuple[MovieLens, Interactions]:
    """Two kinds of users and two kinds of movies.

    Movies 1-20 are comedies, 21-40 horror; movie 41 is a comedy nobody has rated and
    movie 42 a horror nobody has rated. Even users watch mostly comedies, odd users
    mostly horror (with a little noise), so any sensible model should keep them apart.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(1, n_users + 1):
        own = range(1, 21) if u % 2 == 0 else range(21, 41)
        other = range(21, 41) if u % 2 == 0 else range(1, 21)
        picks = list(rng.choice(list(own), size=10, replace=False)) + list(rng.choice(list(other), size=1))
        for t, m in enumerate(picks):
            rows.append((u, int(m), 4.5 if m in own else 2.0, 1_000_000 + t))
    ratings = pd.DataFrame(rows, columns=["user", "item", "rating", "timestamp"])
    movies = pd.DataFrame({
        "item": range(1, 43),
        "title": [f"Movie {i} (2000)" for i in range(1, 43)],
        "name": [f"Movie {i}" for i in range(1, 43)],
        "year": [2000] * 42,
        "genres": [["Comedy"] if i <= 20 or i == 41 else ["Horror"] for i in range(1, 43)],
    }).set_index("item")
    data = MovieLens(ratings, movies, name="planted")
    return data, Interactions.build(ratings, movies.index)


@pytest.fixture
def toy():
    return planted()
