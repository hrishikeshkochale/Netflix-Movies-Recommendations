"""Streamlit app: ``streamlit run src/movierecs/app.py``."""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

import pandas as pd
import streamlit as st

from movierecs import __version__
from movierecs.data import DATASETS, data_home, download, load
from movierecs.engine import Engine
from movierecs.models import LABELS, ORDER

REPORTS = Path(__file__).resolve().parents[2] / "reports"
STARTERS = ["The Dark Knight", "Inception", "The Matrix"]


@st.cache_resource(show_spinner=False)
def get_engine(dataset: str) -> Engine:
    folder = data_home() / dataset
    if not ((folder / "ratings.csv").exists() or (folder / "ratings.dat").exists()):
        folder = download(dataset)
    return Engine(load(folder, dataset))


@st.cache_data(show_spinner=False)
def poster(tmdb_id: int | None) -> str | None:
    """Poster URL from TMDB when TMDB_API_KEY is set; otherwise none."""
    key = os.environ.get("TMDB_API_KEY")
    if not key or tmdb_id is None:
        return None
    try:
        with urllib.request.urlopen(f"https://api.themoviedb.org/3/movie/{tmdb_id}?api_key={key}", timeout=10) as r:
            path = json.loads(r.read()).get("poster_path")
        return f"https://image.tmdb.org/t/p/w185{path}" if path else None
    except (OSError, ValueError):
        return None


def show_picks(eng: Engine, picks, show_because: bool = True) -> None:
    for n, p in enumerate(picks, 1):
        cols = st.columns([1, 10]) if os.environ.get("TMDB_API_KEY") else [None, st.container()]
        tmdb = eng.data.links.loc[p.movie, "tmdb"] if p.movie in eng.data.links.index else None
        url = poster(int(tmdb)) if cols[0] is not None and tmdb is not None and pd.notna(tmdb) else None
        if cols[0] is not None and url:
            cols[0].image(url, width=70)
        body = cols[1]
        stats = f" · {p.mean_rating:.1f}★ from {p.ratings:,} ratings" if p.mean_rating else " · no ratings yet"
        links = " · ".join(f"[{k}]({v})" for k, v in p.links.items())
        body.markdown(f"**{n}. {p.title}**  \n{', '.join(p.genres)}{stats} · {links}")
        if show_because and p.because:
            body.caption("Because you liked " + "; ".join(
                f"{b['title']} ({b['share']:.0%}{', ' + b['reason'] if b['reason'] else ''})" for b in p.because))


def tab_taste(eng: Engine) -> None:
    titles = eng.titles
    defaults = [eng.data.title(eng.find(t)) for t in STARTERS]
    chosen = st.multiselect("Movies you like (type to search)", titles, defaults)
    c1, c2, c3 = st.columns([2, 2, 1])
    model = c1.selectbox("Recommender", ORDER, index=ORDER.index("ease"), format_func=lambda m: LABELS[m])
    delta = c2.slider("Discovery: less obvious picks", 0.0, 2.0, 0.0, 0.25,
                      help="Re-ranks away from blockbusters. The evaluation shows 0.5 costs no accuracy here.")
    k = c3.number_input("How many", 5, 30, 10)
    if not chosen:
        st.info("Pick at least one movie.")
        return
    ids = [eng.by_title[t] for t in chosen]
    show_picks(eng, eng.for_likes(ids, model, int(k), discovery=delta))


def tab_compare(eng: Engine) -> None:
    titles = eng.titles
    defaults = [eng.data.title(eng.find(t)) for t in STARTERS]
    chosen = st.multiselect("Movies you like", titles, defaults, key="compare_pick")
    if not chosen:
        return
    ids = [eng.by_title[t] for t in chosen]
    lists = {m: [p.title for p in eng.for_likes(ids, m, 10)] for m in ORDER}
    st.dataframe(pd.DataFrame({LABELS[m]: v + [""] * (10 - len(v)) for m, v in lists.items()},
                              index=range(1, 11)), width="stretch")
    st.caption("The collaborative models agree on the well-known picks; content-based picks share genres and tags "
               "but ignore what people actually watch together.")


def tab_similar(eng: Engine) -> None:
    title = st.selectbox("A movie", eng.titles, index=eng.titles.index(eng.data.title(eng.find("The Dark Knight"))))
    mid = eng.by_title[title]
    cols = st.columns(4)
    for col, m in zip(cols, ("ease", "itemknn", "als", "content")):
        col.markdown(f"**{LABELS[m]}**")
        for n, p in enumerate(eng.similar(mid, m, 10), 1):
            col.write(f"{n}. {p.title}")


def tab_user(eng: Engine) -> None:
    users = sorted(int(u) for u in eng.train.users)
    user = st.selectbox("MovieLens user", users, index=0)
    model = st.selectbox("Recommender", ORDER, index=ORDER.index("ease"), format_func=lambda m: LABELS[m], key="user_model")
    c1, c2 = st.columns(2)
    c1.markdown("**Rated highest**")
    c1.dataframe(eng.user_history(user, 15), hide_index=True)
    c2.markdown("**Recommended next**")
    with c2:
        show_picks(eng, eng.for_user(user, model, 10))


def tab_evaluation() -> None:
    path = REPORTS / "results.json"
    if not path.exists():
        st.info("Run `movierecs evaluate` to produce the evaluation report.")
        return
    r = json.loads(path.read_text())
    d = r["dataset"]
    st.write(f"{d['ratings']:,} ratings from {d['users']} users. Each user's latest 20% of ratings held out; a hit is a "
             f"held-out movie they rated 4 stars or more. {r['split']['eval_users']} users scored, hyperparameters tuned "
             "on validation data only.")
    table = pd.DataFrame(r["results"]).sort_values("ndcg", ascending=False)
    st.dataframe(table[["label", "ndcg", "ndcg_low", "ndcg_high", "hit", "recall", "coverage", "novelty"]].rename(columns={
        "label": "Model", "ndcg": "NDCG@10", "ndcg_low": "95% low", "ndcg_high": "95% high", "hit": "Hit@10",
        "recall": "Recall@10", "coverage": "Coverage", "novelty": "Novelty"}).round(3), hide_index=True)
    for img in ("ndcg.png", "tradeoff.png"):
        if (REPORTS / img).exists():
            st.image(str(REPORTS / img))
    if r.get("discovery"):
        st.markdown("**Discovery trade-off (EASE)**")
        st.dataframe(pd.DataFrame(r["discovery"])[["delta", "ndcg", "novelty", "coverage", "mean_popularity"]].round(3),
                     hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Movie recommendations", page_icon="🎬", layout="wide")
    st.title("Movie recommendations, measured and explained")
    dataset = st.sidebar.selectbox("Dataset", DATASETS, index=0)
    st.sidebar.caption("Data: MovieLens by GroupLens Research, for non-commercial research and education. "
                       f"movierecs v{__version__}")
    with st.spinner("Training six recommenders on MovieLens (about 30 seconds, only once)"):
        eng = get_engine(dataset)
    tabs = st.tabs(["Your taste", "Compare models", "Similar movies", "A MovieLens user", "Evaluation"])
    with tabs[0]:
        tab_taste(eng)
    with tabs[1]:
        tab_compare(eng)
    with tabs[2]:
        tab_similar(eng)
    with tabs[3]:
        tab_user(eng)
    with tabs[4]:
        tab_evaluation()


if __name__ == "__main__":
    main()
