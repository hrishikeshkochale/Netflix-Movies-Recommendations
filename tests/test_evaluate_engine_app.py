import json
from pathlib import Path

import pytest

from movierecs import cli, evaluate, report
from movierecs.engine import Engine

APP = Path(__file__).resolve().parents[1] / "src" / "movierecs" / "app.py"


@pytest.fixture(scope="module")
def result(sample_module):
    return evaluate.evaluate(sample_module, evaluate.Config(tune=False, n_boot=100), log=lambda *a: None)


@pytest.fixture(scope="module")
def sample_module():
    from conftest import SAMPLE
    from movierecs.data import load

    return load(SAMPLE, "ml-latest-small")


def test_evaluation_report_has_every_model_and_sane_numbers(result):
    names = [r["model"] for r in result["results"]]
    assert names == ["popularity", "content", "itemknn", "als", "ease", "hybrid"]
    for r in result["results"]:
        assert 0 <= r["ndcg_low"] <= r["ndcg"] <= r["ndcg_high"] <= 1
        assert 0 < r["coverage"] <= 1
    by = {r["model"]: r for r in result["results"]}
    assert by["popularity"]["novelty"] < by["content"]["novelty"]  # blockbusters are the least novel
    assert [d["delta"] for d in result["discovery"]] == evaluate.DISCOVERY
    assert result["split"]["eval_users"] > 50


def test_tuning_only_sees_training_data(sample_module, monkeypatch):
    monkeypatch.setattr(evaluate, "GRID", {"content": {"min_tag_movies": [1]}, "itemknn": {"k": [20, 50]},
                                           "als": {"factors": [8], "alpha": [1.0]}, "ease": {"lam": [50.0, 500.0]},
                                           "hybrid": {"beta": [1.0], "gamma": [0.5]}})
    seen = []
    real_run = evaluate.run

    def spy(train_df, test_df, *a, **k):
        seen.append(test_df.timestamp.max())
        return real_run(train_df, test_df, *a, **k)

    monkeypatch.setattr(evaluate, "run", spy)
    train, test = evaluate.temporal_split(sample_module.ratings)
    params, trace = evaluate.tune(train, sample_module, evaluate.Config(n_boot=50), log=lambda *a: None)
    assert set(params) == {"content", "itemknn", "als", "ease", "hybrid"}
    assert len(trace["itemknn"]) == 2 and len(trace["ease"]) == 2
    # Every tuning run was scored on validation ratings, which all come from the training part.
    assert set(seen) and all(ts in set(train.timestamp) for ts in seen)


def test_report_writes_markdown_and_charts(result, tmp_path):
    md = report.write(result, tmp_path)
    text = md.read_text()
    assert "| Model | NDCG@10" in text and "Discovery" in text
    assert (tmp_path / "ndcg.png").stat().st_size > 10_000 and (tmp_path / "tradeoff.png").exists()
    assert "\u2013" not in text and "\u2014" not in text


def test_engine_for_a_new_user():
    eng = Engine.open()
    ids = [eng.find("The Dark Knight"), eng.find("Inception")]
    picks = eng.for_likes(ids, "ease", 5)
    assert len(picks) == 5 and not {p.movie for p in picks} & set(ids)
    assert all(p.because for p in picks) and all(b["title"] in ("The Dark Knight (2008)", "Inception (2010)")
                                                 for p in picks for b in p.because)
    assert picks[0].links["MovieLens"].startswith("https://movielens.org/movies/")
    bold = eng.for_likes(ids, "ease", 5, discovery=1.0)
    assert sum(p.ratings for p in bold) < sum(p.ratings for p in picks)
    with pytest.raises(LookupError):
        eng.find("zzzzqqqq")


def test_cli_commands(capsys, tmp_path):
    assert cli.main(["recommend", "--like", "Toy Story", "--like", "Finding Nemo", "--model", "itemknn", "-k", "3"]) == 0
    out = capsys.readouterr().out
    assert "You like: Toy Story (1995), Finding Nemo (2003)" in out and " 3. " in out
    assert cli.main(["similar", "The Matrix", "--model", "content", "-k", "3"]) == 0
    assert "Similar to The Matrix (1999)" in capsys.readouterr().out
    assert cli.main(["recommend", "--like", "zzzzqqqq"]) == 1
    assert cli.main(["evaluate", "--no-tune", "--out", str(tmp_path / "rep")]) == 0
    assert json.loads((tmp_path / "rep" / "results.json").read_text())["dataset"]["users"] == 90


def test_streamlit_app_runs():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP), default_timeout=300)
    at.run()
    assert not at.exception
    assert "measured and explained" in at.title[0].value
    text = " ".join(m.value for m in at.markdown)
    assert "Because you liked" in " ".join(c.value for c in at.caption) or "**1." in text
