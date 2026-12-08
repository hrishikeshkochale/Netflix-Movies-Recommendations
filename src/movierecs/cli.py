"""Command line: ``movierecs <command>``; run ``movierecs -h`` for the list."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__, models
from .data import DATASETS, data_home, download, load


def _engine(args):
    from .engine import Engine

    return Engine.open(args.dataset, names=(args.model,) if args.model != "hybrid" else ("ease", "content", "hybrid"),
                       source=args.source)


def _print_picks(picks) -> None:
    for n, p in enumerate(picks, 1):
        print(f"{n:2d}. {p.title}  [{', '.join(p.genres[:3])}]")
        if p.because:
            why = "; ".join(f"{b['title']} {b['share']:.0%}" + (f" ({b['reason']})" if b["reason"] else "") for b in p.because)
            print(f"      because you liked: {why}")


def cmd_download(args) -> int:
    print(f"Saved to {download(args.dataset, source=args.source)}")
    return 0


def cmd_evaluate(args) -> int:
    from . import evaluate, report

    folder = data_home() / args.dataset
    if not ((folder / "ratings.csv").exists() or (folder / "ratings.dat").exists()):
        folder = download(args.dataset, source=args.source)
    data = load(folder, args.dataset)
    result = evaluate.evaluate(data, evaluate.Config(k=args.k, tune=not args.no_tune))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    evaluate.save(result, out / "results.json")
    print(f"Wrote {report.write(result, out)}")
    for r in sorted(result["results"], key=lambda r: -r["ndcg"]):
        print(f"  {r['label']:<28} ndcg@{args.k} {r['ndcg']:.4f}  ({r['ndcg_low']:.4f} to {r['ndcg_high']:.4f})")
    return 0


def cmd_recommend(args) -> int:
    eng = _engine(args)
    ids = [eng.find(t) for t in args.like]
    print("You like: " + ", ".join(eng.data.title(i) for i in ids))
    _print_picks(eng.for_likes(ids, args.model, args.k))
    return 0


def cmd_user(args) -> int:
    eng = _engine(args)
    print(f"User {args.user} rated highly: " + ", ".join(eng.user_history(args.user, 5).Movie))
    _print_picks(eng.for_user(args.user, args.model, args.k))
    return 0


def cmd_similar(args) -> int:
    eng = _engine(args)
    mid = eng.find(args.title)
    print(f"Similar to {eng.data.title(mid)} ({models.LABELS[args.model]}):")
    _print_picks(eng.similar(mid, args.model, args.k))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="movierecs", description="Movie recommendations, measured and explained.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dataset", choices=DATASETS, default="ml-latest-small")
    common.add_argument("--source", choices=["grouplens", "lenskit"], default="grouplens",
                        help="lenskit: the 2016 snapshot of ml-latest-small used for the published results")
    model_opt = argparse.ArgumentParser(add_help=False)
    model_opt.add_argument("--model", choices=models.ORDER, default="ease")
    model_opt.add_argument("-k", type=int, default=10)
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("download", parents=[common], help="download a MovieLens release")
    sp.set_defaults(func=cmd_download)
    sp = sub.add_parser("evaluate", parents=[common], help="tune and evaluate every model, write a report")
    sp.add_argument("--out", default="reports")
    sp.add_argument("-k", type=int, default=10)
    sp.add_argument("--no-tune", action="store_true", help="use the default settings instead of tuning")
    sp.set_defaults(func=cmd_evaluate)
    sp = sub.add_parser("recommend", parents=[common, model_opt], help="recommendations for movies you like")
    sp.add_argument("--like", action="append", required=True, help="a movie you like (repeat)")
    sp.set_defaults(func=cmd_recommend)
    sp = sub.add_parser("user", parents=[common, model_opt], help="recommendations for a MovieLens user")
    sp.add_argument("user", type=int)
    sp.set_defaults(func=cmd_user)
    sp = sub.add_parser("similar", parents=[common, model_opt], help="movies similar to one movie")
    sp.add_argument("title")
    sp.set_defaults(func=cmd_similar)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (LookupError, ValueError, OSError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
