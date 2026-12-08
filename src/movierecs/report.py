"""Write the evaluation as a Markdown report with two charts."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.transforms

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .models import LABELS, ORDER  # noqa: E402

# Categorical palette (validated for colour-blind separation), one fixed slot per model.
COLORS = dict(zip(ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]))
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def _style(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def chart_accuracy(result: dict, path: Path) -> None:
    """NDCG@10 per model with its 95% interval, best on top."""
    rows = sorted(result["results"], key=lambda r: r["ndcg"])
    k = result["config"]["k"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=150)
    for y, r in enumerate(rows):
        c = COLORS[r["model"]]
        ax.plot([r["ndcg_low"], r["ndcg_high"]], [y, y], color=c, linewidth=2, solid_capstyle="round")
        ax.scatter([r["ndcg"]], [y], s=70, color=c, edgecolor="white", linewidth=2, zorder=3)
        ax.text(r["ndcg_high"] + 0.003, y, f"{r['ndcg']:.3f}", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(range(len(rows)), [LABELS[r["model"]] for r in rows], fontsize=9, color=TEXT)
    ax.set_xlim(0, max(r["ndcg_high"] for r in rows) * 1.18)
    ax.set_xlabel(f"NDCG@{k} on held-out ratings (dot: mean over users, line: 95% bootstrap interval)",
                  fontsize=8.5, color=MUTED)
    _style(ax)
    ax.set_title("How well each model predicts the movies users liked next", fontsize=11, color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _place_labels(fig, ax, points: list[tuple[str, float, float]]) -> None:
    """Direct labels beside their dots, moved to another side when they would overlap."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # Dots that sit on top of each other share one label ("Hybrid and EASE").
    merged: list[list] = []
    for text, x, y in points:
        cx, cy = ax.transData.transform((x, y))
        for m in merged:
            mx, my = ax.transData.transform((m[1], m[2]))
            if abs(mx - cx) < 8 and abs(my - cy) < 8:
                m[0] += " and " + text
                break
        else:
            merged.append([text, x, y])
    points = [tuple(m) for m in merged]
    taken = []
    for x, y in [(px, py) for _, px, py in points]:
        cx, cy = ax.transData.transform((x, y))
        taken.append(matplotlib.transforms.Bbox.from_extents(cx - 5, cy - 5, cx + 5, cy + 5))
    candidates = [((8, 3), "left"), ((8, -11), "left"), ((-8, 3), "right"), ((-8, -11), "right"),
                  ((8, 13), "left"), ((8, -21), "left")]
    for text, x, y in sorted(points, key=lambda t: -t[2]):
        for (dx, dy), ha in candidates:
            t = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, color=TEXT, ha=ha)
            box = t.get_window_extent(renderer).padded(1)
            if not any(box.overlaps(b) for b in taken) and ax.bbox.contains(box.x0, box.y0) and ax.bbox.contains(box.x1, box.y1):
                taken.append(box)
                break
            t.remove()
        else:
            taken.append(ax.annotate(text, (x, y), xytext=(8, 3), textcoords="offset points", fontsize=8.5,
                                     color=TEXT).get_window_extent(renderer))


def chart_tradeoff(result: dict, path: Path) -> None:
    """Accuracy against novelty: the price of recommending less obvious movies."""
    rows = result["results"]
    k = result["config"]["k"]
    fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=150)
    for r in rows:
        ax.scatter([r["novelty"]], [r["ndcg"]], s=80, color=COLORS[r["model"]], edgecolor="white", linewidth=2, zorder=3)
    ax.set_xlim(0, max(r["novelty"] for r in rows) * 1.25)
    ax.set_ylim(0, max(r["ndcg"] for r in rows) * 1.2)
    _place_labels(fig, ax, [(LABELS[r["model"]], r["novelty"], r["ndcg"]) for r in rows])
    ax.set_xlabel("Novelty of recommendations (bits: higher means less well-known movies)", fontsize=8.5, color=MUTED)
    ax.set_ylabel(f"NDCG@{k}", fontsize=8.5, color=MUTED)
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_title("Accuracy versus novelty", fontsize=11, color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def markdown(result: dict) -> str:
    d, s, cfg = result["dataset"], result["split"], result["config"]
    k = cfg["k"]
    rows = sorted(result["results"], key=lambda r: -r["ndcg"])
    pop = next(r for r in rows if r["model"] == "popularity")
    out = [f"# Evaluation on {d['name']}", ""]
    out.append(f"{d['ratings']:,} ratings from {d['users']:,} users on {d['items_rated']:,} movies, "
               f"{d['first']} to {d['last']} (data fingerprint `{d['fingerprint']}`). "
               f"Each user's latest {cfg['test_frac']:.0%} of ratings were held out ({s['test_ratings']:,} ratings); "
               f"a recommendation counts as a hit if the user rated it {cfg['liked']:g} stars or more. "
               f"{s['eval_users']:,} users had at least one such movie and are scored. "
               f"Hyperparameters were chosen on a validation split of the training data only.")
    out += ["", "![NDCG by model](ndcg.png)", ""]
    out.append(f"| Model | NDCG@{k} | 95% interval | Hit@{k} | Recall@{k} | Precision@{k} | MRR | vs popularity | vs EASE |")
    out.append("|---|---:|---|---:|---:|---:|---:|---|---|")

    def diff(r, key, same):
        if r["model"] == same:
            return "reference"
        return f"{r[key]:+.3f} ({r[key + '_low']:+.3f} to {r[key + '_high']:+.3f})"

    for r in rows:
        out.append(f"| {r['label']} | **{r['ndcg']:.3f}** | {r['ndcg_low']:.3f} to {r['ndcg_high']:.3f} | {r['hit']:.3f} | "
                   f"{r['recall']:.3f} | {r['precision']:.3f} | {r['mrr']:.3f} | {diff(r, 'ndcg_vs_pop', 'popularity')} | "
                   f"{diff(r, 'ndcg_vs_ease', 'ease')} |")
    out += ["", "The difference columns are paired over the same users (mean difference in NDCG and its 95% "
            "bootstrap interval); an interval that includes zero means the two models cannot be told apart on this data."]
    out += ["", "Beyond accuracy:", "", "![Accuracy versus novelty](tradeoff.png)", ""]
    out.append("| Model | Catalogue coverage | Novelty (bits) | Genre diversity | Mean ratings of a recommended movie | "
               f"Rarely rated liked movies found (of {s['rare_liked_test_items']:,}) |")
    out.append("|---|---:|---:|---:|---:|---:|")
    for r in rows:
        out.append(f"| {r['label']} | {r['coverage']:.1%} | {r['novelty']:.2f} | {r['diversity']:.2f} | "
                   f"{r['mean_popularity']:.0f} | {r['rare_recall']:.2%} |")
    out += ["", f"NDCG@{k} by how many ratings the user had in training:", ""]
    segs = result["segments"]
    labels = list(dict.fromkeys(x["segment"] for x in segs))
    out.append("| Model | " + " | ".join(f"{l} ({next(x['users'] for x in segs if x['segment'] == l)} users)" for l in labels) + " |")
    out.append("|---|" + "---:|" * len(labels))
    for r in rows:
        vals = {x["segment"]: x["ndcg"] for x in segs if x["model"] == r["model"]}
        out.append(f"| {r['label']} | " + " | ".join(f"{vals.get(l, float('nan')):.3f}" for l in labels) + " |")
    if result.get("discovery"):
        out += ["", "Discovery: re-ranking EASE away from blockbusters (`score - delta x popularity`, both standardised):", "",
                f"| delta | NDCG@{k} | Hit@{k} | Novelty (bits) | Coverage | Mean ratings of a recommended movie |",
                "|---:|---:|---:|---:|---:|---:|"]
        for x in result["discovery"]:
            out.append(f"| {x['delta']:g} | {x['ndcg']:.3f} | {x['hit']:.3f} | {x['novelty']:.2f} | {x['coverage']:.1%} | "
                       f"{x['mean_popularity']:.0f} |")
    out += ["", "Chosen settings: " + "; ".join(f"{m} {p}" for m, p in result["params"].items() if p) + ".", "",
            f"Popularity scores {pop['ndcg']:.3f}: any model below that is worse than recommending the same "
            f"best-sellers to everyone. Runtime {result['seconds']:.0f} s.", ""]
    return "\n".join(out)


def write(result: dict, folder: str | Path) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    chart_accuracy(result, folder / "ndcg.png")
    chart_tradeoff(result, folder / "tradeoff.png")
    (folder / "README.md").write_text(markdown(result), encoding="utf-8")
    return folder / "README.md"
