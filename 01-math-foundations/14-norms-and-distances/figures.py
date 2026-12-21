"""Rebuild the lesson illustrations from the same data as the console demos."""

import math
import os
from pathlib import Path

from distances import distance, norm, top_k
from main import ARCHIVE, QUERY, measures, penalties
from minhash import study

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
INK, MUTED, GRID = "#142D42", "#496275", "#DEEAEE"
TEAL, BLUE, AMBER = "#00766C", "#3259B2", "#BB4B14"


def axes_style(ax):
    ax.set_axisbelow(True)
    ax.grid(color=GRID, linewidth=0.7)
    ax.tick_params(length=0, pad=6, colors=MUTED)
    for spine in ax.spines.values():
        spine.set_visible(False)


def contour(ax, center, radius, magnitude, color, *, dashed=False):
    """Move along each ray until the norm equals the requested radius."""
    xs, ys = [], []
    for step in range(361):
        angle = math.radians(step)
        ray = math.cos(angle), math.sin(angle)
        scale = radius / magnitude(ray)
        xs.append(center[0] + scale * ray[0])
        ys.append(center[1] + scale * ray[1])
    if not dashed:
        ax.fill(xs, ys, color=color, alpha=0.07)
    ax.plot(xs, ys, color=color, lw=2, linestyle="--" if dashed else "-")


def neighbors(plt):
    fig, axes = plt.subplots(2, 2, figsize=(9, 9))
    fig.subplots_adjust(
        left=0.08, right=0.96, top=0.862, bottom=0.09, hspace=0.36, wspace=0.22
    )
    fig.text(0.06, 0.955, "Which incident is closest?", fontsize=19, weight="bold")
    fig.text(
        0.06,
        0.914,
        "Each boundary expands from Q until it reaches the first record. C and F lie outside this zoom.",
        color=MUTED,
    )
    scoring = measures()
    for ax, title, key in zip(
        axes.flat,
        ("Manhattan", "Euclidean", "Maximum", "Mahalanobis"),
        ("L1", "L2", "Linf", "Mahalanobis"),
        strict=True,
    ):
        axes_style(ax)
        score, _ = scoring[key]
        winner, radius = top_k(QUERY, ARCHIVE, score, 1)[0]
        ax.set_title(
            f"{title}   /   {winner} at {radius:.3f}",
            loc="left",
            pad=10,
            weight="bold",
            fontsize=12,
        )
        contour(ax, QUERY, radius, lambda v: score(v, (0.0, 0.0)), TEAL)
        ax.scatter(*QUERY, marker="s", s=48, color=INK, zorder=4)
        ax.annotate(
            "Q", QUERY, xytext=(-16, 6), textcoords="offset points", weight="bold"
        )
        for name in "ABDE":
            xy = ARCHIVE[name]
            selected = winner == name
            shade = TEAL if selected else MUTED
            ax.scatter(
                *xy,
                s=84 if selected else 34,
                marker="D" if selected else "o",
                color=shade,
                edgecolor="white",
                zorder=4,
            )
            ax.annotate(
                name,
                xy,
                xytext=(9, 3),
                textcoords="offset points",
                weight="bold",
                color=shade,
            )
        ax.set(
            xlim=(18, 43),
            ylim=(28, 52),
            xticks=range(20, 43, 5),
            yticks=range(30, 52, 5),
            aspect="equal",
        )
    for ax in axes[:, 0]:
        ax.set_ylabel("Timeouts")
    for ax in axes[1, :]:
        ax.set_xlabel("Retries")
    fig.savefig(OUT / "neighbors.png")
    plt.close(fig)


def regularization(plt):
    z = (3.0, 0.5)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.65))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.79, bottom=0.14, wspace=0.16)
    fig.text(
        0.055,
        0.93,
        "What happens to the small coefficient?",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.055,
        0.86,
        "The dashed circle holds the fit error constant. The teal curve holds the penalty constant.",
        color=MUTED,
    )
    for ax, w, p, title in zip(
        axes,
        penalties(z, 1.0),
        (1, 2),
        ("L1 penalty", "Squared L2 penalty"),
        strict=True,
    ):
        axes_style(ax)
        ax.set_title(
            f"{title}   /   w = ({w[0]:g}, {w[1]:g})",
            loc="left",
            weight="bold",
            fontsize=12,
            pad=12,
        )
        ax.axhline(0, color=MUTED, lw=0.9)
        ax.axvline(0, color=MUTED, lw=0.9)
        contour(ax, (0.0, 0.0), norm(w, p), lambda v: norm(v, p), TEAL)
        contour(ax, z, distance(z, w), norm, BLUE, dashed=True)
        ax.scatter(*z, marker="s", s=44, color=BLUE, zorder=4)
        ax.annotate(
            "z", z, xytext=(8, 5), textcoords="offset points", color=BLUE, weight="bold"
        )
        ax.scatter(*w, color=TEAL, s=76, zorder=5)
        ax.annotate(
            "w",
            w,
            xytext=(13, 8),
            textcoords="offset points",
            color=TEAL,
            weight="bold",
        )
        ax.set(
            xlim=(-2.35, 4.8),
            ylim=(-2.35, 2.45),
            aspect="equal",
            xlabel="First coefficient",
        )
    axes[0].set_ylabel("Second coefficient")
    fig.savefig(OUT / "regularization.png", bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def minhash_error(plt):
    trials = study()
    sizes = [t.count for t in trials]
    fig, ax = plt.subplots(figsize=(9.2, 4.9))
    fig.subplots_adjust(left=0.12, right=0.96, top=0.75, bottom=0.16)
    fig.text(
        0.06, 0.905, "MinHash error across 4,950 tag pairs", fontsize=18, weight="bold"
    )
    fig.text(
        0.06,
        0.835,
        "All runs use prefixes of one sequence of random permutations. Lower error is better.",
        color=MUTED,
    )
    axes_style(ax)
    curve = range(min(sizes), max(sizes) + 1)
    ax.plot(
        curve,
        [trials[0].predicted_rmse * math.sqrt(sizes[0] / k) for k in curve],
        color=AMBER,
        linestyle="--",
        lw=2,
        label="Root of expected MSE",
    )
    for attr, color, mark, offset in (("rmse", BLUE, "o", 9), ("mae", TEAL, "s", -18)):
        scores = [getattr(t, attr) for t in trials]
        ax.plot(sizes, scores, marker=mark, color=color, lw=2, label=attr.upper())
        for k, score in zip(sizes, scores, strict=True):
            ax.annotate(
                f"{score:.4f}",
                (k, score),
                xytext=(0, 18 if k == sizes[0] and attr == "rmse" else offset),
                textcoords="offset points",
                ha="center",
                color=color,
                weight="bold",
            )
    ax.set(
        xlim=(40, 210),
        ylim=(0, 0.052),
        xticks=sizes,
        xlabel="Shared permutations",
        ylabel="Jaccard similarity error",
    )
    ax.legend(frameon=False, loc="upper right", ncol=3)
    fig.savefig(OUT / "minhash-error.png")
    plt.close(fig)


def main() -> None:
    os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache" / "matplotlib")
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "savefig.dpi": 140,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "font.size": 10,
        }
    )
    OUT.mkdir(exist_ok=True)
    for plot in (neighbors, regularization, minhash_error):
        plot(plt)


if __name__ == "__main__":
    main()
