"""Reproduce the scientific figures and retain all fixed-score token sequences."""

import math
import os
from pathlib import Path

from decoding import WORDS
from experiments import SCALES, convergence, direct_draws, walk
from main import sequences, strategies
from sampling import beta_density

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
INK, MUTED, GRID = "#142D42", "#456175", "#D9E5EC"
BLUE, TEAL, ORANGE = "#315BB5", "#007568", "#AE4511"


def clean(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.tick_params(length=0, pad=5, colors=MUTED)
    for spine in ax.spines.values():
        spine.set_visible(False)


def title(fig, headline: str, subtitle: str):
    fig.text(0.067, 0.924, headline, fontsize=17, weight="bold")
    fig.text(0.067, 0.855, subtitle, color=MUTED, fontsize=10)


def densities(plt):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.25))
    fig.subplots_adjust(left=0.087, right=0.96, top=0.71, bottom=0.16, wspace=0.24)
    title(
        fig,
        "Two routes from uniform draws to a target density",
        "Each histogram uses 10,000 draws. The orange line gives the theoretical density. The Cauchy view is cropped.",
    )
    cauchy, beta = direct_draws()
    for ax, data, lo, hi, label, f in (
        (
            axes[0],
            cauchy,
            -10.0,
            10.0,
            "Cauchy   /   inverse CDF",
            lambda x: 1 / (math.pi * (1 + x * x)),
        ),
        (axes[1], beta.samples, 0.0, 1.0, "Beta(2, 5)   /   rejection", beta_density),
    ):
        clean(ax)
        bins = 64
        width = (hi - lo) / bins
        weights = [1 / (len(data) * width)] * len(data)
        ax.hist(
            data,
            bins=bins,
            range=(lo, hi),
            weights=weights,
            color=BLUE,
            alpha=0.78,
            rwidth=0.94,
        )
        xs = [lo + (hi - lo) * i / 500 for i in range(501)]
        ax.plot(xs, [f(x) for x in xs], color=ORANGE, lw=2.2)
        ax.set(xlim=(lo, hi), xlabel="Draw value")
        ax.set_title(label, loc="left", pad=12, weight="bold", fontsize=12)
    axes[0].set_ylabel("Probability density")
    axes[0].text(
        0.03,
        0.91,
        f"{sum(abs(x)>10 for x in cauchy)/len(cauchy):.2%} outside\nthis view",
        transform=axes[0].transAxes,
        color=MUTED,
        va="top",
    )
    fig.savefig(OUT / "densities.png")
    plt.close(fig)


def errors(plt):
    fig, ax = plt.subplots(figsize=(9.2, 4.9))
    fig.subplots_adjust(left=0.12, right=0.96, top=0.765, bottom=0.19)
    title(
        fig,
        "Monte Carlo error across 32 runs",
        "The integral of sin(x) from 0 to π is 2. Both axes use logarithmic scales.",
    )
    clean(ax)
    data = convergence()
    sizes, _, observed, theory = zip(*data, strict=True)
    ax.loglog(
        sizes, observed, color=BLUE, lw=2.2, marker="o", ms=7, label="Observed RMSE"
    )
    ax.loglog(
        sizes, theory, color=ORANGE, lw=1.9, linestyle="--", label="Theoretical RMSE"
    )
    for i, (x, y) in enumerate(zip(sizes, observed, strict=True)):
        ax.annotate(
            f"{y:.5f}",
            (x, y),
            textcoords="offset points",
            xytext=(0, 10 if i == 0 else -18),
            ha="center",
            weight="bold",
            color=BLUE,
        )
    ax.set(
        xlabel="Draws per estimate",
        ylabel="Root mean squared error",
        xlim=(650, 150000),
        ylim=(0.00165, 0.057),
    )
    ax.set_xticks(sizes, [f"{n:,}" for n in sizes])
    ax.set_yticks(
        [0.002, 0.005, 0.01, 0.02, 0.05], ["0.002", "0.005", "0.01", "0.02", "0.05"]
    )
    ax.minorticks_off()
    ax.legend(loc="upper right", frameon=False)
    fig.savefig(OUT / "integration-error.png")
    plt.close(fig)


def mixing(plt):
    import numpy as np

    fig, axes = plt.subplots(
        2, 3, figsize=(11.4, 7.1), gridspec_kw={"height_ratios": (1.8, 1)}
    )
    fig.subplots_adjust(
        left=0.075, right=0.966, top=0.764, bottom=0.135, wspace=0.2, hspace=0.48
    )
    title(
        fig,
        "A chain can accept almost every proposal and still miss a region",
        "Blue dots show retained states. Orange traces the first 200 retained steps. The dashed diagonal separates two equal-mass regions.",
    )
    xx, yy = np.meshgrid(np.linspace(-2, 9, 250), np.linspace(-2, 9, 250))
    logp = -0.5 * (xx**2 * yy**2 + xx**2 + yy**2 - 8 * xx - 8 * yy)
    for col, scale in enumerate(SCALES):
        top, trace = axes[:, col]
        chain = walk(scale)
        x, y = np.asarray(chain.states).T
        clean(top)
        clean(trace)
        top.contour(
            xx,
            yy,
            logp,
            levels=[3.0, 5.0, 6.5, 7.8],
            colors=MUTED,
            alpha=0.5,
            linewidths=0.8,
        )
        top.plot([-2, 9], [-2, 9], color=MUTED, ls="--", lw=1)
        top.scatter(x, y, s=3, color=BLUE, alpha=0.16, lw=0)
        top.plot(x[:200], y[:200], lw=0.92, color=ORANGE, alpha=0.9)
        top.set(
            xlim=(-2, 9),
            ylim=(-2, 9),
            xlabel="State x",
            aspect="equal",
            xticks=range(0, 9, 2),
            yticks=range(0, 9, 2),
        )
        top.set_title(
            f"Step SD {scale:g}   /   {chain.rate:.1%} accepted",
            loc="center",
            fontsize=11,
            weight="bold",
            pad=10,
        )
        trace.plot(x - y, color=TEAL, lw=0.5, alpha=0.85)
        trace.axhline(0, color=MUTED, linestyle="--", lw=1)
        trace.set(xlim=(0, len(x)), ylim=(-9, 9), yticks=[-8, -4, 0, 4, 8])
        trace.set_xticks([0, 6000, 12000], ["0", "6k", "12k"])
        trace.set_title(
            f"Share above zero   {np.mean(x>y):.2%}",
            fontsize=10,
            color=TEAL,
            weight="bold",
            pad=8,
        )
    axes[0, 0].set_ylabel("State y")
    axes[1, 0].set_ylabel("Difference x − y")
    fig.text(0.5, 0.034, "Retained step after warmup", ha="center", color=MUTED)
    fig.savefig(OUT / "chain-mixing.png")
    plt.close(fig)


def save_sequences() -> None:
    lines = ["Fixed logits | five runs of 20 tokens per policy | seeds 100 through 104"]
    for label, probs in strategies().items():
        lines.extend(["", label])
        for i, ids in enumerate(sequences(probs), start=1):
            lines.append(f"Run {i} | " + " ".join(WORDS[j] for j in ids))
    (OUT / "token-sequences.txt").write_text("\n".join(lines) + "\n", encoding="utf8")


def main() -> None:
    os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache" / "matplotlib")
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "savefig.dpi": 130,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "font.size": 10,
        }
    )
    OUT.mkdir(exist_ok=True)
    densities(plt)
    errors(plt)
    mixing(plt)
    save_sequences()


if __name__ == "__main__":
    main()
