"""Render the lesson figures without opening a window or contacting a service."""

import os
from pathlib import Path

from descriptive import pearson, spearman, stdev
from experiments import sample_means
from inference import differences, paired
from main import PAIRS, TARGET, A, B
from resampling import bootstrap, mean_change

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
INK, MUTE, GRID = "#132E44", "#435E74", "#DDE7ED"
TEAL, BLUE, ORANGE = "#037367", "#355CB6", "#BB4813"


def clean(ax):
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6, colors=MUTE)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for spine in ax.spines.values():
        spine.set_visible(False)


def heading(fig, title: str, subtitle: str):
    fig.text(0.06, 0.937, title, fontsize=18, weight="bold")
    fig.text(0.06, 0.87, subtitle, fontsize=10.5, color=MUTE)


def intervals(plt):
    fig, (ax, hist) = plt.subplots(
        2, 1, figsize=(10, 6.9), sharex=True, gridspec_kw={"height_ratios": (1, 1.6)}
    )
    fig.subplots_adjust(left=0.175, right=0.955, top=0.78, bottom=0.12, hspace=0.20)
    heading(
        fig,
        "A faster average, an uncertain saving",
        "Each of the eight workloads runs on both versions. Negative changes favor B. Both intervals estimate the mean.",
    )
    test = paired(A, B)
    sample = bootstrap(PAIRS, mean_change)
    for panel in (ax, hist):
        clean(panel)
        panel.axvspan(-5.5, TARGET, color=TEAL, alpha=0.06)
        panel.axvline(0, color=MUTE, lw=1.4)
        panel.axvline(TARGET, color=TEAL, lw=1.5, linestyle="--")
    ax.set(
        xlim=(-5.5, 1.5),
        ylim=(-0.67, 2.58),
        yticks=[0, 1, 2],
        yticklabels=["Bootstrap 95%", "Paired t 95%", "Each workload"],
    )
    ax.text(
        TARGET - 0.08, 2.77, "Target of −3 ms", ha="right", color=TEAL, weight="bold"
    )
    ax.text(0, 2.77, "No change", ha="center", color=MUTE)
    for i, value in enumerate(differences(A, B)):
        offset = (-0.14 if i == 4 else 0.14) if value == -2 else 0
        ax.scatter(value, 2 + offset, color=INK, s=38, zorder=4)
    for y, (lo, hi), color in (
        (1, test.interval(), BLUE),
        (0, sample.interval(), TEAL),
    ):
        ax.plot([lo, hi], [y, y], color=color, marker="|", mew=2, ms=13, lw=2.25)
        ax.scatter(test.estimate, y, color=color, zorder=4)
        ax.text(
            1.45,
            y + 0.18,
            f"[{lo:.2f}, {hi:.2f}]",
            ha="right",
            fontsize=9,
            color=color,
            weight="bold",
        )
    edges = [(i - 0.5) / len(A) for i in range(-5 * len(A), len(A) + 2)]
    hist.hist(sample.replicates, bins=edges, color=BLUE, rwidth=0.86)
    hist.set(ylabel="Replicates", xlabel="Change in mean latency, B minus A (ms)")
    hist.text(
        0.02,
        0.94,
        "10,000 paired resamples",
        transform=hist.transAxes,
        weight="bold",
        va="top",
    )
    fig.savefig(OUT / "paired-bootstrap.png")
    plt.close(fig)


def clt(plt):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.97, top=0.715, bottom=0.205, wspace=0.16)
    heading(
        fig,
        "How much does a sample mean move?",
        "Each panel shows 3,000 means of independent exponential draws. The dashed line marks the population mean of 40 ms.",
    )
    for size, ax in zip((1, 4, 36), axes, strict=True):
        clean(ax)
        averages = sample_means(size)
        # Overflow goes in a separately labeled final bin.
        clipped = [min(x, 141.0) for x in averages]
        ax.hist(clipped, bins=list(range(0, 145, 4)), color=BLUE, rwidth=0.91)
        ax.axvline(40, color=ORANGE, lw=1.6, linestyle="--")
        ax.set_title(
            f"n = {size}     /     SD = {stdev(averages):.2f} ms",
            loc="left",
            weight="bold",
            fontsize=11,
            pad=11,
        )
        ax.set(
            xlim=(0, 144),
            xticks=[0, 40, 80, 120, 142],
            xticklabels=["0", "40", "80", "120", "140+"],
        )
    axes[0].set_ylabel("Number of means")
    fig.text(
        0.52,
        0.055,
        "Sample mean (ms)  ·  4 ms bins with a final overflow bin",
        ha="center",
        color=MUTE,
    )
    fig.savefig(OUT / "sample-means.png")
    plt.close(fig)


def relationships(plt):
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 4.6))
    fig.subplots_adjust(left=0.065, right=0.97, top=0.709, bottom=0.22, wspace=0.24)
    heading(
        fig,
        "What correlation can miss",
        "The middle curve always rises. The last curve falls and rises, so the two halves cancel in both coefficients.",
    )
    for ax, title, x, f in zip(
        axes,
        ("Straight line", "Increasing curve", "U-shaped curve"),
        (range(1, 9), range(1, 9), range(-4, 5)),
        (lambda v: 2 * v, lambda v: v**3, lambda v: v * v),
        strict=True,
    ):
        clean(ax)
        y = [f(v) for v in x]
        ax.plot(x, y, color=TEAL, lw=1.6, marker="o", markersize=5.5)
        ax.set_title(title, loc="left", weight="bold", fontsize=11, pad=9)
        ax.set_xticks(list(x)[::2])
        ax.margins(y=0.1)
        r, rho = pearson(x, y), spearman(x, y)
        ax.text(
            0.5,
            -0.245,
            f"Pearson {r:.3f}   /   Spearman {rho:.3f}",
            transform=ax.transAxes,
            ha="center",
            fontsize=9.5,
            color=MUTE,
        )
    fig.savefig(OUT / "association.png")
    plt.close(fig)


def main() -> None:
    os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache" / "matplotlib")
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib.pyplot as plt

    OUT.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "savefig.dpi": 140,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "font.size": 10,
        }
    )
    intervals(plt)
    clt(plt)
    relationships(plt)


if __name__ == "__main__":
    main()
