"""Draw timing constraints, residuals and benchmark measurements."""

import csv
import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path(__file__).resolve().parent / ".cache" / "mpl")
os.environ["MPLBACKEND"] = "Agg"

import matplotlib.pyplot as plt
import numpy as np
from fitting import least_squares
from main import DESIGN, OBSERVED
from systems import apply, gaussian

OUT = Path(__file__).resolve().parent / "outputs"
INK = "#102D42"
TEAL = "#00796C"
BLUE = "#2459A8"
RUST = "#B23D16"
GRID = "#DFE6ED"


def setup():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": GRID,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 13,
            "axes.grid": True,
            "grid.color": GRID,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "savefig.dpi": 150,
        }
    )


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def geometry():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    x = np.linspace(0, 8, 100)
    ax.set_title("One point fits both timings")
    ax.plot(x, 8 - x, color=BLUE, lw=2.5, label="1 item  /  8 ms")
    ax.plot(x, (14 - x) / 3, color=TEAL, lw=2.5, ls="--", label="3 items  /  14 ms")
    ax.plot([0, 5, 5], [3, 3, 0], ls=":", color=INK)
    ax.scatter(5, 3, s=95, zorder=4, color=RUST, edgecolor="white")
    ax.annotate(
        "Setup 5 ms\nItem 3 ms",
        (5, 3),
        xytext=(5.8, 4.3),
        color=RUST,
        weight="bold",
        arrowprops={"arrowstyle": "-", "color": RUST},
    )
    ax.set(
        xlim=(0, 8.1),
        ylim=(0, 8.3),
        xlabel="Setup time (ms)",
        ylabel="Time per item (ms)",
        xticks=range(9),
        yticks=range(9),
    )
    ax.legend(loc="upper right")
    bx.set_title("Four timings need a best fit")
    weights = least_squares(DESIGN, OBSERVED)
    pred = apply(DESIGN, weights)
    k = np.arange(1, 5)
    line = np.array([0.75, 4.25])
    bx.plot(
        line,
        weights[0] + weights[1] * line,
        color=BLUE,
        lw=2.4,
        label="Fit   5.5 + 2.9 × items",
    )
    bx.vlines(k, pred, OBSERVED, color=RUST, lw=3, label="Residual")
    bx.scatter(k, OBSERVED, color=INK, s=50, zorder=4, label="Observed")
    bx.scatter(k, pred, facecolor="white", edgecolor=BLUE, lw=1.8, s=44, zorder=3)
    for i, obs, fit in zip(k, OBSERVED, pred, strict=True):
        bx.annotate(
            f"{obs-fit:+.1f}",
            (i, obs),
            xytext=(10, -16 if obs < fit else 6),
            textcoords="offset points",
            weight="bold",
            color=RUST,
        )
    bx.set(
        xlim=(0.75, 4.42),
        ylim=(7, 18.4),
        xticks=k,
        xlabel="Items in batch",
        ylabel="Total time (ms)",
    )
    bx.legend(loc="upper left")
    save(fig, "batch-fit.png")


def sensitivity():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    for ax, k, title in zip(
        axes,
        (3.0, 1.01),
        ("Different workloads", "Nearly identical workloads"),
        strict=True,
    ):
        ax.set_title(title)
        ax.set(
            xlim=(3.6, 5.5),
            ylim=(2.65, 4.4),
            xlabel="Setup time (ms)",
            ylabel="Unit cost (ms)",
        )
        x = np.linspace(3.6, 5.5, 101)
        total = 5 + 3 * k
        ax.plot(x, 8 - x, color=INK, lw=2.3, label="First constraint", zorder=2)
        for shift, color, style in ((0.0, BLUE, "--"), (0.01, RUST, ":")):
            end = total + shift
            a = gaussian([[1, 1], [1, k]], [8, end])
            ax.plot(
                x,
                (end - x) / k,
                color=color,
                ls=style,
                lw=2.4,
                label=f"Total {end:.2f} ms",
            )
            ax.scatter(
                *a, s=85 if not shift else 42, color=color, edgecolor="white", zorder=5
            )
        ax.legend(loc="upper right", fontsize=9)
        ax.text(
            0.045,
            0.075,
            f"Setup shift   {0.01/(k-1):.3f} ms",
            transform=ax.transAxes,
            color=RUST,
            weight="bold",
        )
    save(fig, "sensitivity.png")


def benchmark():
    with (OUT / "timings.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(8.8, 4.5), layout="constrained")
    for method, color, symbol, label in (
        ("LU", BLUE, "o", "Python LU"),
        ("Cholesky", TEAL, "s", "Python Cholesky"),
        ("NumPy", RUST, "^", "NumPy solve"),
    ):
        values = [row for row in rows if row["solver"] == method]
        ax.loglog(
            [int(row["size"]) for row in values],
            [float(row["median_ms"]) for row in values],
            marker=symbol,
            color=color,
            lw=2.3,
            ms=7,
            label=label,
        )
    ax.set_title("Factorization and one solve on the same dense SPD input")
    ax.set(xlabel="Matrix dimension", ylabel="Median of three runs (ms, log scale)")
    ax.set_xticks([10, 50, 200, 500], labels=["10", "50", "200", "500"])
    ax.set_yticks(
        [0.01, 0.1, 1, 10, 100, 1000, 10000],
        labels=["0.01", "0.1", "1", "10", "100", "1,000", "10,000"],
    )
    ax.minorticks_off()
    ax.legend(loc="upper left")
    save(fig, "benchmark.png")


if __name__ == "__main__":
    setup()
    geometry()
    sensitivity()
    benchmark()
