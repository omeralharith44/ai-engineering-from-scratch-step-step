"""Render the fitted lines, learning rates and diagnostics from the lab."""

import csv
import json
import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path(__file__).resolve().parent / ".cache" / "mpl")
os.environ["MPLBACKEND"] = "Agg"

import matplotlib.pyplot as plt
import numpy as np
from experiments import OUT, curve_data, tiny
from regression import LinearModel, fit, powers

BLUE = "#075DA0"
TEAL = "#00786A"
ORANGE = "#B44919"
INK = "#142F48"
GRID = "#D8E1E9"
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.titlecolor": INK,
    }
)


def panels(title: str) -> tuple:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    fig.suptitle(title, weight="bold", fontsize=17, y=0.98)
    fig.subplots_adjust(top=0.80, bottom=0.23, wspace=0.32)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=0.8)
    return fig, axes[0], axes[1]


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / name, dpi=145, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print(name)


def read(name: str) -> list[dict[str, str]]:
    with (OUT / name).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def learning() -> None:
    fig, left, right = panels("How the step size changes learning")
    X, y = tiny()
    values = read("training.csv")
    xx = np.linspace(0, 3, 50)
    for epoch, color, style in (
        (0, INK, ":"),
        (1, ORANGE, "--"),
        (2, BLUE, "-."),
        (100, TEAL, "-"),
    ):
        row = values[epoch]
        yy = xx * float(row["weight"]) + float(row["bias"])
        left.plot(xx, yy, color=color, ls=style, lw=2.3, label=f"Step {epoch}")
    left.scatter([r[0] for r in X], y, s=70, c=INK, zorder=4)
    left.scatter([3], [11], marker="D", s=65, c=TEAL, zorder=4)
    left.annotate(
        "11 ms",
        (3, 11),
        xytext=(-12, 8),
        textcoords="offset points",
        ha="right",
        color=TEAL,
    )
    left.set(
        xlim=(-0.12, 3.2),
        ylim=(-0.5, 12.4),
        xticks=range(4),
        xlabel="Jobs ahead",
        ylabel="Completion time (ms)",
    )
    left.set_title(
        "Three observations and a new request", weight="bold", size=13, pad=12
    )
    left.legend(loc="upper left", frameon=False, ncol=1, fontsize=10)
    left.text(
        0.5,
        -0.26,
        "Circles show training rows. The diamond is a forecast.",
        transform=left.transAxes,
        ha="center",
        fontsize=10,
    )
    for rate, color, style in (
        (0.015, BLUE, "--"),
        (0.15, TEAL, "-"),
        (0.45, ORANGE, "-."),
    ):
        trace = []
        fit(X, y, rate=rate, epochs=12, history=trace)
        right.semilogy(
            range(13),
            [s.mse for s in trace],
            ls=style,
            marker="o",
            ms=4,
            color=color,
            lw=2.2,
            label=f"Rate {rate}",
        )
    right.set(
        xlabel="Completed updates",
        ylabel="MSE (ms², log scale)",
        xticks=range(0, 13, 2),
    )
    right.set_title(
        "Same initial values, different rates", weight="bold", size=13, pad=12
    )
    right.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        frameon=False,
        fontsize=10,
        columnspacing=1.1,
    )
    save(fig, "learning.png")


def diagnostics() -> None:
    fig, left, right = panels("Two checks on regression predictions")
    x, y, xv, yv = curve_data()
    grid = np.linspace(-1, 1, 201)
    left.scatter(x, y, c=INK, s=35, marker="o", label="Train", zorder=5)
    left.scatter(
        xv,
        yv,
        facecolors="none",
        edgecolors=INK,
        s=40,
        marker="s",
        label="Validation",
        zorder=5,
    )
    for row, color, style in zip(
        read("curves.csv"), (ORANGE, TEAL, BLUE), ("--", "-", ":"), strict=True
    ):
        model = LinearModel(tuple(json.loads(row["weights"])), float(row["bias"]))
        degree = int(row["degree"])
        left.plot(
            grid,
            model.predict(powers(grid.tolist(), degree)),
            color=color,
            lw=2.4,
            ls=style,
            label=f"Degree {degree}",
        )
    left.set_title("A curved load response", weight="bold", size=13, pad=12)
    left.set(xlabel="Load index", ylabel="Time (ms)")
    left.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        frameon=False,
        fontsize=10,
    )
    samples = read("residuals.csv")
    predicted = [float(row["predicted_ms"]) for row in samples]
    residual = [float(row["actual_minus_predicted_ms"]) for row in samples]
    right.axhline(0, color=INK, ls="--", lw=1.3)
    right.scatter(
        predicted, residual, color=[BLUE if r >= 0 else ORANGE for r in residual], s=44
    )
    right.set(
        xlabel="Predicted time (ms)",
        ylabel="Observed minus predicted (ms)",
        ylim=(-2.2, 2.2),
    )
    right.set_title("30 held-out service requests", weight="bold", size=13, pad=12)
    right.text(
        0.025,
        0.925,
        "Took longer than predicted",
        transform=right.transAxes,
        color=BLUE,
    )
    right.text(
        0.025,
        0.04,
        "Finished sooner than predicted",
        transform=right.transAxes,
        color=ORANGE,
    )
    right.text(
        0.5,
        -0.25,
        "Each point represents one request.",
        transform=right.transAxes,
        ha="center",
        fontsize=10,
    )
    save(fig, "diagnostics.png")


if __name__ == "__main__":
    learning()
    diagnostics()
