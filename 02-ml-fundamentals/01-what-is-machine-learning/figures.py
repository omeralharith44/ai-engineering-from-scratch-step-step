"""Render the hand example and measured validation results without a GUI."""

import csv
import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path(__file__).resolve().parent / ".cache" / "mpl")
os.environ["MPLBACKEND"] = "Agg"

import matplotlib.pyplot as plt
import numpy as np
from centroid import NearestCentroid
from experiments import QUERY, hand_data
from main import OUT
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

INK = "#172B42"
BLUE = "#12639B"
ORANGE = "#AE4C13"
GRID = "#CEDBE4"
plt.rcParams.update(
    {
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    print(name)


def boundary() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.4))
    fig.subplots_adjust(top=0.81, bottom=0.18, wspace=0.26)
    fig.suptitle(
        "One new training row changes the decision", weight="bold", fontsize=18
    )
    X, y = hand_data()
    for i, ax in enumerate(axes):
        if i:
            X.append((10.0, 10.0))
            y.append("normal")
        model = NearestCentroid.fit(X, y)
        sums = [sum(point) for point in model.centers]
        threshold = sum(sums) / 2
        axis = np.linspace(-0.5, 10.5, 201)
        line = threshold - axis
        ax.set(xlim=(-0.5, 10.5), ylim=(-0.5, 10.5), aspect="equal")
        ax.set_xticks(range(0, 11, 2))
        ax.set_yticks(range(0, 11, 2))
        ax.fill_between(axis, -1, line, color=BLUE, alpha=0.065)
        ax.fill_between(axis, line, 11, color=ORANGE, alpha=0.065)
        ax.plot(axis, line, color=INK, ls="--", lw=1.6)
        ax.grid(color=GRID, lw=0.6, alpha=0.7)
        ax.set_axisbelow(True)
        ax.set_xlabel("Queued jobs")
        ax.set_ylabel("Busy workers")
        color = BLUE if i else ORANGE
        ax.set_title(
            f"{len(X)} rows   /   (3, 6) predicts {model.predict_one(QUERY)}",
            color=color,
            weight="bold",
            pad=12,
            fontsize=13,
        )
        for label, center, shade, shape in zip(
            model.labels, model.centers, (BLUE, ORANGE), ("o", "^"), strict=True
        ):
            group = [p for p, c in zip(X, y, strict=True) if c == label]
            ax.scatter(*zip(*group), s=64, marker=shape, color=shade, zorder=3)
            ax.plot(*zip(center, QUERY), color=shade, lw=2, alpha=0.85)
            ax.scatter(
                *center, s=185, marker="X", color=shade, edgecolor="white", zorder=4
            )
            ax.annotate(
                f"({center[0]:.0f}, {center[1]:.0f})",
                center,
                xytext=(10, -14) if i and label == "normal" else (10, 9),
                textcoords="offset points",
                color=shade,
                weight="bold",
            )
        ax.scatter(*QUERY, s=105, marker="D", color=INK, zorder=5)
        ax.annotate(
            "(3, 6)", QUERY, xytext=(-24, -16), textcoords="offset points", ha="right"
        )
        ax.text(
            9.95,
            0.05,
            f"q + b = {threshold:.0f}",
            ha="right",
            weight="bold",
            bbox=dict(facecolor="white", edgecolor="none", pad=3),
        )
        if i:
            ax.annotate(
                "New row",
                (10, 10),
                xytext=(-14, -4),
                ha="right",
                color=BLUE,
                textcoords="offset points",
            )
    handles = [
        Line2D([], [], marker=m, ls="", ms=9, color=c, label=t)
        for m, c, t in (
            ("o", BLUE, "Normal"),
            ("^", ORANGE, "Slow"),
            ("X", INK, "Center"),
            ("D", INK, "Query"),
        )
    ]
    handles.append(Line2D([], [], ls="--", color=INK, label="Equal distance"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False)
    save(fig, "boundary.png")


def evidence() -> None:
    with (OUT / "validation.csv").open(encoding="utf-8", newline="") as source:
        results = {
            (int(r["gap"]), int(r["signal"]), int(r["noise"])): float(
                r["mean_accuracy"]
            )
            for r in csv.DictReader(source)
        }
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 5.1))
    fig.subplots_adjust(top=0.73, bottom=0.20, wspace=0.28)
    fig.suptitle(
        "Separation and the value of extra features", weight="bold", fontsize=18
    )
    fig.text(
        0.5, 0.865, "Mean validation accuracy across 20 runs per setting", ha="center"
    )
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_ylim(0, 1.14)
    gaps = [0, 1, 2, 3, 4, 6]
    values = [results[g, 2, 0] for g in gaps]
    left.plot(gaps, values, color=BLUE, lw=2.5, marker="o", ms=7)
    left.axhline(0.5, color=INK, ls="--", lw=1)
    left.text(5.95, 0.42, "Chance level", ha="right")
    left.set_title("Two informative columns", size=13, weight="bold")
    left.set_xlabel("Gap in expected counts per column")
    left.set_xticks(gaps)
    left.set_xlim(-0.65, 6.6)
    for g, value in zip(gaps, values, strict=True):
        offset = -0.15 if g < 3 else 0.055
        left.text(
            g, value + offset, f"{value:.2%}", ha="center", color=BLUE, fontsize=10
        )
    right.set_title("Fixed gap of two counts", size=13, weight="bold")
    widths = (2, 8, 32)
    for offset, color, label in (
        (-0.22, BLUE, "All informative"),
        (0.22, ORANGE, "Only two informative"),
    ):
        values = [
            results[2, w, 0] if offset < 0 else results[2, 2, w - 2] for w in widths
        ]
        bars = right.bar(np.arange(3) + offset, values, 0.36, color=color, label=label)
        right.bar_label(
            bars, labels=[f"{v:.2%}" for v in values], padding=4, fontsize=9
        )
    right.set_xticks(range(3), widths)
    right.set_xlabel("Total columns")
    right.legend(loc="lower center", bbox_to_anchor=(0.5, -0.36), ncol=2, frameon=False)
    save(fig, "validation.png")


if __name__ == "__main__":
    boundary()
    evidence()
