"""Rebuild the three figures and the shared-target iteration table."""

import csv
import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path(__file__).resolve().parent / ".cache" / "mpl")
os.environ["MPLBACKEND"] = "Agg"

import matplotlib.pyplot as plt
import numpy as np
from constraints import project
from curvature import WELLS
from main import GOAL, SCALES, race
from matplotlib.patches import Circle, Polygon
from solvers import minimize

OUT = Path(__file__).resolve().parent / "outputs"
INK, BLUE, TEAL, RUST, GRID = "#152E46", "#235DA6", "#00796B", "#B43B13", "#DFE6ED"


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.2, dpi=140)
    plt.close(fig)


def chord():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.3, 4.4), layout="constrained")
    ax.set_title("Convex  /  the chord stays above")
    x = np.linspace(-1.35, 2.3, 250)
    ax.plot(x, x * x, lw=2.7, color=BLUE)
    ax.plot([-1, 2], [1, 4], color=TEAL, lw=2.3, ls="--")
    ax.scatter([-1, 2], [1, 4], s=45, color=TEAL, zorder=4)
    ax.vlines(0.5, 0.25, 2.5, color=RUST, lw=2.7)
    ax.scatter([0.5, 0.5], [0.25, 2.5], color=RUST, zorder=4)
    ax.text(0.39, 2.78, "Chord  2.50", ha="right", color=TEAL, weight="bold")
    ax.text(0.68, 0.14, "Curve  0.25", color=BLUE, weight="bold")
    ax.text(0.58, 1.32, "2.25", color=RUST)
    ax.set(
        xlabel="Position",
        ylabel="Squared loss",
        ylim=(-0.3, 5.45),
        xticks=[-1, 0, 0.5, 1, 2],
    )
    bx.set_title("Nonconvex  /  two starting points")
    grid = np.linspace(-1.54, 1.54, 401)
    bx.plot(grid, [WELLS.value((v, 0.0)) for v in grid], color=BLUE, lw=2.7)
    bx.plot([-1, 1], [-0.2, 0.2], color=TEAL, ls="--", lw=2)
    bx.vlines(0, 0, 1, color=RUST, lw=2.5)
    bx.scatter([0, 0], [0, 1], color=RUST, zorder=4)
    bx.text(0.1, 0.66, "Above chord", color=RUST, weight="bold")
    for x0, lab in ((-2, "Lower minimum"), (2, "Local minimum")):
        run = minimize(WELLS, (x0, 0.0), rate=0.04)
        x = run.points[-1][0]
        y = run.losses[-1]
        bx.scatter(x, y, s=65, color=INK, zorder=4, edgecolor="white")
        bx.text(
            x,
            y - 0.13,
            f"{lab}\n{y:.3f}",
            ha="center",
            va="top",
            weight="bold",
            fontsize=10,
        )
    bx.set(
        xlabel="Position along the first coordinate",
        ylabel="Loss",
        ylim=(-0.65, 1.55),
        xlim=(-1.62, 1.62),
    )
    save(fig, "chords.png")


def speeds():
    fig, ax = plt.subplots(figsize=(9.3, 4.3), layout="constrained")
    with (OUT / "iterations.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["condition", "rate", "gd_steps", "newton_steps", "gd_final_loss"]
        )
        for c in SCALES:
            gd, newton = race(c)
            writer.writerow([c, 1 / (2 * c), gd.steps, newton.steps, gd.losses[-1]])
            if c in (10, 50, 100):
                color = {10: TEAL, 50: BLUE, 100: RUST}[c]
                ax.semilogy(
                    gd.losses,
                    color=color,
                    lw=2.3,
                    label=f"c = {c}   /   {gd.steps:,} steps",
                )
                ax.scatter(gd.steps, gd.losses[-1], color=color, s=42, zorder=3)
    ax.axhline(GOAL, color=INK, ls="--", lw=1.2)
    ax.set(
        title="Gradient descent slows as the curvature ratio grows",
        xlabel="Completed updates",
        ylabel="Loss (log scale)",
        ylim=(1e-11, 1e5),
        xlim=(-20, 1420),
    )
    ax.legend(loc="upper right")
    ax.text(740, 2.6e-10, "Common loss threshold", fontsize=10)
    save(fig, "descent.png")


def balls():
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.65), layout="constrained")
    for ax, norm, heading in zip(
        axes, (1, 2), ("L1  /  corner contact", "L2  /  smooth boundary"), strict=True
    ):
        a = (3.0, 2.0)
        p = project(a, 1.0, norm)
        boundary = (
            Polygon([(1, 0), (0, 1), (-1, 0), (0, -1)])
            if norm == 1
            else Circle((0, 0), 1)
        )
        boundary.set(facecolor="#D7F0EC", edgecolor=TEAL, linewidth=2)
        ax.add_patch(boundary)
        ax.axhline(0, color=INK, lw=0.8, alpha=0.5)
        ax.axvline(0, color=INK, lw=0.8, alpha=0.5)
        r = np.hypot(a[0] - p[0], a[1] - p[1])
        for extra in (-0.6, 0.0):
            ax.add_patch(
                Circle(
                    a,
                    r + extra,
                    fill=False,
                    color=BLUE,
                    lw=1.6,
                    ls=":" if extra else "-",
                )
            )
        ax.plot([p[0], 3], [p[1], 2], ls="--", color=INK, lw=1.2)
        ax.scatter(*a, color=INK, marker="D", zorder=4, s=47)
        ax.text(2.91, 2.21, "Target (3, 2)", ha="right")
        ax.scatter(*p, s=85, edgecolor="white", color=RUST, zorder=5)
        ax.text(
            1.16,
            -0.85,
            "(1, 0)" if norm == 1 else "(0.832, 0.555)",
            color=RUST,
            weight="bold",
        )
        ax.set(
            aspect="equal",
            title=heading,
            xlim=(-1.18, 3.45),
            ylim=(-1.22, 2.61),
            xlabel="First weight",
            ylabel="Second weight",
        )
    save(fig, "projections.png")


if __name__ == "__main__":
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
            "axes.titlepad": 12,
            "axes.grid": True,
            "grid.color": GRID,
            "axes.axisbelow": True,
            "legend.frameon": False,
        }
    )
    chord()
    speeds()
    balls()
