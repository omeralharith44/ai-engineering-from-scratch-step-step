"""Save the arithmetic, unit-circle and signal figures from the same lab data."""

import csv
import math
import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path(__file__).resolve().parent / ".cache" / "mpl")
os.environ["MPLBACKEND"] = "Agg"

import matplotlib.pyplot as plt
import numpy as np
from main import orbit
from plane import Pair, roots
from rotations import samples, transform

OUT = Path(__file__).resolve().parent / "outputs"
INK, TEAL, BLUE, RED, GRID = "#142E47", "#007467", "#205EAD", "#B0431D", "#E0E7EE"


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.22, dpi=135)
    plt.close(fig)


def axes_pair():
    fig, axs = plt.subplots(1, 2, figsize=(10.7, 4.85), layout="constrained")
    for ax in axs:
        ax.set(aspect="equal", xlabel="Real", ylabel="Imaginary")
        ax.axhline(0, color=INK, lw=0.9, alpha=0.6)
        ax.axvline(0, color=INK, lw=0.9, alpha=0.6)
    return fig, axs


def arrow(ax, z, color):
    ax.annotate(
        "",
        xy=(z.real, z.imag),
        xytext=(0, 0),
        arrowprops={
            "arrowstyle": "-|>",
            "color": color,
            "lw": 2.4,
            "mutation_scale": 14,
            "shrinkB": 0,
        },
    )


def arithmetic():
    fig, (left, right) = axes_pair()
    left.set(title="Multiply by 4 − i", xlim=(-1, 13), ylim=(-1, 12))
    right.set(title="Divide by 1 − 3i", xlim=(-1.6, 6), ylim=(-2.5, 4.6))
    z = Pair(2, 3)
    w = Pair(5, 2)
    for ax, p, q, pname, qname, offset1, offset2 in (
        (left, z, z * Pair(4, -1), "2 + 3i", "11 + 10i", (-26, 10), (-40, 10)),
        (right, w, w / Pair(1, -3), "5 + 2i", "−0.1 + 1.7i", (-21, 10), (12, 12)),
    ):
        for v, name, offset, color in (
            (p, pname, offset1, BLUE),
            (q, qname, offset2, TEAL),
        ):
            arrow(ax, v, color)
            ax.annotate(
                name,
                (v.real, v.imag),
                xytext=offset,
                textcoords="offset points",
                color=color,
                weight="bold",
            )
    save(fig, "arithmetic.png")


def circles():
    fig, axes = axes_pair()
    theta = np.linspace(0, math.tau, 301)
    for ax, points, title in zip(
        axes,
        [roots(8), orbit()[:-1]],
        ["Eight roots  /  45° per step", "Twelve turns  /  30° per step"],
        strict=True,
    ):
        ax.set(
            title=title,
            xlim=(-1.34, 1.34),
            ylim=(-1.34, 1.34),
            xticks=[-1, 0, 1],
            yticks=[-1, 0, 1],
        )
        ax.plot(np.cos(theta), np.sin(theta), color=BLUE, lw=1.2, ls="--")
        closed = points + (points[0],)
        ax.plot([z.real for z in closed], [z.imag for z in closed], color=TEAL, lw=1.8)
        for k, z in enumerate(points):
            ax.scatter(z.real, z.imag, s=52, color=RED if k == 0 else TEAL, zorder=4)
            ax.text(
                1.16 * z.real,
                1.16 * z.imag,
                str(k),
                ha="center",
                va="center",
                color=RED if k == 0 else INK,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
            )
        arrow(ax, points[1], BLUE)
    save(fig, "turns.png")
    with (OUT / "orbit.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["step", "degrees", "real", "imaginary", "magnitude"])
        for k, z in enumerate(orbit()):
            writer.writerow([k, k * 30, z.real, z.imag, abs(z)])


def signals():
    fig, (a, b) = plt.subplots(2, 1, figsize=(9.6, 6.3), layout="constrained")
    data = samples()
    delayed = data[-1:] + data[:-1]
    a.set(
        title="One sample later  /  circular shift",
        xlabel="Sample index",
        ylabel="Value",
        xlim=(-0.4, 31.4),
        ylim=(-1.75, 2.12),
    )
    a.plot(data, "o-", label="Original", color=BLUE, ms=4, lw=1.9)
    a.plot(delayed, "s--", label="Delayed", color=RED, ms=3, lw=1.5)
    a.legend(loc="upper center", ncols=2, fontsize=10)
    b.set(
        title="Same magnitudes  /  different phases",
        xlabel="Bin index k",
        ylabel="Raw magnitude",
        xlim=(-1, 32),
        ylim=(0, 20),
        xticks=[0, 3, 7, 12, 16, 20, 25, 29, 31],
    )
    bins = transform(data)
    late = transform(delayed)
    for k, z in enumerate(bins):
        if abs(z) < 1e-10:
            continue
        b.vlines(k, 0, abs(z), lw=3, color=BLUE)
        b.scatter(k, abs(z), s=72, color=BLUE, zorder=4)
        b.scatter(
            k, abs(late[k]), s=130, facecolors="none", edgecolors=RED, lw=1.8, zorder=5
        )
        b.text(k, abs(z) + 1.45, f"{abs(z):.0f}", ha="center", weight="bold")
    b.text(16, 15, "Bin 3 phase", weight="bold", ha="center")
    b.text(16, 12.4, "−90°  →  −123.75°", ha="center", color=RED)
    save(fig, "phase-delay.png")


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
    arithmetic()
    circles()
    signals()
