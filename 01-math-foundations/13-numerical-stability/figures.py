"""Rebuild the two numerical experiments as English teaching figures."""

import math
import os
from pathlib import Path

from gradients import step_study
from precision import magnitudes, round_trip

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
INK = "#16324C"
MUTED = "#415C74"
ORANGE = "#B94419"
TEAL = "#006C69"
GRID = "#D9E2EC"


def canvas(title: str, subtitle: str):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10.4, 5.6))
    fig.subplots_adjust(left=0.104, bottom=0.205, top=0.76, right=0.957)
    fig.text(0.06, 0.905, title, color=INK, weight="bold", fontsize=18)
    fig.text(0.06, 0.838, subtitle, color=MUTED, fontsize=11)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(which="both", length=0, labelcolor=MUTED, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.75)
    return fig, ax


def save(fig, ax, name: str, note: str) -> None:
    import matplotlib.pyplot as plt

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.145),
        frameon=False,
        ncol=2,
        labelcolor=INK,
        fontsize=10,
    )
    fig.text(0.06, 0.035, note, fontsize=10.5, color=INK)
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


def steps() -> None:
    fig, ax = canvas(
        "A smaller step can increase the error",
        "Absolute derivative error for exp(x) at x = 1, evaluated in binary64. Steps shrink from left to right.",
    )
    h, forward, central = zip(*step_study(), strict=True)
    ax.loglog(
        h,
        forward,
        "s--",
        label="Forward difference",
        color=ORANGE,
        linewidth=2,
        markersize=5,
    )
    ax.loglog(
        h,
        central,
        "o-",
        label="Centered difference",
        color=TEAL,
        linewidth=2,
        markersize=5,
    )
    ax.set_xlim(0.2, 5e-16)
    ax.set_xticks(h[::2])
    ax.set_ylim(1e-12, 3)
    ax.set_yticks([10**i for i in range(-12, 1, 3)])
    ax.set_xlabel("Step size h", labelpad=5, color=INK)
    ax.text(0.13, 2e-10, "Truncation dominates", color=INK, fontsize=10)
    ax.text(5e-13, 2e-9, "Rounding dominates", color=INK, fontsize=10, ha="center")
    save(
        fig,
        ax,
        "gradient-check.png",
        "Centered error at h = 1e-5 is below 1e-10 in this run. At h = 1e-15 it exceeds 0.1.",
    )


def scales() -> None:
    fig, ax = canvas(
        "When a small gradient becomes zero",
        "10,000 magnitudes sampled uniformly on a logarithmic scale. Each bar shows the fraction rounded to zero.",
    )
    edges = [-9 + i / 4 for i in range(25)]
    bins = [[] for _ in edges[:-1]]
    for value in magnitudes():
        k = min(len(bins) - 1, int((math.log10(value) + 9) * 4))
        bins[k].append(value)
    rates = [
        [
            100 * sum(round_trip(g, s) == 0 for g in bucket) / len(bucket)
            for bucket in bins
        ]
        for s in (1, 1024)
    ]
    centers = [i + 0.125 for i in edges[:-1]]
    ax.bar(centers, rates[0], width=0.226, label="FP16 without scaling", color=ORANGE)
    ax.plot(
        centers,
        rates[1],
        color=TEAL,
        label="FP16 with scale 1024",
        marker="o",
        lw=2,
        markersize=4,
    )
    ax.axvline(math.log10(2**-25), color=MUTED, linestyle="--", linewidth=1.25)
    ax.text(
        -7.4, 78, "Halfway to the first positive FP16 value", fontsize=10.5, color=INK
    )
    ax.text(-7.4, 67, "2⁻²⁵ ≈ 2.98 × 10⁻⁸", fontsize=10.5, color=INK)
    ax.set_ylim(-6, 104)
    ax.set_xlim(-9, -3)
    ax.set_yticks(range(0, 101, 25), [f"{p}%" for p in range(0, 101, 25)])
    ax.set_xticks(list(range(-9, -2)), [f"$10^{{{i}}}$" for i in range(-9, -2)])
    ax.set_xlabel("Gradient magnitude before scaling", color=INK, labelpad=5)
    a, b = (sum(round_trip(x, s) == 0 for x in magnitudes()) for s in (1, 1024))
    save(
        fig,
        ax,
        "loss-scaling.png",
        f"Zeros across the full sample fell from {a:,} to {b:,}. Surviving values still incur rounding error.",
    )


if __name__ == "__main__":
    os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache" / "matplotlib")
    os.environ["MPLBACKEND"] = "Agg"
    OUT.mkdir(exist_ok=True)
    steps()
    scales()
    print("Saved gradient-check.png and loss-scaling.png.")
