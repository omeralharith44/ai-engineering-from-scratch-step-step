"""Regenerate the four diagrams and the exact distribution table."""

import csv
import math
import os
from pathlib import Path
from random import Random

os.environ["MPLCONFIGDIR"] = str(Path(__file__).resolve().parent / ".cache" / "mpl")
os.environ["MPLBACKEND"] = "Agg"
import matplotlib.pyplot as plt
from main import IID, SERVICE, signal_demo, wells
from processes import endpoints, walk

OUT = Path(__file__).resolve().parent / "outputs"
BLUE, TEAL, RED, INK = "#225DAD", "#007468", "#B34A21", "#152E48"


def save(fig: plt.Figure, name: str) -> None:
    for ax in fig.axes:
        ax.grid(axis="y", color="#DDE5ED", linewidth=0.75)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, pad=5)
    fig.savefig(OUT / name, dpi=135, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print(name)


def bursts() -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for y, model, label, color in [
        (1, IID, "Independent", BLUE),
        (0, SERVICE, "Persistent", TEAL),
    ]:
        path = model.path(0, 80, Random(22))[1:]
        a.scatter(
            range(1, 81),
            [y] * 80,
            c=[color if v else "#D8E0E8" for v in path],
            marker="s",
            s=55,
        )
        a.text(1, y + 0.23, label, color=color, weight="bold")
    a.set(yticks=[], ylim=(-0.6, 1.65), xlabel="Reading number", xlim=(-1, 82))
    a.set_title("Slow readings in color", loc="left")
    t = list(range(16))
    starts = [[SERVICE.after(i, k)[1] for k in t] for i in (0, 1)]
    b.axhline(0.25, ls="--", color=INK, lw=1, label="Equilibrium")
    for row, label, color in zip(
        starts, ("Fast start", "Slow start"), (BLUE, TEAL), strict=True
    ):
        b.plot(t, row, "o-", ms=4, color=color, label=label)
    b.set(xlabel="Transitions", ylabel="Probability of slow", ylim=(-0.05, 1.07))
    b.set_title("One equilibrium from two starts", loc="left")
    b.legend(frameon=False)
    with (OUT / "probabilities.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["transitions", "slow_given_fast_start", "slow_given_slow_start"]
        )
        writer.writerows(zip(t, *starts, strict=True))
    save(fig, "service.png")


def walks() -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    for seed, color in enumerate((BLUE, TEAL, RED)):
        a.plot([x[0] for x in walk(500, 1, Random(seed))], color=color, lw=1.25)
    a.set(xlabel="Steps", ylabel="Position")
    a.set_title("Three independent paths", loc="left")
    b.hist(
        endpoints(10000, 1000, Random(22)),
        bins=range(-360, 361, 24),
        density=True,
        color=TEAL,
        alpha=0.8,
    )
    x = list(range(-350, 351))
    b.plot(
        x,
        [math.exp(-v * v / 20000) / math.sqrt(20000 * math.pi) for v in x],
        color=RED,
        label="Normal approximation",
        lw=2,
    )
    b.legend(frameon=False, fontsize=9, loc="upper left")
    b.set(xlabel="Final position", ylabel="Density", ylim=(0, 0.0056))
    b.set_title("1,000 walks of 10,000 steps", loc="left")
    save(fig, "walks.png")


def sampling() -> None:
    fig, axes = plt.subplots(3, 1, figsize=(9, 4.8), sharex=True, layout="constrained")
    for ax, temp, col in zip(axes, (0.05, 0.5, 1), (BLUE, TEAL, RED), strict=True):
        values = wells(temp)
        ax.plot(range(0, len(values), 10), values[::10], color=col, lw=0.8)
        ax.set(ylim=(-2.1, 2.1), ylabel=f"T = {temp:g}", yticks=[-1, 0, 1])
    axes[0].set_title("One double well at three temperatures", loc="left")
    axes[-1].set_xlabel("Langevin update")
    save(fig, "wells.png")


def noise() -> None:
    history, retained, _, estimate = signal_demo()
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.2), layout="constrained")
    for ax, i in zip(axes.flat, (0, 25, 100), strict=False):
        ax.plot(history[i], color=BLUE if i == 0 else TEAL, lw=1.2)
        ax.set_title(
            f"Step {i}    /    Signal factor {math.sqrt(retained[i]):.3f}", loc="left"
        )
        ax.set_ylim(-3.5, 3.5)
    ax = axes[1, 1]
    ax.plot(history[0], color=BLUE, lw=2, label="Original")
    ax.plot(estimate, color=RED, ls="--", label="Estimate")
    ax.set_title("Known frequency at step 100", loc="left")
    ax.legend(frameon=False, ncol=2, loc="upper center", fontsize=9)
    ax.set_ylim(-1.9, 2.65)
    for ax in axes[1]:
        ax.set_xlabel("Sample index")
    save(fig, "diffusion.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "axes.axisbelow": True,
            "axes.edgecolor": "#D1D9E2",
            "text.color": INK,
            "axes.titlecolor": INK,
            "axes.labelcolor": INK,
            "axes.titleweight": "bold",
            "axes.titlepad": 10,
            "font.size": 10,
        }
    )
    bursts()
    walks()
    sampling()
    noise()
