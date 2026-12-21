"""Render the measured PCA results and neighbor maps. No training or downloads."""

import os
from pathlib import Path

from dataset import CACHE

os.environ["MPLCONFIGDIR"] = str(CACHE / "plot")
os.environ["MPLBACKEND"] = "Agg"

import matplotlib.pyplot as plt
import numpy as np
from main import rings
from matplotlib.lines import Line2D
from pca import PCA, rbf_scores

OUTPUT = Path(__file__).parent / "outputs"
INK = "#142d40"
BLUE = "#2057b1"
TEAL = "#087968"
ORANGE = "#b8481d"
PALETTE = [
    "#1650ae",
    "#cb481b",
    "#14835b",
    "#8336a6",
    "#bf1763",
    "#037e9a",
    "#967207",
    "#693f2c",
    "#607f1b",
    "#49546b",
]


def finish(fig: plt.Figure, name: str) -> None:
    OUTPUT.mkdir(exist_ok=True)
    fig.savefig(OUTPUT / f"{name}.png", dpi=130, facecolor="white")
    plt.close(fig)


def compression() -> None:
    with np.load(CACHE / "reconstructed.npz") as arrays:
        fig, axes = plt.subplots(4, 6, figsize=(8, 5.45))
        fig.subplots_adjust(
            left=0.20, right=0.97, top=0.83, bottom=0.05, hspace=0.12, wspace=0.1
        )
        fig.text(
            0.04, 0.922, "What comes back after compression?", size=17, weight="bold"
        )
        fig.text(
            0.04,
            0.866,
            "The same six digits at three storage budgets. Pixel estimates clipped for display only.",
            size=10,
        )
        for row, (key, label) in enumerate(
            (
                ("original", "784 pixels"),
                ("k10", "10 scores"),
                ("k50", "50 scores"),
                ("k200", "200 scores"),
            )
        ):
            for col, patch in enumerate(arrays[key]):
                ax = axes[row, col]
                ax.imshow(
                    patch.reshape(28, 28),
                    vmin=0,
                    vmax=1,
                    cmap="gray_r",
                    interpolation="nearest",
                )
                ax.axis("off")
                if col == 0:
                    ax.text(
                        -0.17,
                        0.5,
                        label,
                        transform=ax.transAxes,
                        va="center",
                        ha="right",
                        weight="bold",
                        fontsize=11,
                    )
        finish(fig, "reconstruction")

        curves = np.load(CACHE / "variance.npy")
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
        fig.subplots_adjust(left=0.075, right=0.97, top=0.78, bottom=0.15, wspace=0.23)
        fig.text(
            0.03,
            0.9,
            "How many components capture 95% of the variance?",
            size=16,
            weight="bold",
        )
        for ax in axes:
            ax.set_ylim(-2, 106)
            ax.grid(axis="y", color="#dce4ed")
            ax.axhline(95, ls="--", lw=1, color="#6a7688")
            ax.set_xlabel("Components kept")
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_title("MNIST  ·  784 pixels", loc="left")
        axes[0].set_ylabel("Cumulative variance (%)")
        axes[0].plot(np.arange(1, 251), arrays["curve"][:250] * 100, color=BLUE, lw=2.5)
        axes[0].set_xlim(0, 250)
        for k in (10, 50, 148):
            v = arrays["curve"][k - 1] * 100
            axes[0].scatter(k, v, color=BLUE, zorder=4)
            axes[0].annotate(
                f"{k} at {v:.1f}%",
                (k, v),
                xytext=(6, -19),
                textcoords="offset points",
                fontsize=9,
            )
        axes[1].set_title("Synthetic  ·  5 informative inputs out of 50", loc="left")
        for line, color, label in zip(
            curves, (TEAL, ORANGE), ("45 redundant", "45 noise"), strict=True
        ):
            axes[1].plot(np.arange(1, 51), 100 * line, lw=2.5, color=color, label=label)
            index = np.searchsorted(line, 0.95)
            axes[1].scatter(index + 1, line[index] * 100, color=color, zorder=4)
        axes[1].set_xlim(0, 50)
        axes[1].legend(frameon=False, loc="lower right")
        finish(fig, "variance")


def kernel() -> None:
    rows = rings()
    scores = [PCA.fit(rows).transform(rows, 1), rbf_scores(rows, 0.5)]
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.35))
    fig.subplots_adjust(left=0.04, right=0.97, bottom=0.2, top=0.72, wspace=0.34)
    fig.text(
        0.03,
        0.895,
        "Two rings seen through a single coordinate",
        size=16,
        weight="bold",
    )
    for index, label in enumerate(("Input points", "Linear PCA", "RBF kernel PCA")):
        ax = axs[index]
        ax.set_title(label, loc="center", fontsize=12, weight="bold")
        if index == 0:
            ax.set_aspect("equal")
            ax.set_xlim(-3.5, 3.5)
            ax.set_ylim(-3.5, 3.5)
            ax.axis("off")
        else:
            ax.set_yticks([0, 1], labels=["Outer", "Inner"])
            ax.set_ylim(-0.5, 1.5)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.set_xlabel("First score")
        for group, color, symbol in ((0, BLUE, "o"), (1, ORANGE, "^")):
            block = slice(12 * group, 12 * (group + 1))
            if index == 0:
                x, y = np.array(rows)[block].T
            else:
                x = np.ravel(scores[index - 1])[block]
                y = np.full(12, 1 - group)
                ax.plot([min(x), max(x)], [1 - group] * 2, color=color, alpha=0.4, lw=2)
            ax.scatter(x, y, c=color, s=41, marker=symbol)
    finish(fig, "rings")


def maps() -> None:
    with np.load(CACHE / "maps.npz") as archive:
        labels = archive["labels"]
        colors = np.array(PALETTE)[labels]
        for name, title, keys in [
            (
                "methods",
                "Where did each digit's neighbors go?",
                [
                    ("PCA2", "PCA"),
                    ("tsne30", "t-SNE  ·  30"),
                    ("umap15_1", "UMAP  ·  15 / 0.1"),
                ],
            ),
            (
                "perplexity",
                "t-SNE  /  Changing the neighborhood size",
                [(f"tsne{p}", f"Perplexity {p}") for p in (5, 30, 100)],
            ),
            (
                "umap",
                "UMAP  /  Changing the graph and layout",
                [
                    ("umap15_1", "15 neighbors  ·  0.1"),
                    ("umap15_8", "15 neighbors  ·  0.8"),
                    ("umap50_1", "50 neighbors  ·  0.1"),
                ],
            ),
        ]:
            fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.85))
            fig.subplots_adjust(
                left=0.02, right=0.98, top=0.73, bottom=0.135, wspace=0.08
            )
            fig.text(0.025, 0.907, title, size=17, weight="bold")
            fig.text(
                0.025,
                0.848,
                "5,000 MNIST digits  /  Color shows the digit label. Recall counts the original ten nearest neighbors retained.",
                size=10,
            )
            for ax, (key, subtitle) in zip(axes, keys, strict=True):
                coords = archive[key]
                ax.scatter(*coords.T, c=colors, s=3.5, alpha=0.72, linewidths=0)
                ax.set_aspect("equal", adjustable="datalim")
                ax.set_title(subtitle, weight="bold", fontsize=12, pad=8)
                ax.axis("off")
                score = float(archive[key + "_recall"])
                ax.text(
                    0.5,
                    -0.065,
                    f"Recall@10   {score:.2%}",
                    transform=ax.transAxes,
                    ha="center",
                    fontsize=10,
                )
            markers = [
                Line2D([], [], marker="o", color=c, linestyle="none", label=str(i))
                for i, c in enumerate(PALETTE)
            ]
            fig.legend(
                handles=markers,
                ncol=10,
                loc="lower center",
                frameon=False,
                handletextpad=0.2,
                columnspacing=1.3,
            )
            finish(fig, name)


if __name__ == "__main__":
    plt.rcParams.update(
        {
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#8b9aaa",
            "xtick.color": INK,
            "ytick.color": INK,
            "font.family": "DejaVu Sans",
        }
    )
    compression()
    kernel()
    maps()
    print("Saved six figures.")
