"""Regenerate the lab plots from the arrays saved by experiments.py."""

import os

from experiments import CACHE, LEVELS, RANKS, ROOT, TOPICS

os.environ["MPLCONFIGDIR"] = str(CACHE / "plot")
os.environ["MPLBACKEND"] = "Agg"

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

INK = "#153249"
BLUE = "#175da8"
TEAL = "#007866"
ORANGE = "#b14417"
VIOLET = "#745296"
PALETTE = (BLUE, TEAL, ORANGE, VIOLET)


def save(fig: plt.Figure, name: str) -> None:
    folder = ROOT / "outputs"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / f"{name}.png", dpi=135, facecolor="white")
    plt.close(fig)


def images() -> None:
    with np.load(CACHE / "image.npz") as z:
        raw, u, s, vt = (z[name] for name in ("raw", "u", "s", "vt"))
    fig, axes = plt.subplots(2, 4, figsize=(12.8, 6.6))
    fig.subplots_adjust(
        left=0.026, right=0.974, top=0.807, bottom=0.078, wspace=0.105, hspace=0.47
    )
    fig.text(
        0.03,
        0.923,
        "Rebuilding a single sheet of 48 handwritten digits",
        size=19,
        weight="bold",
    )
    fig.text(
        0.03,
        0.865,
        "Each layer adds one outer product. Errors use all pixels before display clipping.",
        size=11,
    )
    for ax, k in zip(axes.flat, (0, *RANKS)):
        picture = raw if k == 0 else (u[:, :k] * s[:k]) @ vt[:k]
        ax.imshow(picture, cmap="gray_r", vmin=0, vmax=255, interpolation="nearest")
        ax.axis("off")
        ax.set_title(
            "Original" if k == 0 else f"Rank {k}",
            loc="left",
            pad=6,
            weight="bold",
            fontsize=12,
        )
        label = (
            "168 × 224 pixels"
            if k == 0
            else f"Relative error  {np.linalg.norm(raw-picture)/np.linalg.norm(raw.astype(float)):.1%}"
        )
        ax.text(0, -0.113, label, transform=ax.transAxes, fontsize=10)
    ax = axes[-1, -1]
    curve = np.cumsum(s * s) / np.sum(s * s)
    ax.plot(np.arange(1, 101), curve[:100] * 100, color=TEAL, lw=2.5)
    k = int(np.searchsorted(curve, 0.95)) + 1
    ax.scatter(k, curve[k - 1] * 100, color=ORANGE, zorder=3)
    ax.text(k + 3, 82, f"95% at k = {k}", color=ORANGE, fontsize=10)
    ax.set(
        xlim=(0, 100),
        ylim=(35, 105),
        yticks=[40, 60, 80, 100],
        xticks=[0, 25, 50, 75, 100],
    )
    ax.set_title("Energy retained (%)", loc="left", fontsize=12, weight="bold", pad=7)
    ax.set_xlabel("Rank")
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "compression")


def noise() -> None:
    curves = np.load(CACHE / "noise.npy")
    fig, axes = plt.subplots(
        1, 2, figsize=(10.5, 4.4), gridspec_kw={"width_ratios": [1.6, 1]}
    )
    fig.subplots_adjust(left=0.083, right=0.968, top=0.72, bottom=0.16, wspace=0.28)
    fig.text(
        0.034,
        0.9,
        "When keeping more layers makes the estimate worse",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.034,
        0.83,
        "One clean rank-3 matrix, the same noise pattern at four strengths. Dots mark the lowest error.",
        fontsize=10.5,
    )
    best = curves.argmin(axis=1) + 1
    ax = axes[0]
    for curve, k, level, color in zip(curves, best, LEVELS, PALETTE, strict=True):
        ax.plot(np.arange(1, 41), curve, label=f"Noise {level}", lw=2, color=color)
        ax.scatter(k, curve[k - 1], s=40, zorder=4, color=color)
    ax.set(
        xlabel="Kept rank",
        ylabel="Relative error against clean data",
        xticks=[1, 5, 10, 20, 30, 40],
        xlim=(0, 41),
        ylim=(0, 1.53),
    )
    ax.legend(loc="upper left", ncol=2, fontsize=9, frameon=False)
    ax = axes[1]
    ax.bar(list(map(str, LEVELS)), best, color=PALETTE, width=0.57)
    ax.set(
        xlabel="Noise standard deviation",
        ylabel="Rank at minimum error",
        ylim=(0, 3.4),
        yticks=[0, 1, 2, 3],
    )
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
    save(fig, "denoising")


def topics() -> None:
    with np.load(CACHE / "topics.npz") as z:
        scores, labels, values = z["scores"], z["labels"], z["values"]
    fig = plt.figure(figsize=(10.2, 5.0))
    fig.text(
        0.03,
        0.91,
        "Three patterns in a noisy document collection",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.03,
        0.85,
        "100 documents, 50 terms. Colors show the known topic after fitting.",
        fontsize=11,
    )
    ax = fig.add_axes((0.02, 0.11, 0.48, 0.69), projection="3d")
    for i, (topic, marker, color) in enumerate(
        zip(TOPICS, ("o", "^", "s"), PALETTE[:3], strict=True)
    ):
        ax.scatter(
            *scores[labels == i].T,
            label=topic,
            c=color,
            s=23,
            marker=marker,
            depthshade=False,
        )
    ax.view_init(elev=21, azim=40)
    ax.tick_params(labelsize=8, pad=0)
    ax.set(xlabel="Score 1", ylabel="Score 2", zlabel="Score 3")
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, -0.17),
        ncol=3,
        fontsize=9,
        frameon=False,
        columnspacing=1,
        handletextpad=0.25,
    )
    ax = fig.add_axes((0.60, 0.18, 0.36, 0.54))
    ax.bar(np.arange(1, 13), values[:12], color=[TEAL] * 3 + ["#9bb3c7"] * 9)
    ax.set(
        xticks=[1, 2, 3, 4, 6, 8, 10, 12], xlabel="Component", ylabel="Singular value"
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("First 12 singular values", loc="left", fontsize=12, weight="bold")
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
    save(fig, "topics")


def ratings() -> None:
    with np.load(CACHE / "ratings.npz") as z:
        truth, observed, predicted = z["truth"], z["observed"], z["predicted"]
    hidden = np.isnan(observed)
    fig, axes = plt.subplots(1, 3, figsize=(10, 5))
    fig.subplots_adjust(left=0.065, right=0.976, top=0.72, bottom=0.13, wspace=0.25)
    fig.text(
        0.03, 0.905, "Predicting the 20 withheld scores", fontsize=18, weight="bold"
    )
    fig.text(
        0.03,
        0.83,
        "Each row has two hidden scores. The reconstruction also moves some observed scores.",
        fontsize=10,
    )
    cmap = LinearSegmentedColormap.from_list(
        "scores", ["#edf3fa", "#1474a0", "#0a466d"]
    )
    cmap.set_bad("#f5dfbd")
    for ax, grid, caption in zip(
        axes,
        (observed, predicted, truth),
        ("Visible ratings", "Rank-3 estimates", "Original scores"),
        strict=True,
    ):
        ax.imshow(grid, cmap=cmap, vmin=1, vmax=5)
        ax.set_title(caption, fontsize=12, loc="left", weight="bold")
        ax.set(xticks=range(8), yticks=range(10), xlabel="Item")
        ax.tick_params(length=0, labelsize=8)
        for i, j in np.argwhere(hidden):
            value = grid[i, j]
            label = "?" if np.isnan(value) else f"{value:.1f}"
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                fontsize=8.6,
                color="white" if value > 2.35 else INK,
            )
    axes[0].set_ylabel("Row")
    save(fig, "ratings")


def geometry() -> None:
    """Track the same two input directions through the three factors."""
    theta = np.linspace(0, 2 * np.pi, 361)
    circle = np.stack([np.cos(theta), np.sin(theta)])
    v = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
    sigma = np.diag([4, 2])
    a = np.array([[3, 1], [1, 3]])
    transforms = (np.eye(2), v.T, sigma @ v.T, v @ sigma @ v.T)
    np.testing.assert_allclose(transforms[-1] @ circle, a @ circle, atol=1e-12)
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.65))
    fig.subplots_adjust(left=0.027, right=0.973, top=0.76, bottom=0.14, wspace=0.12)
    fig.text(
        0.03, 0.88, "Following one input through three factors", size=17, weight="bold"
    )
    titles = ("Unit circle", "1   Align with Vᵀ", "2   Stretch by Σ", "3   Turn with U")
    for i, (ax, t, title) in enumerate(zip(axes, transforms, titles, strict=True)):
        limit = 1.35 if i < 2 else 4.5
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
        ax.axhline(0, color="#bacbd6", lw=1)
        ax.axvline(0, color="#bacbd6", lw=1)
        ax.plot(*(t @ circle), color=TEAL, lw=2)
        for axis in (t @ v).T:
            ax.plot(*np.outer(axis, [-1, 1]), ls="--", color=INK, alpha=0.6, lw=1)
        x, y = t[:, 0]
        ax.plot([0, x], [0, y], color=ORANGE, lw=2)
        ax.scatter(x, y, s=40, color=ORANGE, zorder=4)
        ax.set_title(title, fontsize=11, weight="bold")
        ax.text(
            0.5,
            -0.07,
            f"({x:.2f}, {y:.2f})",
            transform=ax.transAxes,
            ha="center",
            color=ORANGE,
        )
        ax.axis("off")
    fig.text(
        0.03,
        0.021,
        "The orange point starts at (1, 0). Dashed axes follow the singular directions. Panels 3 and 4 use a wider scale.",
        size=9,
    )
    save(fig, "geometry")


if __name__ == "__main__":
    plt.rcParams.update(
        {
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#7c93a5",
            "xtick.color": INK,
            "ytick.color": INK,
            "font.family": "DejaVu Sans",
        }
    )
    geometry()
    images()
    noise()
    topics()
    ratings()
    print("Saved geometry, compression, denoising, topics and ratings figures.")
