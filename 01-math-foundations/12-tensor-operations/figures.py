"""Make the axis mistakes visible using values checked by the lab."""

import os
from pathlib import Path

import numpy as np
from images import reconstruct
from tensor import Tensor, tensor

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
INK = "#183351"
GOOD = "#00756c"
BAD = "#ab411d"
MUTED = "#445572"


def digits() -> None:
    import matplotlib.pyplot as plt

    _, correct, wrong = reconstruct()
    changed = np.count_nonzero(correct != wrong)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.35))
    fig.subplots_adjust(left=0.035, right=0.965, wspace=0.065, top=0.79, bottom=0.14)
    fig.text(
        0.035,
        0.922,
        "One buffer, two digit grids",
        fontsize=20,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.035,
        0.864,
        "48 scans   /   6 tile rows   /   8 tile columns   /   28 × 28 pixels per tile",
        fontsize=12,
        color=MUTED,
    )
    for ax, image, title, color, note in zip(
        axes,
        [correct, wrong],
        ["Swap axes 1 and 2, then reshape", "Reshape alone"],
        [GOOD, BAD],
        [
            "Every pixel matches the reference grid.",
            f"{changed:,} of {correct.size:,} positions have different values.",
        ],
        strict=True,
    ):
        ax.imshow(image, cmap="gray", interpolation="nearest", vmin=0, vmax=255)
        ax.set_title(title, loc="left", pad=10, color=color, weight="bold", fontsize=13)
        ax.set_axis_off()
        ax.text(0, -0.08, note, transform=ax.transAxes, fontsize=11, color=INK)
    fig.text(
        0.035,
        0.045,
        "Both outputs have shape (168, 224) and the same intensity histogram.",
        color=MUTED,
        fontsize=11,
    )
    fig.savefig(OUT / "digits.png", dpi=152)
    plt.close(fig)


def channels() -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    data = Tensor(range(1, 19), (1, 3, 2, 3))
    scale = tensor([1, 10, 100])
    cols = data * scale
    chans = data * scale.reshape((1, 3, 1, 1))
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.9))
    fig.subplots_adjust(left=0.085, right=0.982, bottom=0.165, top=0.728, wspace=0.15)
    fig.text(
        0.03,
        0.91,
        "Scaling a channel or a column?",
        fontsize=20,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.03,
        0.845,
        "One image   /   3 channels   /   2 rows × 3 columns each   /   scale factors 1, 10, 100",
        fontsize=12,
        color=MUTED,
    )
    fills = {1: "#edf2f8", 10: "#d1ede6", 100: "#fcdec8"}
    for ax, (x, title, color, subtitle) in zip(
        axes,
        [
            (data, "Input", INK, "shape (1, 3, 2, 3)"),
            (cols, "Width scaling", BAD, "scale (3,)"),
            (chans, "Channel scaling", GOOD, "scale (1, 3, 1, 1)"),
        ],
        strict=True,
    ):
        ax.set_xlim(0, 3)
        ax.set_ylim(6.6, 0)
        ax.axis("off")
        ax.text(
            0,
            1.11,
            title,
            transform=ax.transAxes,
            weight="bold",
            color=color,
            fontsize=13,
        )
        ax.text(0, 1.027, subtitle, transform=ax.transAxes, fontsize=11, color=MUTED)
        for c, r, w in np.ndindex(3, 2, 3):
            i = (0, int(c), int(r), int(w))
            value = x[i]
            y = 2.3 * c + r
            selected = i == (0, 1, 0, 2)
            ax.add_patch(
                Rectangle(
                    (w + 0.03, y + 0.04),
                    0.94,
                    0.92,
                    facecolor=fills[value / data[i]],
                    edgecolor=color if selected else "none",
                    linewidth=2.4,
                )
            )
            ax.text(
                w + 0.5,
                y + 0.5,
                f"{value:g}",
                ha="center",
                va="center",
                color=INK,
                weight="bold" if selected else "normal",
                fontsize=14 if selected else 12,
            )
            if ax is axes[0] and not r and not w:
                ax.text(
                    -0.12,
                    y + 1,
                    f"C{c}",
                    ha="right",
                    va="center",
                    weight="bold",
                    color=INK,
                )
    fig.text(
        0.085,
        0.065,
        "At [0, 1, 0, 2] the column selects 100 and the channel selects 10. Both outputs have the same shape.",
        color=INK,
        fontsize=11,
    )
    fig.savefig(OUT / "channels.png", dpi=152)
    plt.close(fig)


if __name__ == "__main__":
    os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache" / "matplotlib")
    os.environ["MPLBACKEND"] = "Agg"
    OUT.mkdir(exist_ok=True)
    digits()
    channels()
    print("Saved digits.png and channels.png.")
