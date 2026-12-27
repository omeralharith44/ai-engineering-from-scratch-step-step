"""Regenerate the frequency plots and a measured timing comparison."""

import csv
import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path(__file__).resolve().parent / ".cache" / "mpl")
os.environ["MPLBACKEND"] = "Agg"

import matplotlib.pyplot as plt
import numpy as np
from benchmark import measure
from fourier import fft
from main import COUNT, RATE, TAPERS, latency, switches, tone
from spectrum import analyze, stft

OUT = Path(__file__).resolve().parent / "outputs"
INK, TEAL, BLUE, RED, GRID = "#132D43", "#007667", "#275FA8", "#B24722", "#DEE6ED"


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.19, dpi=130)
    plt.close(fig)
    print(name)


def trace() -> None:
    data = latency()
    bins = analyze(data, RATE)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9.5, 5.6), layout="constrained")
    top.set_title("64 latency measurements in four seconds", loc="left")
    top.axhline(100, color=INK, ls="--", lw=1)
    top.plot(np.arange(COUNT) / RATE, data, "o-", ms=4, lw=1.6, color=BLUE)
    top.set(
        xlabel="Time (s)",
        ylabel="Latency (ms)",
        xlim=(-0.05, 4.05),
        ylim=(87, 113),
        yticks=[90, 95, 100, 105, 110],
    )
    bottom.set_title("Oscillations around the 100 ms mean", loc="left")
    for p in bins[1:]:
        if p.amplitude > 1e-9:
            col = TEAL if p.index == 8 else RED
            bottom.bar(p.hz, p.amplitude, width=0.14, color=col)
            bottom.text(
                p.hz + 0.19,
                p.amplitude - 0.2,
                f"Bin {p.index}   ·   {p.hz:g} Hz   ·   {p.amplitude:g} ms",
                color=col,
                va="top",
                weight="bold",
            )
        else:
            bottom.plot(p.hz, 0, ".", color=INK, clip_on=False)
    bottom.set(
        xlabel="Frequency (Hz)",
        ylabel="Amplitude (ms)",
        xlim=(0, 8.12),
        ylim=(0, 9),
        yticks=[0, 2, 4, 6, 8],
    )
    for ax in (top, bottom):
        ax.grid(axis="y", color=GRID)
    save(fig, "latency.png")
    with (OUT / "spectrum.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "bin",
                "hz",
                "real",
                "imaginary",
                "amplitude_ms",
                "cosine_phase_deg",
                "raw_power",
            ]
        )
        for p in bins:
            phase = "" if p.phase_rad is None else f"{np.degrees(p.phase_rad):z.5f}"
            writer.writerow(
                [
                    p.index,
                    p.hz,
                    f"{p.value.real:z.8f}",
                    f"{p.value.imag:z.8f}",
                    f"{p.amplitude:z.8f}",
                    phase,
                    f"{p.raw_power:z.8f}",
                ]
            )


def order() -> None:
    data = switches()
    fig = plt.figure(figsize=(9.7, 5.3), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[0.8, 1])
    top = fig.add_subplot(grid[0, :])
    left, right = (fig.add_subplot(grid[1, j]) for j in range(2))
    top.set_title("The same magnitudes after time reversal", loc="left")
    for x, color, style, label in (
        (data, BLUE, "-", "Forward"),
        (data[::-1], RED, "--", "Reversed"),
    ):
        top.plot(
            np.arange(33) / 4,
            np.abs(fft(x)[:33]),
            style,
            color=color,
            lw=2.3,
            label=label,
        )
    top.set(xlabel="Frequency (Hz)", ylabel="Magnitude", xlim=(0, 8), ylim=(0, 18))
    top.legend(frameon=False)
    top.grid(axis="y", color=GRID)
    for ax, x, label in (
        (left, data, "Forward    2 Hz → 5 Hz"),
        (right, data[::-1], "Reversed    5 Hz → 2 Hz"),
    ):
        power = np.abs(stft(x, 16, 4)).T ** 2
        image = ax.imshow(
            power,
            cmap="viridis",
            origin="lower",
            interpolation="nearest",
            aspect="auto",
            vmin=0,
            vmax=15,
            extent=(-0.125, 3.125, -0.5, 8.5),
        )
        ax.set(
            xticks=[0, 0.5, 1, 1.5, 2, 2.5, 3],
            yticks=[0, 2, 5, 8],
            xlabel="Frame start (s)",
            ylabel="Frequency (Hz)",
        )
        ax.set_title(label, loc="left")
    fig.colorbar(
        image, ax=[left, right], label="Squared magnitude", ticks=[0, 5, 10, 15]
    )
    save(fig, "order.png")


def leakage() -> None:
    data = tone(2.125)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    for ax in (left, right):
        ax.grid(color=GRID)
        ax.set_xlabel("Frequency (Hz)")
        ax.axvline(2.125, color=INK, ls=":", lw=1)
    for name, color, style in zip(
        TAPERS, (BLUE, TEAL, RED, "#805598"), ("-", "--", "-.", ":"), strict=True
    ):
        dense = analyze(data, RATE, taper=name, n_fft=1024)
        hz = [p.hz for p in dense]
        amp = np.array([p.amplitude for p in dense])
        left.plot(hz, amp, ls=style, color=color, label=name.title(), lw=2)
        right.plot(
            hz, 20 * np.log10(np.maximum(amp, 1e-8)), ls=style, color=color, lw=1.6
        )
    left.set_title("A 2.125 Hz tone between bins", loc="left")
    left.set(xlim=(1.1, 3.2), ylim=(-0.02, 1.08), ylabel="Scaled amplitude")
    left.legend(frameon=False, fontsize=9)
    right.set_title("Lower sidelobes, wider peaks", loc="left")
    right.set(xlim=(0, 8), ylim=(-92, 5), ylabel="Amplitude (dB re 1)")
    save(fig, "windows.png")


def timings() -> None:
    rows = measure()
    with (OUT / "timings.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["samples", "dft_ms", "fft_ms", "ratio"])
        for size, direct, fast, ratio in rows:
            writer.writerow([size, f"{direct:.6f}", f"{fast:.6f}", f"{ratio:.4f}"])
            print(
                f"{size} samples | DFT={direct:.3f} ms  FFT={fast:.3f} ms  ratio={ratio:.1f}x"
            )
    fig, ax = plt.subplots(figsize=(7.6, 3.1), layout="constrained")
    labels = [str(row[0]) for row in rows]
    ratios = [row[-1] for row in rows]
    bars = ax.bar(labels, ratios, color=TEAL, width=0.5)
    ax.grid(axis="y", color=GRID)
    ax.bar_label(bars, fmt="%.1fx", padding=4)
    ax.set(xlabel="Samples", ylabel="DFT time / FFT time", ylim=(0, 1.25 * max(ratios)))
    ax.set_title("Pure Python   ·   median of five runs per algorithm", loc="left")
    save(fig, "timing.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": GRID,
            "text.color": INK,
            "axes.titleweight": "bold",
            "axes.labelcolor": INK,
            "axes.axisbelow": True,
            "xtick.color": INK,
            "ytick.color": INK,
            "font.size": 10,
        }
    )
    trace()
    order()
    leakage()
    timings()
