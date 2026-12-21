"""Print an SVG of simulated means. Each panel uses the same axes."""

from statistics import pstdev

from main import REPEATS, SEED, SIZES
from sampling import sample_means

BINS = 40


def panel(size: int, left: int, top: int) -> list[str]:
    samples = sample_means(size, REPEATS, SEED)
    counts = [0] * BINS
    for mean in samples:
        counts[min(int(mean * BINS), BINS - 1)] += 1
    # A bin is 1/40 wide. Its area is count / REPEATS.
    parts = [
        f'<g transform="translate({left},{top})">',
        f'<text y="-16" font-size="20" font-weight="bold">n = {size}</text>',
        f'<text x="360" y="-16" text-anchor="end">SD {pstdev(samples):.4f}</text>',
    ]
    for tick in (0, 1, 4, 8):
        y = (8 - tick) * 20
        parts.append(f'<path stroke="#d6e0e7" d="M0 {y}h360"/>')
        parts.append(f'<text x="-10" y="{y+5}" text-anchor="end">{tick}</text>')
    for i, count in enumerate(counts):
        height = count * BINS / REPEATS * 20
        parts.append(
            f'<rect x="{9*i}" y="{160-height:.2f}" width="8" height="{height:.2f}" fill="#127976"/>'
        )
    parts.append(
        '<path stroke="#973e10" stroke-width="2" stroke-dasharray="4 4" d="M180 0v160"/>'
    )
    for x, label in ((0, "0"), (180, "0.5"), (360, "1")):
        parts.append(f'<text x="{x}" y="181" text-anchor="middle">{label}</text>')
    return parts + ["</g>"]


def figure() -> str:
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 580" role="img" aria-labelledby="title desc">',
        '<title id="title">Means of independent uniform draws</title>',
        '<desc id="desc">As batch size increases from 1 to 30, the density changes from flat to bell-shaped and concentrates near 0.5. Axes are identical across panels.</desc>',
        '<rect width="880" height="580" rx="12" fill="#f7fafc"/>',
        '<g font-family="Segoe UI, Arial, sans-serif" font-size="16" fill="#183448">',
        '<text x="28" y="36" font-size="24" font-weight="bold">How batch size changes the distribution of means</text>',
        '<text x="28" y="64">10,000 batches per panel. Batch mean runs across and density runs up.</text>',
        '<path stroke="#973e10" stroke-width="2" stroke-dasharray="4 4" d="M705 59h27"/>',
        '<text x="740" y="64">Mean 0.5</text>',
    ]
    for i, size in enumerate(SIZES):
        parts.extend(panel(size, 54 + 430 * (i % 2), 126 + 242 * (i // 2)))
    return "\n".join(parts + ["</g>", "</svg>"])


if __name__ == "__main__":
    print(figure())
