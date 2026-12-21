"""Generate an SVG of the prior and posterior for the ten-request example."""

import math

from inference import BetaRate


def density(x: float, state: BetaRate) -> float:
    """Evaluate a beta density with shapes above one, as used by this plot."""
    a, b = state.alpha, state.beta
    normalizer = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b))
    return normalizer * x ** (a - 1) * (1 - x) ** (b - 1)


def curve(state: BetaRate, color: str, dashed: bool) -> str:
    points = []
    for i in range(501):
        x = i / 500
        y = density(x, state)
        points.append(f"{64+720*x:.2f},{350-75*y:.2f}")
    pattern = ' stroke-dasharray="8 5"' if dashed else ""
    return f'<polyline fill="none" stroke="{color}" stroke-width="3.5"{pattern} points="{" ".join(points)}"/>'


def figure() -> str:
    prior = BetaRate(2, 2)
    posterior = prior.update(7, 3)
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 432" role="img" aria-labelledby="title desc">',
        '<title id="title">Updating a success rate after seven successes and three failures</title>',
        '<desc id="desc">A dashed Beta(2,2) curve peaks at one half. The solid posterior Beta(9,5) peaks at two thirds, with mean 0.643.</desc>',
        '<rect width="840" height="432" fill="#f8fafb" rx="12"/>',
        '<g font-family="Segoe UI, Arial, sans-serif" fill="#16374a" font-size="16">',
        '<text x="28" y="35" font-size="23" font-weight="bold">Seven successes and three failures</text>',
        '<text x="28" y="72">Density</text>',
        '<path d="M230 66h42" stroke="#934823" stroke-width="3.5" stroke-dasharray="8 5"/>',
        '<text x="282" y="72">Prior · Beta(2, 2)</text>',
        '<path d="M492 66h42" stroke="#036f74" stroke-width="3.5"/>',
        '<text x="544" y="72">Posterior · Beta(9, 5)</text>',
    ]
    for tick in range(4):
        y = 350 - 75 * tick
        parts.append(f'<path d="M64 {y}h720" stroke="#d0dbe1"/>')
        parts.append(f'<text x="48" y="{y+6}" text-anchor="end">{tick}</text>')
    for i in range(11):
        x = 64 + 72 * i
        parts.append(f'<text x="{x}" y="378" text-anchor="middle">{i/10:.1f}</text>')
    parts.extend([curve(prior, "#934823", True), curve(posterior, "#036f74", False)])
    peak_x = 64 + 720 * posterior.mode
    peak_y = 350 - 75 * density(posterior.mode, posterior)
    parts.extend(
        [
            f'<path d="M{peak_x:.2f} {peak_y:.2f}V350" stroke="#036f74" stroke-dasharray="4 5"/>',
            f'<circle cx="{peak_x:.2f}" cy="{peak_y:.2f}" r="5" fill="#036f74"/>',
            f'<text x="{peak_x+14:.2f}" y="{peak_y-6:.2f}" font-weight="bold">MAP 0.667</text>',
            '<text x="424" y="411" text-anchor="middle">Possible values of the success probability</text>',
            "</g></svg>",
        ]
    )
    return "\n".join(parts)


if __name__ == "__main__":
    print(figure())
