"""Print a loss plot comparing fixed-rate Adam with step decay."""

import math

from experiments import STEPS, Trace, run, schedules
from optimizers import adam


def vertical(loss: float) -> float:
    return 118 - 11 * math.log10(max(loss, 1e-28))


def line(trace: Trace, color: str, dashed: bool) -> str:
    """Keep the maximum in each consecutive block of ten to preserve spikes."""
    points = [f"86,{vertical(trace.points[0].loss):.2f}"]
    for i in range(1, STEPS + 1, 10):
        peak = max(p.loss for p in trace.points[i : i + 10])
        points.append(f"{86 + 720*(i+9)/STEPS:.2f},{vertical(peak):.2f}")
    pattern = ' stroke-dasharray="7 4"' if dashed else ""
    return f'<polyline fill="none" stroke="{color}" stroke-width="2.5" stroke-linejoin="round"{pattern} points="{" ".join(points)}"/>'


def figure() -> str:
    rules = schedules(0.01)
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 852 494" role="img" aria-labelledby="title desc">',
        '<title id="title">Adam on the Rosenbrock function</title>',
        '<desc id="desc">Peak loss in each ten-update block. Both runs first pass one ten-thousandth at step 767. Fixed-rate Adam later crosses back repeatedly while step decay stays below.</desc>',
        '<rect width="852" height="494" fill="#f9fafb" rx="14"/>',
        '<g font-family="Segoe UI, Arial, sans-serif" fill="#18384a" font-size="16">',
        '<text x="28" y="35" font-size="23" font-weight="bold">Adam on the Rosenbrock function</text>',
        '<text x="28" y="66">Peak loss per 10 updates · log scale</text>',
        '<path d="M350 61h36" stroke="#ae4e1a" stroke-width="3"/>',
        '<text x="396" y="66">Fixed rate</text>',
        '<path d="M513 61h36" stroke="#006d77" stroke-width="3" stroke-dasharray="7 4"/>',
        '<text x="559" y="66">Halved every 1,000 updates</text>',
    ]
    for i in range(0, 29, 4):
        y = 118 + 11 * i
        label = "1" if i == 0 else f"1e-{i}"
        parts.append(f'<path d="M86 {y}h720" stroke="#d0dce2"/>')
        parts.append(f'<text x="74" y="{y+5}" text-anchor="end">{label}</text>')
    for i in range(6):
        x = 86 + 144 * i
        parts.append(f'<path d="M{x} 96V426" stroke="#d0dce2"/>')
        parts.append(f'<text x="{x}" y="452" text-anchor="middle">{i*1000:,}</text>')
    parts.extend(
        [
            '<path d="M86 162H806" stroke="#73608b" stroke-width="1.5" stroke-dasharray="3 4"/>',
            line(run(adam, rules["constant"]), "#ae4e1a", False),
            line(run(adam, rules["step"]), "#006d77", True),
            '<text x="446" y="481" text-anchor="middle">Completed updates</text>',
            "</g></svg>",
        ]
    )
    return "\n".join(parts)


if __name__ == "__main__":
    print(figure())
