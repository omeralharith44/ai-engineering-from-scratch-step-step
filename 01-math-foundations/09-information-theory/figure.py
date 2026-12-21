"""Write the cross-entropy curve to stdout as a self-contained SVG."""

from information import cross_entropy, entropy
from main import OBSERVED


def x(rate: float) -> float:
    return 90 + (rate - 0.30) * 1200


def y(loss: float) -> float:
    return 405 - (loss - 0.55) * 660


def cost(rate: float) -> float:
    return cross_entropy(OBSERVED, (rate, 1 - rate))


def figure() -> str:
    floor = entropy(OBSERVED)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 930 495" role="img" aria-labelledby="title desc">',
        '<title id="title">One prediction for ten requests</title>',
        '<desc id="desc">With seven successes and three failures, the minimum mean log loss occurs at 70 percent. The vertical gap at 90 percent is the KL divergence.</desc>',
        '<rect width="930" height="495" fill="#f8fafc" rx="16"/>',
        '<g font-family="Segoe UI, Arial, sans-serif" fill="#142f46" font-size="17">',
        '<text x="42" y="46" font-size="27" font-weight="700">One prediction for ten requests</text>',
        '<text x="42" y="78">Mean log loss in nats per request · 7 successes and 3 failures</text>',
    ]
    for tenth in range(6, 11):
        level = y(tenth / 10)
        svg.extend(
            [
                f'<path d="M90 {level}H870" stroke="#d4dfe8"/>',
                f'<text x="74" y="{level+6}" text-anchor="end">{tenth/10:.1f}</text>',
            ]
        )
    for percent in range(30, 96, 10):
        place = x(percent / 100)
        svg.extend(
            [
                f'<path d="M{place} 405v7" stroke="#637a8c"/>',
                f'<text x="{place}" y="437" text-anchor="middle">{percent}%</text>',
            ]
        )
    points = " ".join(f"{x(i/1000):.2f},{y(cost(i/1000)):.2f}" for i in range(300, 951))
    svg.extend(
        [
            '<path d="M90 405H870" stroke="#637a8c"/>',
            f'<path d="M90 {y(floor):.2f}H870" stroke="#116755" stroke-width="2" stroke-dasharray="7 5"/>',
            f'<polyline points="{points}" fill="none" stroke="#2058ac" stroke-width="4"/>',
            f'<path d="M810 {y(floor):.2f}V{y(cost(0.9)):.2f}" stroke="#a94709" stroke-width="4"/>',
            f'<text transform="translate(835 314) rotate(-90)" fill="#963e0b" text-anchor="middle">KL +{cost(0.9)-floor:.4f}</text>',
            f'<text x="104" y="351" fill="#116755" font-weight="600">Entropy {floor:.4f}</text>',
            '<text x="273" y="175" fill="#2058ac" font-weight="600">Cross-entropy</text>',
            '<path d="M261 170L197 244" stroke="#2058ac" fill="none"/>',
            '<text x="480" y="474" text-anchor="middle">Predicted success probability</text>',
        ]
    )
    for rate in (0.5, 0.7, 0.9):
        cx, cy = x(rate), y(cost(rate))
        color = "#116755" if rate == 0.7 else "#2058ac"
        svg.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="6.5" fill="{color}"/>')
        if rate == 0.7:
            svg.append(
                '<text x="570" y="395" fill="#116755" text-anchor="middle" font-weight="600">Minimum</text>'
            )
        else:
            dx = 13 if rate == 0.5 else -13
            anchor = "start" if rate == 0.5 else "end"
            svg.append(
                f'<text x="{cx+dx:.2f}" y="{cy-12:.2f}" text-anchor="{anchor}" fill="{color}">{cost(rate):.4f}</text>'
            )
    svg.append("</g></svg>")
    return "\n".join(svg)


if __name__ == "__main__":
    print(figure())
