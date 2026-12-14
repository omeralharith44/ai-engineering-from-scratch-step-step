"""Show how a locally correct slope can still produce a bad update."""

import argparse
import math

from calculus import (
    curvature,
    derivative,
    gradient,
    hessian_2d,
    jacobian,
    midpoint_integral,
    second_derivative,
    taylor,
)
from model import (
    RATE,
    SAMPLES,
    START,
    binary_loss,
    descend,
    mse_and_gradient,
    sigmoid,
    single_loss,
    update,
)


def one_weight() -> None:
    weight = 1.0
    slope = 18 * (weight - 2)
    print(
        f"One free weight | w={weight:g} prediction={3*weight+4:g} target=10 loss={single_loss(weight):g}"
    )
    print(f"Slope | formula={slope:g} central={derivative(single_loss, weight):.6f}")
    first, second = taylor(single_loss(weight), slope, 18, 0.01)
    print(
        f"At w=1.01 | tangent={first:.4f} quadratic={second:.4f} actual={single_loss(1.01):.4f}"
    )
    for rate in (RATE, 0.10, 0.15):
        (new,) = update((weight,), (slope,), rate)
        print(f"rate={rate:.2f} | w={new:.2f} loss={single_loss(new):.4f}")


def fit_line() -> None:
    print("Trainable line | x=1 and x=3")
    loss, slopes = mse_and_gradient(START)
    check = gradient(lambda p: mse_and_gradient(p)[0], START)
    print(f"Gradient | formula={slopes} central=({check[0]:.6f}, {check[1]:.6f})")
    for batch in (SAMPLES, SAMPLES * 2):
        _, mean = mse_and_gradient(START, batch)
        summed = tuple(g * len(batch) for g in mean)
        correct = update(START, mean, RATE)
        wrong = update(START, summed, RATE)
        print(
            f"rows={len(batch)} | initial={loss:.2f} mean step={mse_and_gradient(correct, batch)[0]:.2f} sum step={mse_and_gradient(wrong, batch)[0]:.2f}"
        )

    point = START
    for step in range(601):
        loss, slopes = mse_and_gradient(point)
        if step in (0, 1, 10, 100, 600):
            print(f"step={step:3d} | w={point[0]:.6f} b={point[1]:.6f} mse={loss:.6e}")
        if step < 600:
            point = update(point, slopes, RATE)
    print(f"Unused input x=2 | predicted={2*point[0]+point[1]:.6f} target=8")


def steps_to_small_slope(momentum: float) -> int:
    """Compare two runs on x^4 - 3x^2 with the same start, rate and stopping rule."""
    x, velocity = 0.5, 0.0
    for step in range(2001):
        slope = 4 * x**3 - 6 * x
        if abs(slope) < 1e-6 and 12 * x * x - 6 > 0:
            return step
        velocity = momentum * velocity - 0.02 * slope
        x += velocity
    raise RuntimeError("No local minimum reached within the step budget")


def more_checks() -> None:
    print("Function | central vs formula at x=2")
    cases = (
        ("square", lambda x: x * x, 4.0),
        ("cube", lambda x: x**3, 12.0),
        ("sin", math.sin, math.cos(2)),
        ("exp", math.exp, math.exp(2)),
        ("log", math.log, 0.5),
        ("inverse", lambda x: 1 / x, -0.25),
        ("sigmoid", sigmoid, sigmoid(2) * (1 - sigmoid(2))),
    )
    for name, f, exact in cases:
        print(f"{name:8s} | {derivative(f, 2.0):.7f} vs {exact:.7f}")
    print(f"Second derivative of cube at 2 | {second_derivative(lambda x: x**3,2):.6f}")
    for h in (0.1, 1e-5, 1e-14):
        print(
            f"exp at 2 | h={h:g} error={abs(derivative(math.exp,2,h)-math.exp(2)):.2e}"
        )
    print(f"Corner of abs at 0 | left=-1 right=1 central={derivative(abs,0):g}")
    for label in (0, 1):
        value, exact = binary_loss(0.0, label)
        numeric = derivative(lambda z: binary_loss(z, label)[0], 0.0)
        print(
            f"BCE | score=0 label={label} loss={value:.6f} slope={exact:g} central={numeric:.6f}"
        )
    mixed = gradient(lambda p: p[0] ** 2 + 3 * p[0] * p[1] + p[1] ** 2, (1, 2))
    print(f"Mixed gradient at (1, 2) | ({mixed[0]:.4f}, {mixed[1]:.4f})")
    jac = jacobian(lambda p: (p[0] + p[1], 2 * p[0] - p[1]), (3, 4))
    print("Layer Jacobian |", tuple(tuple(round(t, 5) for t in row) for row in jac))
    single = descend(lambda p: (2 * p[0],), (5.0,), 0.1, 20)
    print(f"Square after 20 steps | x={single[0]:.6f}")
    for center in ((0, 0), (3, -1)):

        def bowl(p):
            return (p[0] - center[0]) ** 2 + (p[1] - center[1]) ** 2

        start = (4.0, 3.0) if center == (0, 0) else (0.0, 0.0)
        end = descend(lambda p: gradient(bowl, p), start, 0.1, 80)
        print(f"Bowl at {center} | after 80 steps ({end[0]:.6f}, {end[1]:.6f})")
    for name, f, at in (
        ("bowl", lambda p: p[0] ** 2 + p[1] ** 2, (0, 0)),
        ("saddle", lambda p: p[0] ** 2 - p[1] ** 2, (0, 0)),
        ("flat", lambda p: p[0] ** 4 + p[1] ** 2, (0, 0)),
        ("line MSE", lambda p: mse_and_gradient(p)[0], (2, 4)),
        (
            "narrow valley",
            lambda p: (1 - p[0]) ** 2 + 100 * (p[1] - p[0] ** 2) ** 2,
            (1, 1),
        ),
    ):
        hessian = hessian_2d(f, at, h=1e-4)
        (low, high), kind = curvature(hessian)
        print(f"{name} | eigenvalues=({low:.4f}, {high:.4f}) {kind}")
    for shift in (0.1, 1.0):
        first, second = taylor(math.e, math.e, math.e, shift)
        print(
            f"exp(1+{shift}) | first={first:.6f} second={second:.6f} actual={math.exp(1+shift):.6f}"
        )
    area = midpoint_integral(lambda x: 2 * x, 0, 0.5, 100)
    print(f"Area under 2x on [0, 0.5] | {area:.6f}")
    for coefficient in (0.0, 0.5):
        print(
            f"Quartic | momentum={coefficient:g} steps={steps_to_small_slope(coefficient)}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--details", action="store_true", help="Include derivative and curvature checks"
    )
    args = parser.parse_args()
    one_weight()
    fit_line()
    if args.details:
        more_checks()
