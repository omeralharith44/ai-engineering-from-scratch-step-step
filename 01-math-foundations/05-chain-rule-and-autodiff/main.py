"""Trace the chain rule, audit shared paths and fit the four XOR rows."""

import argparse
import math

from autodiff import Dual, Value
from network import (
    LINE,
    XOR,
    differentiate,
    initial_parameters,
    line_loss,
    numerical_gradient,
    predict,
    train,
    xor_loss,
)


def trace_line() -> None:
    w, b = Value(1.0), Value(4.0)
    errors = [w * x + b - y for x, y in LINE]
    first, second = errors
    loss = (first * first + second * second) * 0.5
    loss.backward()
    print(f"Lesson 04 | w={w.data:g} b={b.data:g} mean loss={loss.data:g}")
    for (x, _), error in zip(LINE, errors, strict=True):
        print(
            f"x={x:g} | error={error.data:g} dL/dr={error.grad:g} dw contribution={error.grad*x:g} db contribution={error.grad:g}"
        )
    print(f"Reverse | dw={w.grad:g} db={b.grad:g}")
    dw = line_loss(Dual(1, 1), Dual(4, 0)).tangent
    db = line_loss(Dual(1, 0), Dual(4, 1)).tangent
    print(f"Forward | dw={dw:g} db={db:g}")
    estimates = numerical_gradient(lambda p: line_loss(*p), (1.0, 4.0))
    print(f"Central | dw={estimates[0]:.6f} db={estimates[1]:.6f}")
    new = (w.data - 0.05 * w.grad, b.data - 0.05 * b.grad)
    print(
        f"After update | w={new[0]:g} b={new[1]:g} mean loss={line_loss(*map(Value,new)).data:.2f}"
    )


def trace_operations() -> None:
    x = Value(2)
    y = (x * x).sin()
    y.backward()
    dual = Dual(2, 1)
    print(
        f"sin(x*x) at 2 | value={y.data:.6f} reverse={x.grad:.6f} forward={(dual*dual).sin().tangent:.6f}"
    )
    x = Value(3)
    result = x * x + x
    result.backward()
    print(f"Shared x | x={x.data:g} value={result.data:g} gradient={x.grad:g}")
    for bias in (0.1, 2.5):
        point = (0.5, -1.5, 3.0, 2.0, bias)
        output, grads = differentiate(
            lambda p: (p[0] * p[2] + p[1] * p[3] + p[4]).relu(), point
        )
        print(f"ReLU | bias={bias:g} output={output:g} gradients={grads}")
    for v in (0, 2):
        x = Value(v)
        x.tanh().backward()
        print(f"tanh at {v} | slope={x.grad:.6f}")
    x = Value(2)
    (x**3).backward()
    print(f"Cube at 2 | slope={x.grad:g}")


def trace_network() -> None:
    start = initial_parameters()
    _, slopes = differentiate(xor_loss, start)
    central = numerical_gradient(xor_loss, start)
    diff = max(abs(a - b) for a, b in zip(slopes, central, strict=True))
    if not math.isfinite(diff) or diff > 1e-7:
        raise ArithmeticError("Network gradient check failed")
    print(f"XOR | {len(start)} initial gradients | max absolute difference={diff:.2e}")
    for state in train():
        if state.step in (0, 20, 60, 100):
            print(f"step={state.step:3d} | mean loss={state.loss:.6f}")
    correct = 0
    for (inputs, label), score in zip(XOR, predict(state.parameters), strict=True):
        print(f"input={inputs} target={label:+d} score={score:+.4f}")
        correct += score * label > 0
    print(f"Correct signs on training rows = {correct}/{len(XOR)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--details",
        action="store_true",
        help="Trace individual operations and forward mode",
    )
    args = parser.parse_args()
    trace_line()
    if args.details:
        trace_operations()
    trace_network()
