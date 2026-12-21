"""The previous line fit and a 2-4-1 network built entirely from scalar operations."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from random import Random
from typing import TypeVar

from autodiff import Dual, Value

Scalar = TypeVar("Scalar", Value, Dual)
Point = tuple[float, ...]
Nodes = tuple[Value, ...]
Objective = Callable[[Nodes], Value]

LINE = ((1.0, 6.0), (3.0, 10.0))
XOR = (((0, 0), -1), ((0, 1), 1), ((1, 0), 1), ((1, 1), -1))
RATE = 0.2


def line_loss(weight: Scalar, bias: Scalar) -> Scalar:
    """One expression for both differentiation modes. Use a repeated operand."""
    first, second = (weight * x + bias - target for x, target in LINE)
    return (first * first + second * second) * 0.5


def differentiate(objective: Objective, point: Point) -> tuple[float, Point]:
    inputs = tuple(Value(number) for number in point)
    loss = objective(inputs)
    loss.backward()
    return loss.data, tuple(x.grad for x in inputs)


def numerical_gradient(objective: Objective, point: Point, h: float = 1e-5) -> Point:
    """Compare nearby forward evaluations without reading any gradient fields."""
    if not point or not math.isfinite(h) or h <= 0:
        raise ValueError("Use a nonempty point and a finite positive step")
    slopes = []
    for i, x in enumerate(point):
        lo, hi = x - h, x + h
        if not lo < x < hi:
            raise ValueError("The step is too small to change the coordinate")

        def evaluate(probe: float) -> float:
            values = point[:i] + (probe,) + point[i + 1 :]
            return objective(tuple(Value(v) for v in values)).data

        slopes.append((evaluate(hi) - evaluate(lo)) / (hi - lo))
    return tuple(slopes)


@dataclass(frozen=True)
class Neuron:
    weights: Nodes
    bias: Value

    def __call__(self, inputs: tuple[float | Value, ...]) -> Value:
        total = self.bias
        for weight, x in zip(self.weights, inputs, strict=True):
            total = total + weight * x
        return total.tanh()


@dataclass(frozen=True)
class MLP:
    """Four hidden neurons feed a single output neuron."""

    hidden: tuple[Neuron, ...]
    output: Neuron

    @classmethod
    def from_nodes(cls, nodes: Nodes) -> MLP:
        if len(nodes) != 17:
            raise ValueError("The 2-4-1 network requires 17 parameters")
        hidden = tuple(Neuron(nodes[i : i + 2], nodes[i + 2]) for i in range(0, 12, 3))
        return cls(hidden, Neuron(nodes[12:16], nodes[16]))

    def __call__(self, inputs: Point) -> Value:
        features = tuple(unit(inputs) for unit in self.hidden)
        return self.output(features)


def initial_parameters(seed: int = 42) -> Point:
    """Private generator keeps other experiments independent."""
    rng = Random(seed)
    numbers = []
    for count in (2, 2, 2, 2, 4):
        numbers.extend(rng.uniform(-1, 1) for _ in range(count))
        numbers.append(0.0)
    return tuple(numbers)


def xor_loss(nodes: Nodes) -> Value:
    model = MLP.from_nodes(nodes)
    errors = [(model(inputs) - label) ** 2 for inputs, label in XOR]
    return sum(errors[1:], errors[0]) / len(errors)


def predict(point: Point) -> Point:
    model = MLP.from_nodes(tuple(Value(v) for v in point))
    return tuple(model(x).data for x, _ in XOR)


@dataclass(frozen=True)
class State:
    step: int
    parameters: Point
    loss: float
    gradient: Point


def train(steps: int = 100, rate: float = RATE, seed: int = 42) -> Iterator[State]:
    """Yield aligned snapshots, including the initial and final states."""
    if steps < 0 or not math.isfinite(rate) or rate <= 0:
        raise ValueError("Use nonnegative steps and a finite positive rate")
    parameters = initial_parameters(seed)
    for step in range(steps + 1):
        loss, slopes = differentiate(xor_loss, parameters)
        yield State(step, parameters, loss, slopes)
        if step < steps:
            parameters = tuple(
                p - rate * g for p, g in zip(parameters, slopes, strict=True)
            )
