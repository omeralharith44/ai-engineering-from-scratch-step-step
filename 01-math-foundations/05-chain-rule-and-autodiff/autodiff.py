"""First-order scalar autodiff. Each input use has its own local slope."""

from __future__ import annotations

import math
from dataclasses import dataclass


def _finite(number: float) -> float:
    value = float(number)
    if not math.isfinite(value):
        raise ValueError("Expected a finite real number")
    return value


class Value:
    """A number and its incoming edges, with a fresh gradient per backward call."""

    __slots__ = ("_data", "_edges", "grad")

    def __init__(self, data: float, edges: tuple[tuple[Value, float], ...] = ()):
        self._data = _finite(data)
        self._edges = tuple((parent, _finite(slope)) for parent, slope in edges)
        self.grad = 0.0

    @property
    def data(self) -> float:
        return self._data

    def __add__(self, other: Value | float) -> Value:
        if isinstance(other, Value):
            return Value(self.data + other.data, ((self, 1.0), (other, 1.0)))
        return Value(self.data + other, ((self, 1.0),))

    __radd__ = __add__

    def __mul__(self, other: Value | float) -> Value:
        if isinstance(other, Value):
            edges = ((self, other.data), (other, self.data))
            return Value(self.data * other.data, edges)
        return Value(self.data * other, ((self, other),))

    __rmul__ = __mul__

    def __neg__(self) -> Value:
        return self * -1.0

    def __sub__(self, other: Value | float) -> Value:
        return self + (-other)

    def __rsub__(self, other: float) -> Value:
        return (-self) + other

    def __pow__(self, exponent: int | float) -> Value:
        n = _finite(exponent)
        if self.data < 0 and not n.is_integer():
            raise ValueError("Fractional powers require a nonnegative base")
        if self.data == 0 and 0 < n < 1:
            raise ValueError("The slope at zero is not finite")
        slope = 0.0 if n == 0 else n * self.data ** (n - 1)
        return Value(self.data**n, ((self, slope),))

    def __truediv__(self, other: Value | float) -> Value:
        return self * (other**-1 if isinstance(other, Value) else 1.0 / _finite(other))

    def __rtruediv__(self, other: float) -> Value:
        return (self**-1) * other

    def sin(self) -> Value:
        return Value(math.sin(self.data), ((self, math.cos(self.data)),))

    def relu(self) -> Value:
        """Choose zero at the corner, matching the comparison framework."""
        return Value(max(0.0, self.data), ((self, float(self.data > 0)),))

    def tanh(self) -> Value:
        result = math.tanh(self.data)
        return Value(result, ((self, 1 - result * result),))

    def exp(self) -> Value:
        result = math.exp(self.data)
        return Value(result, ((self, result),))

    def log(self) -> Value:
        if self.data <= 0:
            raise ValueError("Logarithm requires a positive input")
        return Value(math.log(self.data), ((self, 1 / self.data),))

    def topological_order(self) -> list[Value]:
        """Iterative postorder puts dependencies first and visits shared nodes once."""
        order = []
        seen = set()
        stack = [(self, False)]
        while stack:
            node, ready = stack.pop()
            if ready:
                order.append(node)
            elif node not in seen:
                seen.add(node)
                stack.append((node, True))
                for parent, _ in reversed(node._edges):
                    stack.append((parent, False))
        return order

    def backward(self, seed: float = 1.0) -> None:
        """Differentiate this scalar. Only nodes reachable from it are reset."""
        seed = _finite(seed)
        order = self.topological_order()
        for node in order:
            node.grad = 0.0
        self.grad = seed
        for node in reversed(order):
            for parent, local_slope in node._edges:
                parent.grad += node.grad * local_slope
                _finite(parent.grad)


@dataclass(frozen=True)
class Dual:
    """A scalar and the rate of change along one chosen input direction."""

    data: float
    tangent: float = 0.0

    def __post_init__(self) -> None:
        _finite(self.data)
        _finite(self.tangent)

    def __add__(self, other: Dual | float) -> Dual:
        if isinstance(other, Dual):
            return Dual(self.data + other.data, self.tangent + other.tangent)
        return Dual(self.data + other, self.tangent)

    __radd__ = __add__

    def __mul__(self, other: Dual | float) -> Dual:
        if isinstance(other, Dual):
            return Dual(
                self.data * other.data,
                self.tangent * other.data + self.data * other.tangent,
            )
        return Dual(self.data * other, self.tangent * other)

    __rmul__ = __mul__

    def __sub__(self, other: Dual | float) -> Dual:
        return self + other * -1

    def sin(self) -> Dual:
        return Dual(math.sin(self.data), math.cos(self.data) * self.tangent)

    def tanh(self) -> Dual:
        result = math.tanh(self.data)
        return Dual(result, (1 - result * result) * self.tangent)
