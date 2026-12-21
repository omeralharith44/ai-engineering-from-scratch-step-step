"""Dense read-only tensors with explicit shape and element strides."""

import math
import operator
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from itertools import product

Shape = tuple[int, ...]
Axes = int | Shape | None


def dimensions(shape: Shape) -> None:
    if type(shape) is not tuple or any(type(n) is not int or n < 0 for n in shape):
        raise ValueError("Expected a tuple of nonnegative integer lengths.")


def axis_index(axis: int, rank: int) -> int:
    if type(axis) is not int or not -rank <= axis < rank:
        raise ValueError(f"Axis {axis} outside rank {rank}.")
    return axis % rank


def indices(shape: Shape) -> Iterator[Shape]:
    """Row-major coordinates. A scalar has one coordinate, the empty tuple."""
    if 0 not in shape:
        yield from product(*(range(n) for n in shape))


def row_strides(shape: Shape) -> Shape:
    step = 1
    result = []
    for length in reversed(shape):
        result.append(step)
        step *= length
    return tuple(reversed(result))


def infer_shape(shape: Shape, size: int) -> Shape:
    if type(shape) is not tuple or any(type(n) is not int or n < -1 for n in shape):
        raise ValueError("Use nonnegative dimensions and at most one -1.")
    if shape.count(-1) > 1:
        raise ValueError("Only one length can be inferred.")
    known = math.prod(n for n in shape if n != -1)
    if -1 in shape:
        if known == 0 or size % known:
            raise ValueError(f"Cannot uniquely infer {shape} for {size} elements.")
        return tuple(size // known if n == -1 else n for n in shape)
    if known != size:
        raise ValueError(f"Cannot fit {size} elements into shape {shape}.")
    return shape


def broadcast_shape(left: Shape, right: Shape) -> Shape:
    dimensions(left)
    dimensions(right)
    rank = max(len(left), len(right))
    a = (1,) * (rank - len(left)) + left
    b = (1,) * (rank - len(right)) + right
    shape = []
    for axis, (x, y) in enumerate(zip(a, b, strict=True)):
        if x != y and x != 1 and y != 1:
            raise ValueError(f"Cannot broadcast {left} and {right} at axis {axis}.")
        shape.append(y if x == 1 else x)
    return tuple(shape)


@dataclass(frozen=True, slots=True, init=False, eq=False)
class Tensor:
    """Construct from flat numbers and a shape. Views reuse the original tuple."""

    storage: tuple[float, ...]
    shape: Shape
    strides: Shape

    def __init__(self, values: Iterable[float], shape: Shape):
        dimensions(shape)
        data = tuple(map(float, values))
        if len(data) != math.prod(shape):
            raise ValueError(f"Cannot fit {len(data)} values into {shape}.")
        object.__setattr__(self, "storage", data)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "strides", row_strides(shape))

    def _view(self, shape: Shape, strides: Shape) -> "Tensor":
        # Only the operations below create views, so arbitrary strides are private.
        result = object.__new__(Tensor)
        object.__setattr__(result, "storage", self.storage)
        object.__setattr__(result, "shape", shape)
        object.__setattr__(result, "strides", strides)
        return result

    @property
    def rank(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    @property
    def contiguous(self) -> bool:
        if not self.size:
            return True
        expected = 1
        for length, step in zip(self.shape[::-1], self.strides[::-1], strict=True):
            if length > 1 and step != expected:
                return False
            expected *= length
        return True

    def offset(self, index: Shape) -> int:
        if len(index) != self.rank:
            raise IndexError(f"Expected {self.rank} indices.")
        position = 0
        for i, length, step in zip(index, self.shape, self.strides, strict=True):
            if type(i) is not int or not -length <= i < length:
                raise IndexError(f"Index {i} outside axis of length {length}.")
            position += (i % length) * step
        return position

    def __getitem__(self, key: int | Shape) -> float:
        index = key if isinstance(key, tuple) else (key,)
        return self.storage[self.offset(index)]

    def values(self) -> Iterator[float]:
        for index in indices(self.shape):
            yield self[index]

    def reshape(self, shape: Shape) -> "Tensor":
        target = infer_shape(shape, self.size)
        if target == self.shape:
            return self
        if self.contiguous:
            return self._view(target, row_strides(target))
        # Read in logical order. Reusing the old buffer here would reorder values.
        return Tensor(self.values(), target)

    def flatten(self, start: int = 0, end: int = -1) -> "Tensor":
        if self.rank == 0 and start in (-1, 0) and end in (-1, 0):
            return self.reshape((1,))
        first = axis_index(start, self.rank)
        stop = axis_index(end, self.rank) + 1
        if first >= stop:
            raise ValueError("Flatten needs an ordered range of axes.")
        length = math.prod(self.shape[first:stop])
        return self.reshape(self.shape[:first] + (length,) + self.shape[stop:])

    def permute(self, order: Shape) -> "Tensor":
        axes = tuple(axis_index(a, self.rank) for a in order)
        if len(axes) != self.rank or len(set(axes)) != self.rank:
            raise ValueError("Every axis must occur exactly once.")
        return self._view(
            tuple(self.shape[a] for a in axes),
            tuple(self.strides[a] for a in axes),
        )

    def transpose(self, first: int, second: int) -> "Tensor":
        i, j = axis_index(first, self.rank), axis_index(second, self.rank)
        order = list(range(self.rank))
        order[i], order[j] = order[j], order[i]
        return self.permute(tuple(order))

    def unsqueeze(self, axis: int) -> "Tensor":
        i = axis_index(axis, self.rank + 1)
        step = self.shape[i] * self.strides[i] if i < self.rank else 1
        return self._view(
            self.shape[:i] + (1,) + self.shape[i:],
            self.strides[:i] + (step,) + self.strides[i:],
        )

    def squeeze(self, axis: int | None = None) -> "Tensor":
        target = None if axis is None else axis_index(axis, self.rank)
        keep = [
            i
            for i, n in enumerate(self.shape)
            if n != 1 or (target is not None and i != target)
        ]
        return self._view(
            tuple(self.shape[i] for i in keep), tuple(self.strides[i] for i in keep)
        )

    def broadcast_to(self, target: Shape) -> "Tensor":
        if broadcast_shape(self.shape, target) != target:
            raise ValueError(f"Cannot expand {self.shape} into {target}.")
        pad = len(target) - self.rank
        steps = tuple(
            step if original == requested else 0
            for original, requested, step in zip(
                self.shape, target[pad:], self.strides, strict=True
            )
        )
        return self._view(target, (0,) * pad + steps)

    def _binary(
        self, other: "Tensor | float", op: Callable[[float, float], float]
    ) -> "Tensor":
        b = other if isinstance(other, Tensor) else Tensor([other], ())
        target = broadcast_shape(self.shape, b.shape)
        left, right = self.broadcast_to(target), b.broadcast_to(target)
        return Tensor((op(left[i], right[i]) for i in indices(target)), target)

    def __add__(self, other: "Tensor | float") -> "Tensor":
        return self._binary(other, operator.add)

    def __sub__(self, other: "Tensor | float") -> "Tensor":
        return self._binary(other, operator.sub)

    def __mul__(self, other: "Tensor | float") -> "Tensor":
        return self._binary(other, operator.mul)

    def __truediv__(self, other: "Tensor | float") -> "Tensor":
        return self._binary(other, operator.truediv)

    def map(self, function: Callable[[float], float]) -> "Tensor":
        return Tensor(map(function, self.values()), self.shape)

    def _reduce(self, axis: Axes, keepdims: bool, kind: str) -> "Tensor":
        raw = tuple(range(self.rank)) if axis is None else axis
        if isinstance(raw, int):
            raw = (raw,)
        axes = {axis_index(a, self.rank) for a in raw}
        if len(axes) != len(raw):
            raise ValueError("Reduction axes must be unique.")
        count = math.prod(self.shape[i] for i in axes)
        if count == 0 and kind != "sum":
            raise ValueError(f"Cannot take {kind} of an empty group.")
        kept = tuple(i for i in range(self.rank) if i not in axes)
        shape = tuple(self.shape[i] for i in kept)
        steps = row_strides(shape)
        buffer = [-math.inf if kind == "max" else 0.0] * math.prod(shape)
        for index in indices(self.shape):
            out = sum(index[i] * step for i, step in zip(kept, steps, strict=True))
            value = self[index]
            if kind == "max":
                buffer[out] = value if math.isnan(value) else max(buffer[out], value)
            else:
                buffer[out] += value
        if kind == "mean":
            buffer = [x / count for x in buffer]
        if keepdims:
            shape = tuple(1 if i in axes else n for i, n in enumerate(self.shape))
        return Tensor(buffer, shape)

    def sum(self, axis: Axes = None, keepdims: bool = False) -> "Tensor":
        return self._reduce(axis, keepdims, "sum")

    def mean(self, axis: Axes = None, keepdims: bool = False) -> "Tensor":
        return self._reduce(axis, keepdims, "mean")

    def max(self, axis: Axes = None, keepdims: bool = False) -> "Tensor":
        return self._reduce(axis, keepdims, "max")


def tensor(data: object) -> Tensor:
    """Infer a rectangular shape from nested lists, tuples or a scalar."""
    flat = []

    def visit(item: object) -> Shape:
        if isinstance(item, (list, tuple)):
            if not item:
                return (0,)
            child = visit(item[0])
            for part in item[1:]:
                if visit(part) != child:
                    raise ValueError("Ragged input has no rectangular shape.")
            return (len(item),) + child
        if not isinstance(item, (int, float)):
            raise TypeError("Expected numbers, lists or tuples.")
        flat.append(float(item))
        return ()

    shape = visit(data)
    return Tensor(flat, shape)
