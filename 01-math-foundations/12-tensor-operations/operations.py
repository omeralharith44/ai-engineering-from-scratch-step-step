"""Small contractions, pooling and a shape trace using only the standard library."""

import math
from string import ascii_letters

from tensor import Shape, Tensor, indices, row_strides


def einsum(expression: str, *inputs: Tensor) -> Tensor:
    """Explicit-output notation with exact label sizes and no ellipses."""
    notation = "".join(expression.split())
    if notation.count("->") != 1:
        raise ValueError("Write the output labels explicitly after one arrow.")
    arguments, output = notation.split("->")
    terms = arguments.split(",")
    if len(terms) != len(inputs):
        raise ValueError("Expected one set of labels per operand.")
    sizes: dict[str, int] = {}
    for labels, x in zip(terms, inputs, strict=True):
        if len(labels) != x.rank:
            raise ValueError(f"Labels '{labels}' do not fit shape {x.shape}.")
        for name, n in zip(labels, x.shape, strict=True):
            if name not in ascii_letters:
                raise ValueError("Each index must be an ASCII letter.")
            if sizes.setdefault(name, n) != n:
                raise ValueError(f"Unequal lengths for label '{name}'.")
    if len(set(output)) != len(output) or not set(output) <= sizes.keys():
        raise ValueError("Output labels must be unique and present in the inputs.")

    shape = tuple(sizes[name] for name in output)
    steps = row_strides(shape)
    result = [0.0] * math.prod(shape)
    # A repeated label uses the same coordinate within and across inputs.
    for coordinates in indices(tuple(sizes.values())):
        at = dict(zip(sizes, coordinates, strict=True))
        term = 1.0
        for labels, x in zip(terms, inputs, strict=True):
            term *= x[tuple(at[name] for name in labels)]
        address = sum(at[name] * step for name, step in zip(output, steps, strict=True))
        result[address] += term
    return Tensor(result, shape)


def pairwise(a: Tensor, b: Tensor) -> Tensor:
    if a.rank != 2 or b.rank != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("Point sets need the same feature dimension.")
    delta = a.unsqueeze(1) - b.unsqueeze(0)
    return (delta * delta).sum(-1).map(math.sqrt)


def masked_mean(x: Tensor, mask: Tensor) -> Tensor:
    """One mean per sequence, ignoring finite padded values."""
    if x.rank != 3 or mask.shape != x.shape[:2]:
        raise ValueError("Expected (batch, time, features) and (batch, time).")
    if any(v not in (0, 1) for v in mask.values()):
        raise ValueError("Use a binary mask.")
    weights = mask.unsqueeze(-1)
    counts = weights.sum(1)
    if any(count == 0 for count in counts.values()):
        raise ValueError("Each sequence needs at least one valid position.")
    return (x * weights).sum(1) / counts


def attention_shapes(
    batch_size: int, seq_len: int, embed_dim: int, num_heads: int
) -> dict[str, Shape]:
    """Predict every stage without allocating activations."""
    b, t, e, h = batch_size, seq_len, embed_dim, num_heads
    if any(type(v) is not int or v <= 0 for v in (b, t, e, h)) or e % h:
        raise ValueError(
            "Use positive lengths with embedding width divisible by heads."
        )
    d = e // h
    return {
        "input": (b, t, e),
        "projection": (b, t, e),
        "split": (b, t, h, d),
        "heads": (b, h, t, d),
        "scores": (b, h, t, t),
        "weights": (b, h, t, t),
        "weighted": (b, h, t, d),
        "restore": (b, t, h, d),
        "merge": (b, t, e),
        "output": (b, t, e),
    }


def attention_trace(
    x: Tensor, weights: tuple[Tensor, ...], heads: int
) -> dict[str, Tensor]:
    """One forward arithmetic check. No model training, masking or position data."""
    if x.rank != 3:
        raise ValueError("Expected (batch, time, embedding).")
    shapes = attention_shapes(*x.shape, heads)
    width = x.shape[-1]
    if len(weights) != 4 or any(w.shape != (width, width) for w in weights):
        raise ValueError("Expected four square projection matrices.")
    trace = {"input": x}
    q, k, v = (einsum("bte,ef->btf", x, w) for w in weights[:3])
    trace["projection"] = q
    trace["split"] = q.reshape(shapes["split"])
    q, k, v = (p.reshape(shapes["split"]).transpose(1, 2) for p in (q, k, v))
    trace["heads"] = q
    scores = einsum("bhtd,bhsd->bhts", q, k) / math.sqrt(q.shape[-1])
    trace["scores"] = scores
    numerators = (scores - scores.max(-1, keepdims=True)).map(math.exp)
    trace["weights"] = numerators / numerators.sum(-1, keepdims=True)
    trace["weighted"] = einsum("bhts,bhsd->bhtd", trace["weights"], v)
    trace["restore"] = trace["weighted"].transpose(1, 2)
    trace["merge"] = trace["restore"].reshape(shapes["merge"])
    trace["output"] = einsum("bte,ef->btf", trace["merge"], weights[3])
    if {name: item.shape for name, item in trace.items()} != shapes:
        raise AssertionError("Trace and shape tracker disagree.")
    return trace
