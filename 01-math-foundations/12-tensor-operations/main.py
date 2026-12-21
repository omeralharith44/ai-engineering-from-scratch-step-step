"""Trace a wrong reduction, two views of the same data and a batched product."""

from operations import attention_shapes, einsum, masked_mean, pairwise
from tensor import Tensor, tensor


def tickets() -> None:
    scores = tensor([[0.8], [0.2]])
    labels = tensor([1, 0])
    for name, predicted in (("All pairs", scores), ("Aligned", scores.squeeze(-1))):
        errors = predicted - labels
        mse = (errors * errors).mean()[()]
        print(f"{name}: error shape={errors.shape}  MSE={mse:.2f}")


def layout() -> None:
    x = Tensor(range(1, 7), (2, 3))
    for name, view in (
        ("Input", x),
        ("Reshape", x.reshape((3, 2))),
        ("Transpose", x.transpose(0, 1)),
    ):
        print(
            f"{name}: shape={view.shape}  strides={view.strides}  "
            f"shared={view.storage is x.storage}  [1, 0]={view[1, 0]:g}"
        )
        print(tuple(int(v) for v in view.values()))
    y = x.transpose(0, 1).flatten()
    print(f"Flatten transposed: shared={y.storage is x.storage}")
    batch = Tensor(range(24), (2, 3, 4))
    restored = batch.reshape((6, 4)).reshape((-1,)).reshape(batch.shape)
    if tuple(restored.values()) != tuple(batch.values()):
        raise AssertionError("Reshape changed values.")
    print(
        f"Round trip: {restored.shape}  strides={restored.strides}  "
        f"[1, 2, 3]={restored[1, 2, 3]:g}"
    )


def axes() -> None:
    x = Tensor(range(1, 19), (1, 3, 2, 3))
    factors = tensor([1, 10, 100])
    columns = x * factors
    channels = x * factors.reshape((1, 3, 1, 1))
    print(
        f"Both images: {channels.shape}  at [0, 1, 0, 2] input={x[0,1,0,2]:g}  "
        f"width={columns[0,1,0,2]:g}  channel={channels[0,1,0,2]:g}"
    )
    print("Channel means:", tuple(channels.mean((2, 3)).values()))
    a = tensor([1, 2, 3]).unsqueeze(1)
    b = tensor([10, 20, 30, 40]).unsqueeze(0)
    print(f"Grid: {a.shape} + {b.shape} -> {(a+b).shape}  last={(a+b)[2,3]:g}")
    distances = pairwise(tensor([[0, 0], [3, 4]]), tensor([[0, 4], [3, 0]]))
    print("Pairwise distances:", tuple(distances.values()))
    states = tensor([[[2, 4], [6, 8], [90, 90]], [[5, 7], [99, 99], [88, 88]]])
    mask = tensor([[1, 1, 0], [1, 0, 0]])
    pooled = masked_mean(states, mask)
    print(f"Masked means: {pooled.shape}  {tuple(pooled.values())}")


def contractions() -> None:
    a = tensor([[1, 2, 3], [4, 5, 6]])
    b = tensor([[1, 2], [3, 4], [5, 6]])
    y = einsum("ik,kj->ij", a, b)
    print(f"Product: {y.shape}  {tuple(y.values())}")
    u = Tensor(range(1, 13), (2, 2, 3))
    v = Tensor(range(1, 13), (2, 3, 2))
    result = einsum("bij,bjk->bik", u, v)
    print(f"Batched product: {result.shape}  {tuple(result.values())}")
    print("Shape trace")
    for name, shape in attention_shapes(2, 8, 64, 4).items():
        print(f"  {name:10} {shape}")


if __name__ == "__main__":
    tickets()
    layout()
    axes()
    contractions()
