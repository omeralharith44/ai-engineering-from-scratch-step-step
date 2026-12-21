"""CPU float64 checks against independent PyTorch tensor expressions."""

import torch
from network import (
    RATE,
    XOR,
    differentiate,
    initial_parameters,
    line_loss,
    predict,
    train,
)

DTYPE = torch.float64


def tensor(data, *, track: bool = False) -> torch.Tensor:
    return torch.tensor(data, dtype=DTYPE, device="cpu", requires_grad=track)


def close(actual: torch.Tensor, expected) -> None:
    torch.testing.assert_close(actual, tensor(expected), rtol=1e-10, atol=1e-12)


def check_line() -> None:
    x = tensor([1, 3])
    y = tensor([6, 10])
    theta = tensor([1, 4], track=True)

    def mean_loss():
        return ((x * theta[0] + theta[1] - y) ** 2).mean()

    value, slopes = differentiate(lambda p: line_loss(*p), (1, 4))
    first = mean_loss()
    close(first, value)
    first.backward()
    close(theta.grad, slopes)
    # A fresh forward graph still writes into the same leaf gradient buffer.
    mean_loss().backward()
    close(theta.grad, [-20, -8])
    theta.grad = None
    mean_loss().backward()
    close(theta.grad, slopes)
    print(
        "Line | leaf gradients after fresh graphs = (-10, -4), (-20, -8), reset, (-10, -4)"
    )


def check_neuron() -> None:
    for bias in (0.1, 1.5, 2.5):
        point = (0.5, -1.5, 3.0, 2.0, bias)
        value, slopes = differentiate(
            lambda p: (p[0] * p[2] + p[1] * p[3] + p[4]).relu(), point
        )
        params = tensor(point, track=True)
        out = torch.relu(torch.dot(params[:2], params[2:4]) + params[4])
        out.backward()
        close(out, value)
        close(params.grad, slopes)
    print("ReLU | all five gradients matched below, at and above zero")


def check_xor() -> None:
    inputs = tensor([row for row, _ in XOR])
    targets = tensor([target for _, target in XOR])
    params = tensor(initial_parameters(), track=True)

    def scores(p: torch.Tensor) -> torch.Tensor:
        hidden = p[:12].reshape(4, 3)
        features = torch.tanh(inputs @ hidden[:, :2].T + hidden[:, 2])
        return torch.tanh(features @ p[12:16] + p[16])

    torch.autograd.gradcheck(lambda p: ((scores(p) - targets) ** 2).mean(), (params,))
    for state in train():
        params.grad = None
        current = scores(params)
        loss = ((current - targets) ** 2).mean()
        loss.backward()
        close(params, state.parameters)
        close(current, predict(state.parameters))
        close(loss, state.loss)
        close(params.grad, state.gradient)
        if state.step < 100:
            with torch.no_grad():
                params -= RATE * params.grad
    print(
        "XOR | gradcheck passed | 101 states matched for scores, loss, 17 parameters and gradients"
    )


if __name__ == "__main__":
    print(f"PyTorch {torch.__version__} | CPU float64")
    check_line()
    check_neuron()
    check_xor()
