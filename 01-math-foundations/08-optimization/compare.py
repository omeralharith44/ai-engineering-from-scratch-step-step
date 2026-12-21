"""Independent CPU float64 checks for analytical gradients and optimizer steps."""

import torch
from experiments import METHODS, OUTCOMES, START, logit_loss, rosenbrock, schedules
from optimizers import State
from torch.nn.functional import binary_cross_entropy_with_logits

DTYPE = torch.float64


def check(actual: torch.Tensor, expected: tuple[float, ...] | float) -> None:
    torch.testing.assert_close(
        actual, torch.tensor(expected, dtype=DTYPE), rtol=1e-9, atol=1e-11
    )


def compare_methods() -> None:
    factories = {
        "GD": torch.optim.SGD,
        "Momentum": lambda params, lr: torch.optim.SGD(params, lr=lr, momentum=0.9),
        "RMSprop": lambda params, lr: torch.optim.RMSprop(params, lr=lr, alpha=0.99),
        "Adam": torch.optim.Adam,
    }
    for name, update, rate in METHODS:
        weights = torch.tensor(START, dtype=DTYPE, requires_grad=True)
        optimizer = factories[name]([weights], lr=rate)
        local = State(START)
        worst = 0.0
        for _ in range(100):
            optimizer.zero_grad(set_to_none=True)
            x, y = weights
            loss = (1 - x).square() + 100 * (y - x.square()).square()
            loss.backward()
            expected, grad = rosenbrock(local.weights)
            check(loss, expected)
            check(weights.grad, grad)
            local = update(local, grad, rate)
            optimizer.step()
            check(weights, local.weights)
            worst = max(
                worst,
                max(
                    abs(a - b)
                    for a, b in zip(weights.tolist(), local.weights, strict=True)
                ),
            )
        print(f"{name:9} | 100 updates | max weight gap {worst:.2e}")


def compare_likelihood() -> None:
    for value in (-1000.0, -1.0, 0.0, 0.85, 10.0, 1000.0):
        z = torch.tensor(value, dtype=DTYPE, requires_grad=True)
        y = torch.tensor(OUTCOMES, dtype=DTYPE)
        actual = binary_cross_entropy_with_logits(z.expand_as(y), y)
        actual.backward()
        loss, derivative = logit_loss(value, OUTCOMES)
        check(actual, loss)
        check(z.grad, derivative)
    print("Binary loss and derivative matched at six logits.")


def compare_schedules() -> None:
    rules = schedules(0.01)
    for name in ("step", "exponential", "cosine"):
        weight = torch.tensor(0.0, dtype=DTYPE, requires_grad=True)
        optimizer = torch.optim.SGD([weight], lr=0.01)
        if name == "step":
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=1000, gamma=0.5
            )
        elif name == "exponential":
            scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.999)
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=4999
            )
        for i in range(5000):
            actual = optimizer.param_groups[0]["lr"]
            if abs(actual - rules[name](i)) > 1e-12:
                raise AssertionError(f"Schedule mismatch for {name} at {i}.")
            optimizer.step()
            scheduler.step()
    print("Step, exponential and cosine schedules matched at 5000 rates each.")


if __name__ == "__main__":
    print(f"PyTorch {torch.__version__} | CPU float64")
    compare_methods()
    compare_likelihood()
    compare_schedules()
