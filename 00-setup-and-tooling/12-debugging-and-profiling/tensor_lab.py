"""Reproduce silent broadcasting and monitor a tiny CPU experiment."""

import argparse
import contextlib
import json
import logging
import math
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from main import LAB, check_ids, load_batches, paired_mse
from torch import Tensor, nn

if TYPE_CHECKING:
    from torch.utils.tensorboard import SummaryWriter

LOGGER = logging.getLogger(__name__)
RUNS = LAB / "work" / "runs"


def describe(name: str, tensor: Tensor) -> str:
    values = tensor.detach()
    finite = values[torch.isfinite(values)]
    summary = (
        f"{name}: shape={tuple(values.shape)} dtype={values.dtype} device={values.device} "
        f"nan={torch.isnan(values).sum().item()} inf={torch.isinf(values).sum().item()}"
    )
    if finite.numel():
        summary += (
            f" min={finite.min().item():.4f} max={finite.max().item():.4f}"
            f" mean={finite.double().mean().item():.4f}"
        )
    return summary


def require_finite(name: str, value: Tensor) -> None:
    if not torch.isfinite(value).all().item():
        raise ValueError(f"{name} contains NaN or infinity")


def checked_mse(scores: Tensor, labels: Tensor, *, debug: bool = False) -> Tensor:
    if scores.device != labels.device:
        raise ValueError(f"Device mismatch: {scores.device} vs {labels.device}")
    if scores.dtype != labels.dtype or not scores.is_floating_point():
        raise ValueError("Expected one matching floating-point dtype")
    if scores.shape != labels.shape or scores.ndim != 1 or scores.numel() == 0:
        if debug:
            breakpoint()
        raise ValueError(
            f"Expected matching [B] vectors, got {tuple(scores.shape)} and {tuple(labels.shape)}"
        )
    require_finite("scores", scores)
    require_finite("labels", labels)
    loss = (scores - labels).square().mean()
    require_finite("loss", loss)
    return loss


def expect_rejection(name: str, operation: Callable[[], object]) -> None:
    try:
        operation()
    except ValueError as error:
        LOGGER.warning("Expected rejection [%s] %s", name, error)
    else:
        raise RuntimeError(f"Missing check for {name}")


def diagnose(debug: bool = False) -> None:
    inputs, targets = load_batches()["validation"]
    scores = torch.tensor(inputs).unsqueeze(-1)
    labels = torch.tensor(targets)
    print(describe("scores", scores))
    print(describe("labels", labels))

    # Only this two-ticket example intentionally performs the wrong comparison.
    wrong = (scores - labels).square()
    print(f"Broadcast: shape={tuple(wrong.shape)} MSE={wrong.mean().item():.4f}")
    expect_rejection("shape", lambda: checked_mse(scores, labels, debug=debug))
    paired = scores.squeeze(-1)
    loss = checked_mse(paired, labels).item()
    if not math.isclose(loss, paired_mse(inputs, targets), abs_tol=1e-6):
        raise RuntimeError("Python and PyTorch disagree")
    print(f"Paired: shape={tuple(paired.shape)} MSE={loss:.4f}")

    bad = torch.tensor([float("nan"), float("inf")])
    print(describe("injected", bad))
    expect_rejection("numeric", lambda: checked_mse(bad, labels))
    expect_rejection("dtype", lambda: checked_mse(paired, labels.long()))
    # A metadata-only tensor tests device validation without allocating GPU memory.
    meta = torch.empty_like(labels, device="meta")
    expect_rejection("device", lambda: checked_mse(paired, meta))
    expect_rejection(
        "leakage", lambda: check_ids({"train": ["T9"], "validation": ["T9"]})
    )
    print(f"CUDA available: {torch.cuda.is_available()}")


def gradient_vector(model: nn.Module) -> Tensor:
    gradients = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if parameter.grad is None:
                raise ValueError(f"Missing gradient for {name}")
            require_finite(f"{name} gradient", parameter.grad)
            gradients.append(parameter.grad.detach().flatten())
    return torch.cat(gradients)


def train(
    writer: "SummaryWriter | None" = None, steps: int = 20
) -> list[dict[str, float]]:
    """Use two training examples and two validation examples for diagnostics only."""
    if steps < 1:
        raise ValueError("At least one step is required")
    batches = load_batches()

    def batch(name: str) -> tuple[Tensor, Tensor]:
        scores, labels = batches[name]
        return torch.tensor(scores).reshape(-1, 1) - 0.5, torch.tensor(labels)

    x, y = batch("train")
    vx, vy = batch("validation")
    model = nn.Linear(1, 1)
    with torch.no_grad():
        model.weight.fill_(1.0)
        model.bias.fill_(0.5)

    def trace_shape(
        module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor
    ) -> None:
        LOGGER.info(
            "%s %s -> %s",
            type(module).__name__,
            tuple(inputs[0].shape),
            tuple(output.shape),
        )

    with model.register_forward_hook(trace_shape), torch.no_grad():
        model(x)

    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    history = []
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = checked_mse(model(x).squeeze(-1), y)
        loss.backward()
        gradients = gradient_vector(model)
        optimizer.step()
        with torch.no_grad():
            train_loss = checked_mse(model(x).squeeze(-1), y).item()
            val_loss = checked_mse(model(vx).squeeze(-1), vy).item()

        row = {
            "train": train_loss,
            "validation": val_loss,
            "gradient_norm": gradients.norm().item(),
        }
        history.append(row)
        if writer is None:
            continue
        writer.add_scalar("loss/train", train_loss, step)
        writer.add_scalar("loss/validation", val_loss, step)
        writer.add_scalar("diagnostics/gradient_norm", row["gradient_norm"], step)
        if step in (1, steps) or step % 5 == 0:
            weights = torch.cat([p.detach().flatten() for p in model.parameters()])
            writer.add_histogram("parameters", weights, step)
            writer.add_histogram("gradients", gradients, step)
    return history


def record(directory: Path) -> list[dict[str, float]]:
    from torch.utils.tensorboard import SummaryWriter

    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as staging:
        with contextlib.closing(SummaryWriter(log_dir=staging)) as writer:
            history = train(writer)
        (event_file,) = Path(staging).glob("*tfevents*")
        run = Path(tempfile.mkdtemp(prefix="ticket-", dir=directory))
        event_file.rename(run / "events.out.tfevents.ticket")
        (run / "history.json").write_text(
            json.dumps(history, indent=2) + "\n", encoding="utf-8"
        )
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--debug", action="store_true", help="Pause on the shape mismatch."
    )
    parser.add_argument(
        "--record", action="store_true", help="Write a local TensorBoard run."
    )
    args = parser.parse_args()
    work = LAB / "work"
    work.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(work / "diagnostics.log", encoding="utf-8"),
        ],
    )
    diagnose(args.debug)
    if args.record:
        history = record(RUNS)
        best = min(range(len(history)), key=lambda i: history[i]["validation"])
        for index in sorted({0, best, len(history) - 1}):
            row = history[index]
            print(
                f"step={index + 1} train={row['train']:.6f} validation={row['validation']:.6g}"
            )
        print("TensorBoard events: work/runs")


if __name__ == "__main__":
    main()
