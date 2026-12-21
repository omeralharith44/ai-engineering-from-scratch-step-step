"""Independent numerical checks with SciPy and PyTorch on CPU."""

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from classification import loss_and_gradient, perplexity, target
from information import analyze_counts, cross_entropy, entropy, kl_divergence
from main import OBSERVED, SIZE, TOKENS
from scipy.stats import entropy as scipy_entropy


def vector(values: Sequence[float] | Sequence[Sequence[float]]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float64, device="cpu")


def check(actual: float, expected: float) -> None:
    if not math.isclose(actual, expected, abs_tol=1e-12, rel_tol=1e-12):
        raise AssertionError(f"Mismatch: {actual} vs {expected}")


def compare_distributions() -> None:
    pairs = [
        (OBSERVED, (0.5, 0.5)),
        ((0.5, 0.5), OBSERVED),
        (OBSERVED, OBSERVED),
        ((1.0, 0.0), OBSERVED),
        ((0.7, 0.2, 0.1), (0.6, 0.25, 0.15)),
    ]
    for p, q in pairs:
        check(entropy(p), float(scipy_entropy(p)))
        check(kl_divergence(p, q), float(scipy_entropy(p, q)))
        check(
            kl_divergence(p, q),
            F.kl_div(vector(q).log(), vector(p), reduction="sum").item(),
        )
        check(cross_entropy(p, q), F.cross_entropy(vector(q).log(), vector(p)).item())

    counts = vector(SIZE)
    conditional = F.cross_entropy(
        counts.log(), counts / counts.sum(1, keepdim=True), reduction="none"
    )
    mean = (conditional * counts.sum(1)).sum() / counts.sum()
    check(analyze_counts(SIZE).y_given_x, mean.item())
    print(
        f"SciPy and PyTorch: {len(pairs)} distribution pairs and the grouped loss agree."
    )


def compare_predictions() -> None:
    examples = [
        (1, (5, 2, 0.5), 0.0),
        (1, (1000, -1000), 0.0),
        (0, (0, 0, 0), 0.0),
        *((2, (1, 0.5, 3, 0.2), eps) for eps in (0, 0.05, 0.1, 0.2)),
    ]
    errors = []
    for label, scores, epsilon in examples:
        loss, gradient = loss_and_gradient(target(label, len(scores), epsilon), scores)
        logits = vector(scores).requires_grad_()
        reference = F.cross_entropy(
            logits, torch.tensor(label), label_smoothing=epsilon
        )
        reference.backward()
        check(loss, reference.item())
        errors.append(abs(loss - reference.item()))
        for local, other in zip(gradient, logits.grad.tolist(), strict=True):
            check(local, other)
            errors.append(abs(local - other))
    labels, rows = zip(*TOKENS, strict=True)
    nll = F.nll_loss(F.log_softmax(vector(rows), dim=1), torch.tensor(labels))
    check(perplexity(TOKENS), nll.exp().item())
    print(
        f"PyTorch CPU float64: {len(examples)} losses and gradients, max absolute error = {max(errors):.2e}"
    )
    print(f"Token perplexity from PyTorch NLL = {nll.exp().item():.6f}")


if __name__ == "__main__":
    compare_distributions()
    compare_predictions()
