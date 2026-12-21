"""Compare standard-library calculations against NumPy and PyTorch on CPU."""

import math

import numpy as np
import torch
from main import COURSE_LOGITS, LOGITS, REPEATS, SEED, SIZES, request_table
from probability import marginals, moments, normal_interval, poisson_pmf
from sampling import sample_means
from scoring import cross_entropy, log_softmax, softmax


def main() -> None:
    print(f"NumPy {np.__version__} | PyTorch {torch.__version__} | CPU float64")
    joint = request_table()
    cache, speed = marginals(joint)
    np.testing.assert_allclose(cache, np.sum(joint, axis=1))
    np.testing.assert_allclose(speed, np.sum(joint, axis=0))
    raw = np.repeat([0, 100], [86, 14])
    np.testing.assert_allclose(moments([0, 100], speed), [raw.mean(), raw.var()])
    for n in SIZES:
        batches = np.array(sample_means(1, n * REPEATS, SEED)).reshape(REPEATS, n)
        np.testing.assert_allclose(
            sample_means(n, REPEATS, SEED), batches.mean(axis=1), rtol=1e-14
        )
    print("NumPy matched both marginals, penalty moments and 40000 sample means.")

    dtype = torch.float64
    rate = torch.tensor(2.0, dtype=dtype)
    poisson = torch.distributions.Poisson(rate)
    counts = torch.arange(12, dtype=dtype)
    np.testing.assert_allclose(
        [poisson_pmf(k, 2) for k in range(12)],
        poisson.log_prob(counts).exp().numpy(),
        rtol=1e-12,
    )
    normal = torch.distributions.Normal(rate * 0, rate / 2)
    # Symmetry gives P(-s <= Z <= s) = 2 F(s) - 1.
    for s in (1, 2, 3):
        expected = 2 * normal.cdf(torch.tensor(s, dtype=dtype)).item() - 1
        np.testing.assert_allclose(normal_interval(-s, s, 0, 1), expected, rtol=1e-12)
    print("PyTorch matched 12 Poisson masses and three normal areas.")

    loss = torch.nn.CrossEntropyLoss()
    for scores, target in [
        (LOGITS, 1),
        (COURSE_LOGITS, 3),
        ((0, -1000), 1),
        ((1e20, 1e20), 0),
    ]:
        x = torch.tensor(scores, dtype=dtype, requires_grad=True)
        actual = loss(x, torch.tensor(target))
        torch.testing.assert_close(
            x.softmax(0),
            torch.tensor(softmax(scores), dtype=dtype),
            atol=1e-14,
            rtol=1e-12,
        )
        torch.testing.assert_close(
            x.log_softmax(0),
            torch.tensor(log_softmax(scores), dtype=dtype),
            atol=1e-14,
            rtol=1e-12,
        )
        expected_loss = cross_entropy(scores, target)
        if not math.isclose(actual.item(), expected_loss, rel_tol=1e-12):
            raise AssertionError("Cross-entropy mismatch.")
        actual.backward()
        gradient = softmax(scores)
        gradient[target] -= 1
        torch.testing.assert_close(
            x.grad, torch.tensor(gradient, dtype=dtype), atol=1e-14, rtol=1e-12
        )
        print(
            f"Classes {len(scores)} | target {target} | Python {expected_loss:.9f} | PyTorch {actual.item():.9f}"
        )
    print("All probabilities, log probabilities, losses and logit gradients matched.")


if __name__ == "__main__":
    main()
