"""Cross-check fixed inputs with scientific libraries on CPU."""

from random import Random

import numpy as np
import torch
from chains import correlated, correlation, gibbs
from decoding import (
    LOGITS,
    categorical,
    distribution,
    gumbel_noise,
    relaxed,
    reparameterize,
    soft_gradient,
)
from experiments import direct_draws
from sampling import beta_density, cauchy_quantile, exponential_quantile
from scipy import stats
from scipy.special import softmax


def continuous() -> None:
    u = np.linspace(0.001, 0.999, 999)
    for func, expected in (
        (cauchy_quantile, stats.cauchy.ppf(u)),
        (lambda p: exponential_quantile(p, 0.025), stats.expon.ppf(u, scale=40)),
        (beta_density, stats.beta.pdf(u, 2, 5)),
    ):
        np.testing.assert_allclose(
            [func(x) for x in u], expected, rtol=2e-12, atol=1e-13
        )
    cauchy, beta = direct_draws()
    d1 = stats.kstest(cauchy, stats.cauchy.cdf).statistic
    d2 = stats.kstest(beta.samples, stats.beta(2, 5).cdf).statistic
    print(
        "SciPy | 999 points each for Cauchy and exponential quantiles and Beta density"
    )
    print(f"Maximum empirical CDF gap | Cauchy={d1:.5f}  Beta={d2:.5f}")
    pairs = gibbs(Random(65), correlated(0.8), 12000, warmup=2000)
    np.testing.assert_allclose(
        correlation(pairs), np.corrcoef(pairs, rowvar=False)[0, 1], atol=1e-13
    )


def tokens() -> None:
    rng = np.random.default_rng(6)
    gaps = []
    n = 0
    for logits in rng.normal(0, 4, size=(25, 10)):
        for temperature in (0.3, 0.7, 1.0, 2.0):
            for k, p in ((None, 1.0), (3, 1.0), (None, 0.9), (6, 0.8)):
                ranked = np.argsort(-logits, kind="stable")[:k]
                weights = softmax(logits[ranked] / temperature)
                stop = (
                    len(ranked)
                    if p == 1
                    else np.searchsorted(np.cumsum(weights), p) + 1
                )
                kept = ranked[:stop]
                expected = np.zeros_like(logits)
                expected[kept] = softmax(logits[kept] / temperature)
                actual = distribution(logits, temperature=temperature, k=k, p=p)
                np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=1e-12)
                gaps.append(np.max(np.abs(actual - expected)))
                for u in rng.random(10):
                    if categorical(actual, u) != np.searchsorted(
                        expected.cumsum(), u, side="right"
                    ):
                        raise AssertionError("Token interval mismatch.")
                    n += 1
    print(
        f"NumPy and SciPy | {len(gaps)} decoding distributions, largest gap={max(gaps):.2e}, {n} shared draws"
    )


def gradients() -> None:
    dtype = torch.float64
    rng = Random(16)
    errors = []
    for _ in range(40):
        mu, log_var, eps = (rng.uniform(-2, 2) for _ in range(3))
        a = torch.tensor(mu, dtype=dtype, requires_grad=True)
        b = torch.tensor(log_var, dtype=dtype, requires_grad=True)
        z = a + torch.exp(0.5 * b) * eps
        refs = torch.autograd.grad(z, (a, b))
        expected = [z.item(), refs[0].item(), refs[1].item()]
        actual = reparameterize(mu, log_var, eps)
        np.testing.assert_allclose(actual, expected, atol=1e-13)
        errors.append(np.max(np.abs(np.subtract(expected, actual))))
    print(
        f"PyTorch | 40 Gaussian draws and derivative pairs, largest gap={max(errors):.2e}"
    )
    errors = []
    for tau in (0.15, 0.5, 1.0, 2.0):
        for _ in range(20):
            noise = tuple(gumbel_noise(rng) for _ in LOGITS)
            rewards = tuple(rng.uniform(-2, 2) for _ in LOGITS)
            hard, soft = relaxed(LOGITS, noise, tau)
            scores = torch.tensor(LOGITS, dtype=dtype, requires_grad=True)
            y = torch.softmax((scores + torch.tensor(noise, dtype=dtype)) / tau, dim=0)
            discrete = torch.zeros_like(y)
            discrete[y.argmax()] = 1.0
            straight = discrete - y.detach() + y
            np.testing.assert_allclose(straight.detach().numpy(), hard, atol=1e-14)
            np.testing.assert_allclose(y.detach().numpy(), soft, atol=1e-14)
            # A linear objective gives the same upstream gradient in both paths.
            objective = torch.dot(straight, torch.tensor(rewards, dtype=dtype))
            reference = torch.autograd.grad(objective, scores)[0].numpy()
            analytic = soft_gradient(soft, rewards, tau)
            np.testing.assert_allclose(analytic, reference, atol=2e-13)
            errors.append(np.max(np.abs(reference - analytic)))
    print(
        f"PyTorch | 80 shared-noise straight-through checks, largest gradient gap={max(errors):.2e}"
    )


if __name__ == "__main__":
    continuous()
    tokens()
    gradients()
