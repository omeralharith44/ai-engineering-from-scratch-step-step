"""Explain a constant predictor's loss and measure the value of context."""

import argparse
import math
import string
from collections import Counter
from pathlib import Path

from classification import log_softmax, loss_and_gradient, mean_nll, perplexity, target
from information import (
    analyze_counts,
    bits,
    cross_entropy,
    entropy,
    kl_divergence,
    surprise,
)

OBSERVED = (0.7, 0.3)
# Rows are small and large requests. Columns are successes and failures.
SIZE = ((5, 1), (2, 2))
TOKENS = [(0, (math.log(3), 0.0)), (1, (0.0, 0.0))]


def show_requests() -> None:
    print("Ten requests | 7 successes, 3 failures")
    print(f"H(P) = {entropy(OBSERVED):.6f} nats = {bits(entropy(OBSERVED)):.6f} bits")
    print("q(success)    CE nats    KL nats")
    for q in ((0.5, 0.5), OBSERVED, (0.9, 0.1)):
        rate = q[0]
        ce = cross_entropy(OBSERVED, q)
        gap = kl_divergence(OBSERVED, q)
        print(f"{rate:10.2f}  {ce:9.6f}  {gap:9.6f}")

    report = analyze_counts(SIZE)
    print("\nSynthetic request size | success, failure")
    for name, row in zip(("Small", "Large"), SIZE, strict=True):
        print(f"{name}: {row}  q(success) = {row[0] / sum(row):.6f}")
    print(f"H(Y|X) = {report.y_given_x:.6f} nats")
    print(f"I(X;Y) = {report.mutual_information:.6f} nats per request")


def show_classifier() -> None:
    logits = (5.0, 2.0, 0.5)
    p = target(1, len(logits))
    q = tuple(round(math.exp(v), 6) for v in log_softmax(logits))
    loss, gradient = loss_and_gradient(p, logits)
    print("\nThree classes | correct index 1")
    print(f"Probabilities = {q}")
    print(f"Loss = {loss:.6f} nats")
    print(f"Gradient = {tuple(round(v, 6) for v in gradient)}")
    print(f"Extreme scores: loss = {mean_nll([(1, (1000, -1000))]):.6f} nats")
    print(
        f"Two tokens: mean NLL = {mean_nll(TOKENS):.6f}, PPL = {perplexity(TOKENS):.6f}"
    )


def show_details() -> None:
    print("\nSurprise and compression")
    for probability in (1.0, 0.5, 0.25, 0.001):
        print(f"p = {probability:.3f} -> {bits(surprise(probability)):.6f} bits")
    sample = Path(__file__).parent / "examples" / "service.txt"
    letters = Counter(
        c
        for c in sample.read_text(encoding="utf-8").lower()
        if c in string.ascii_lowercase
    )
    empirical = [letters[c] / letters.total() for c in string.ascii_lowercase]
    print(f"Uniform alphabet = {bits(entropy([1/26] * 26)):.6f} bits")
    print(
        f"Text sample ({letters.total()} letters) = {bits(entropy(empirical)):.6f} bits"
    )

    print("\nModel comparison in bits")
    p = (0.7, 0.2, 0.1)
    for q in ((0.6, 0.25, 0.15), (0.1, 0.1, 0.8)):
        print(
            f"{q}: H={bits(entropy(p)):.6f}  KL={bits(kl_divergence(p, q)):.6f}  CE={bits(cross_entropy(p, q)):.6f}"
        )
    a, b = (0.9, 0.1), (0.5, 0.5)
    print(
        f"KL(A||B) = {bits(kl_divergence(a,b)):.6f}, KL(B||A) = {bits(kl_divergence(b,a)):.6f}"
    )

    print("\nJoint and conditional entropy in nats")
    report = analyze_counts(SIZE)
    print(
        f"H(X,Y) = {report.joint:.6f}, H(X) = {report.h_x:.6f}, H(Y|X) = {report.y_given_x:.6f}"
    )
    features = {"constant": ((7, 3),), "route": ((4, 1), (3, 2)), "size": SIZE}
    scores = {
        name: analyze_counts(table).mutual_information
        for name, table in features.items()
    }
    for name in sorted(scores, key=scores.get, reverse=True):
        print(f"{name:>8}: {scores[name]:.6f} nats")

    print("\nLabel smoothing | target entropy and loss in nats")
    for epsilon in (0.0, 0.05, 0.1, 0.2):
        soft = target(2, 4, epsilon)
        loss, _ = loss_and_gradient(soft, (1.0, 0.5, 3.0, 0.2))
        print(f"eps={epsilon:.2f}  H={entropy(soft):.6f}  CE={loss:.6f}")

    print("\nToken scoring")
    average = math.fsum(
        loss_and_gradient(target(y, len(z)), z)[0] for y, z in TOKENS
    ) / len(TOKENS)
    print(f"Mean CE = {average:.6f}, mean NLL = {mean_nll(TOKENS):.6f}")
    uniform = [(0, (0.0,) * 50), (49, (0.0,) * 50)]
    print(f"Uniform over 50 tokens: PPL = {perplexity(uniform):.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--details", action="store_true", help="Show additional worked examples."
    )
    args = parser.parse_args()
    show_requests()
    show_classifier()
    if args.details:
        show_details()
