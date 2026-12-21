"""Infer a hidden cache state, route tickets and compare two success rates."""

import argparse

from classifier import TicketClassifier
from inference import BetaRate, bayes, compare_rates, mle

TRAIN = (
    ("cache", "cache miss"),
    ("cache", "cache slow"),
    ("cache", "cache miss slow cache"),
    ("database", "query slow"),
    ("database", "query lock slow"),
    ("database", "query lock query"),
)
MESSAGES = ("miss slow", "slow lock", "cache timeout", "query lock", "slow", "timeout")
BATCHES = ((7, 3), (5, 5), (3, 7), (6, 4))
A = BetaRate().update(50, 950)
B = BetaRate().update(65, 935)
DRAWS = 100_000
SEED = 42


def evidence_demo(details: bool) -> None:
    result = bayes(0.20, 0.50, 0.05)
    print(f"P(slow | miss) = {0.50:.2%} | P(slow) = {result.evidence:.2%}")
    print(f"P(miss | slow) = {result.posterior:.2%}")
    if details:
        print(f"P(miss | fast) = {bayes(0.20, 0.50, 0.95).posterior:.2%}")
        for prior in (0.01, 0.05, 0.20, 0.50):
            print(
                f"Miss prior {prior:.0%} | posterior after slow {bayes(prior, 0.50, 0.05).posterior:.2%}"
            )
        first = bayes(0.0001, 0.99, 0.01)
        second = bayes(first.posterior, 0.99, 0.01)
        print(
            f"Rare fault | one alarm {first.posterior:.6%} | two independent alarms given state {second.posterior:.6%}"
        )


def ticket_demo(details: bool) -> None:
    model = TicketClassifier(TRAIN)
    message = MESSAGES[0]
    plain = model.probabilities(message)["cache"]
    extended = model.probabilities(message, use_length=True)["cache"]
    print(f"Ticket '{message}' | P(cache) {plain:.2%} | with length {extended:.2%}")
    if details:
        for label in model.labels:
            print(
                f"{label} | documents {model.documents[label]} | tokens {model.totals[label]} | short {model.short[label]}"
            )
            print("Top tokens |", model.top_tokens(label))
        for text in MESSAGES:
            print(f"{text} | P(cache) {model.probabilities(text)['cache']:.4f}")
        print("Smoothing | P(miss token | cache) | P(cache | miss slow)")
        for k in (0, 0.01, 0.1, 1, 10):
            fitted = TicketClassifier(TRAIN, k)
            print(
                f"{k:5.2f} | {fitted.token_probability('miss', 'cache'):.6f} | {fitted.probabilities(message)['cache']:.6f}"
            )


def rate_demo(details: bool) -> None:
    posterior = BetaRate(2, 2).update(7, 3)
    print(
        f"7 successes in 10 | MLE {mle(7,3):.6f} | MAP {posterior.mode:.6f} | posterior mean {posterior.mean:.6f}"
    )
    state = BetaRate()
    for successes, failures in BATCHES:
        state = state.update(successes, failures)
        if details:
            print(
                f"Beta({state.alpha}, {state.beta}) | mean {state.mean:.6f} | SD {state.sd:.6f}"
            )
    pooled = BetaRate().update(sum(s for s, _ in BATCHES), sum(f for _, f in BATCHES))
    print(f"Sequential = pooled: {state == pooled} | Beta({state.alpha}, {state.beta})")
    if details:
        print(f"MAP with Beta(10, 10) prior | {BetaRate(10, 10).update(7, 3).mode:.6f}")


def experiment() -> None:
    result = compare_rates(A, B, DRAWS, SEED)
    print(f"Posterior means | A {A.mean:.3%} | B {B.mean:.3%}")
    print(
        f"P(rate B > rate A) {result.probability_b_higher:.3%} | simulation SE {result.monte_carlo_se:.3%}"
    )
    print(
        f"Relative lift | median {result.median_lift:.2%} | 90% interval [{result.lower_lift:.2%}, {result.upper_lift:.2%}]"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--details", action="store_true", help="Trace individual updates and counts."
    )
    args = parser.parse_args()
    evidence_demo(args.details)
    ticket_demo(args.details)
    rate_demo(args.details)
    experiment()


if __name__ == "__main__":
    main()
