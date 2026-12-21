"""Independent checks with scikit-learn token counts and SciPy integration."""

import math

import numpy as np
import scipy
import sklearn
from classifier import TicketClassifier
from inference import BetaRate, compare_rates
from main import BATCHES, DRAWS, MESSAGES, SEED, TRAIN, A, B
from scipy.integrate import quad
from scipy.stats import beta
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB


def compare_classifier() -> None:
    labels, texts = zip(*TRAIN)
    # Use the same token contract as the lab, including single-character tokens.
    vectorizer = CountVectorizer(token_pattern=r"[a-z0-9]+")
    train_matrix = vectorizer.fit_transform(texts)
    words = vectorizer.get_feature_names_out()
    examples = (*MESSAGES, "SLOW, MISS!", "miss miss lock", "miss " * 2000, "")
    test_matrix = vectorizer.transform(examples)
    for k in (0.01, 0.1, 1.0, 10.0):
        library = MultinomialNB(alpha=k).fit(train_matrix, labels)
        local = TicketClassifier(TRAIN, k)
        np.testing.assert_array_equal(library.classes_, local.labels)
        np.testing.assert_array_equal(words, sorted(local.vocabulary))
        likelihoods = [
            [local.token_probability(w, c) for w in words] for c in local.labels
        ]
        np.testing.assert_allclose(
            likelihoods, np.exp(library.feature_log_prob_), rtol=1e-12
        )
        rows = [local.probabilities(text) for text in examples]
        probabilities = [[row[c] for c in local.labels] for row in rows]
        np.testing.assert_allclose(
            probabilities, library.predict_proba(test_matrix), atol=1e-13, rtol=1e-12
        )
        np.testing.assert_array_equal(
            [local.predict(t) for t in examples], library.predict(test_matrix)
        )
    print(
        f"MultinomialNB matched likelihoods, labels and probabilities for {len(examples)} messages at 4 smoothing levels."
    )


def compare_rates_with_scipy() -> None:
    state = BetaRate()
    for successes, failures in BATCHES:
        state = state.update(successes, failures)
        distribution = beta(state.alpha, state.beta)
        np.testing.assert_allclose(
            [state.mean, state.sd],
            [distribution.mean(), distribution.std()],
            rtol=1e-12,
        )
    print("SciPy matched four sequential posterior means and standard deviations.")

    dist_a = beta(A.alpha, A.beta)
    dist_b = beta(B.alpha, B.beta)
    # Integrate over B. For a fixed b, the probability that A lies below it is F_A(b).
    probability, error = quad(
        lambda b: dist_b.pdf(b) * dist_a.cdf(b), 0, 1, epsabs=1e-12, epsrel=1e-12
    )
    result = compare_rates(A, B, DRAWS, SEED)
    delta = abs(probability - result.probability_b_higher)
    if error > 1e-9 or delta > 5 * result.monte_carlo_se:
        raise AssertionError("The integral and simulation disagree beyond tolerance.")
    print(
        f"P(B > A) | integration {probability:.6%} | simulation {result.probability_b_higher:.6%}"
    )
    print(
        f"Absolute gap {100 * delta:.4f} percentage points | {delta / result.monte_carlo_se:.2f} simulation SEs"
    )
    # For r = (B - A)/A, P(lift <= r) = E_A[F_B(A * (1 + r))].
    for lift, target in zip(
        (result.lower_lift, result.median_lift, result.upper_lift), (0.05, 0.5, 0.95)
    ):
        cdf, error = quad(lambda a: dist_a.pdf(a) * dist_b.cdf(a * (1 + lift)), 0, 1)
        if error > 1e-7 or not math.isclose(cdf, target, abs_tol=0.005):
            raise AssertionError("Unexpected lift quantile.")
    print(
        "Integrated lift CDF matched the simulated 5th, 50th and 95th percentiles within 0.005."
    )


if __name__ == "__main__":
    print(
        f"scikit-learn {sklearn.__version__} | SciPy {scipy.__version__} | NumPy {np.__version__}"
    )
    compare_classifier()
    compare_rates_with_scipy()
