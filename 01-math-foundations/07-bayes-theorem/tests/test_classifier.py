"""Compare a small multinomial model with hand counts and known edge cases."""

import math
import unittest

from classifier import TicketClassifier, tokenize
from main import TRAIN


class ClassifierTests(unittest.TestCase):
    def setUp(self):
        self.model = TicketClassifier(TRAIN)

    def test_tokenizer(self):
        self.assertEqual(tokenize(" MISS,  Slow! id42"), ["miss", "slow", "id42"])

    def test_document_and_token_counts(self):
        self.assertEqual(len(self.model.vocabulary), 5)
        self.assertEqual(self.model.size, 6)
        self.assertEqual(self.model.documents["cache"], 3)
        self.assertEqual(self.model.totals["cache"], 8)
        self.assertEqual(self.model.words["cache"]["cache"], 4)

    def test_word_probabilities(self):
        self.assertAlmostEqual(self.model.token_probability("miss", "cache"), 3 / 13)
        self.assertAlmostEqual(self.model.token_probability("miss", "database"), 1 / 13)
        for label in self.model.labels:
            total = sum(
                self.model.token_probability(w, label) for w in self.model.vocabulary
            )
            self.assertAlmostEqual(total, 1)

    def test_hand_prediction(self):
        scores = self.model.log_scores("miss slow")
        self.assertAlmostEqual(scores["cache"], math.log(0.5 * 3 / 13 * 3 / 13))
        self.assertAlmostEqual(scores["database"], math.log(0.5 * 1 / 13 * 3 / 13))
        self.assertAlmostEqual(self.model.probabilities("miss slow")["cache"], 0.75)
        self.assertEqual(self.model.predict("miss slow"), "cache")
        self.assertEqual(self.model.predict("slow lock"), "database")

    def test_length_uses_documents(self):
        for label in self.model.labels:
            self.assertAlmostEqual(
                sum(
                    self.model.length_probability(short, label)
                    for short in [True, False]
                ),
                1,
            )
        self.assertAlmostEqual(self.model.length_probability(True, "cache"), 3 / 5)
        self.assertAlmostEqual(self.model.length_probability(True, "database"), 2 / 5)
        self.assertAlmostEqual(
            self.model.probabilities("miss slow", use_length=True)["cache"], 9 / 11
        )

    def test_length_includes_unknown_tokens(self):
        actual = self.model.probabilities("miss slow timeout", use_length=True)
        self.assertAlmostEqual(actual["cache"], 2 / 3)

    def test_word_order_and_repetition(self):
        self.assertEqual(
            self.model.probabilities("slow miss"),
            self.model.probabilities("MISS slow!"),
        )
        self.assertAlmostEqual(self.model.probabilities("miss miss")["cache"], 0.9)

    def test_unknown_and_empty_fall_back_to_priors(self):
        model = TicketClassifier([("a", "first"), ("a", "second"), ("b", "third")])
        for text in ("", "unknown", "!!!"):
            self.assertAlmostEqual(model.probabilities(text)["a"], 2 / 3)
        self.assertEqual(model.probabilities("first"), model.probabilities("first new"))

    def test_zero_smoothing_one_possible_class(self):
        model = TicketClassifier(TRAIN, 0)
        self.assertEqual(model.probabilities("miss"), {"cache": 1.0, "database": 0.0})
        self.assertEqual(model.log_scores("miss")["database"], -math.inf)

    def test_zero_smoothing_impossible_message(self):
        with self.assertRaisesRegex(ValueError, "zero mass"):
            TicketClassifier(TRAIN, 0).probabilities("miss lock")
        self.assertAlmostEqual(self.model.probabilities("miss lock")["cache"], 0.5)

    def test_smoothing_weakens_token_evidence(self):
        for k in (0.01, 0.1, 1.0, 10.0):
            model = TicketClassifier(TRAIN, k)
            self.assertAlmostEqual(
                model.probabilities("miss slow")["cache"], (2 + k) / (2 + 2 * k)
            )

    def test_long_message_underflow(self):
        self.assertEqual((3 / 13) ** 2000, 0)
        result = self.model.probabilities("slow " * 2000 + "miss")
        self.assertAlmostEqual(result["cache"], 0.75)
        self.assertAlmostEqual(sum(result.values()), 1)

    def test_top_tokens_are_deterministic(self):
        self.assertEqual(
            self.model.top_tokens("cache"),
            [("cache", 5 / 13), ("miss", 3 / 13), ("slow", 3 / 13)],
        )
        self.assertEqual(self.model.top_tokens("cache", 0), [])
        with self.assertRaises(ValueError):
            self.model.top_tokens("cache", -1)

    def test_tie_policy(self):
        self.assertEqual(TicketClassifier(reversed(TRAIN)).predict("slow"), "cache")

    def test_multiple_classes(self):
        classifier = TicketClassifier([("c", "x"), ("b", "y"), ("a", "z")])
        p = classifier.probabilities("x")
        self.assertAlmostEqual(p["c"], 0.5)
        self.assertAlmostEqual(p["a"], 0.25)
        self.assertAlmostEqual(p["b"], 0.25)

    def test_invalid_fit(self):
        for bad in ([], [("", "slow")], [("cache", "   ")], [("database", "!!!")]):
            with self.assertRaises(ValueError):
                TicketClassifier(bad)
        for k in (-1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                TicketClassifier(TRAIN, k)

    def test_unknown_lookup_is_explicit(self):
        with self.assertRaises(ValueError):
            self.model.token_probability("unknown", "cache")
        with self.assertRaises(ValueError):
            self.model.length_probability(True, "other")
