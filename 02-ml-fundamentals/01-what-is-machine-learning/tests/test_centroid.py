import math
import unittest
from dataclasses import FrozenInstanceError
from random import Random

from centroid import NearestCentroid, accuracy, objective, squared_distance
from experiments import QUERY, hand_data


class CentroidTests(unittest.TestCase):
    def setUp(self):
        self.X, self.y = hand_data()
        self.model = NearestCentroid.fit(self.X, self.y)

    def test_hand_means(self):
        self.assertEqual(self.model.labels, ("normal", "slow"))
        self.assertEqual(self.model.centers, ((2, 2), (6, 6)))

    def test_distances_and_decision(self):
        self.assertEqual(self.model.distances_squared(QUERY), {"normal": 17, "slow": 9})
        self.assertEqual(self.model.predict_one(QUERY), "slow")

    def test_boundary_equals_sum_of_eight(self):
        for q in range(11):
            for b in range(11):
                expected = "slow" if q + b > 8 else "normal"
                self.assertEqual(self.model.predict_one((q, b)), expected)

    def test_batch_order_and_singleton(self):
        rows = [(6, 5), (1, 1), QUERY, (4, 4)]
        self.assertEqual(self.model.predict(rows), ["slow", "normal", "slow", "normal"])
        self.assertEqual(self.model.predict([QUERY]), ["slow"])

    def test_empty_prediction_batch(self):
        self.assertEqual(self.model.predict([]), [])

    def test_training_order_and_exact_tie(self):
        reversed_fit = NearestCentroid.fit(self.X[::-1], self.y[::-1])
        self.assertEqual(reversed_fit, self.model)
        self.assertEqual(reversed_fit.predict_one((1, 7)), "normal")

    def test_unequal_class_sizes(self):
        model = NearestCentroid.fit([(9,), (1,), (3,), (5,)], ["b", "a", "a", "a"])
        self.assertEqual(model.centers, ((3,), (9,)))

    def test_three_labels_and_negative_coordinates(self):
        model = NearestCentroid.fit([(-6,), (8,), (1,)], ["low", "high", "mid"])
        self.assertEqual(model.predict([(9,), (-7,), (0,)]), ["high", "low", "mid"])

    def test_retraining_does_not_mutate_old_model(self):
        new = NearestCentroid.fit(self.X + [(10, 10)], self.y + ["normal"])
        self.assertEqual(new.centers, ((4, 4), (6, 6)))
        self.assertEqual(new.predict_one(QUERY), "normal")
        self.assertEqual(self.model.predict_one(QUERY), "slow")

    def test_no_alias_to_source_rows(self):
        rows = [[1], [3]]
        model = NearestCentroid.fit(rows, ["a", "b"])
        rows[0][0] = 99
        self.assertEqual(model.centers, ((1,), (3,)))
        with self.assertRaises(FrozenInstanceError):
            model.centers = ()

    def test_objective_and_accuracy_are_different(self):
        baseline = NearestCentroid(self.model.labels, (self.X[0], self.X[3]))
        self.assertEqual(objective(baseline, self.X, self.y), 14)
        self.assertEqual(objective(self.model, self.X, self.y), 8)
        for m in (baseline, self.model):
            self.assertEqual(accuracy(self.y, m.predict(self.X)), 1)

    def test_loss_uses_true_label_even_for_a_miss(self):
        self.assertEqual(objective(self.model, [QUERY], ["normal"]), 17)

    def test_quadratic_cost_of_moving_a_center(self):
        rng = Random(15)
        for _ in range(40):
            dx, dy = rng.uniform(-5, 5), rng.uniform(-5, 5)
            moved = NearestCentroid(self.model.labels, ((2 + dx, 2 + dy), (6, 6)))
            self.assertAlmostEqual(
                objective(moved, self.X, self.y), 8 + 3 * (dx**2 + dy**2)
            )

    def test_coincident_centers(self):
        X = [(1, 1), (7, 7), (1, 7), (7, 1)]
        y = ["a", "a", "b", "b"]
        model = NearestCentroid.fit(X, y)
        self.assertEqual(model.centers[0], model.centers[1])
        self.assertEqual(accuracy(y, model.predict(X)), 0.5)

    def test_common_positive_scale_and_shift(self):
        def change(row):
            return tuple(7 * x - 19 for x in row)

        other = NearestCentroid.fit(list(map(change, self.X)), self.y)
        self.assertEqual(other.predict_one(change(QUERY)), "slow")

    def test_one_feature_scale_can_reverse_decision(self):
        def change(row):
            return (10 * row[0], row[1])

        model = NearestCentroid.fit(list(map(change, self.X)), self.y)
        self.assertEqual(model.predict_one(change(QUERY)), "normal")

    def test_nonfinite_feature_in_train_and_predict(self):
        for bad in (math.nan, math.inf, -math.inf, True, "2"):
            with self.assertRaises(ValueError):
                NearestCentroid.fit([(bad,), (2,)], ["a", "b"])
            with self.assertRaises(ValueError):
                self.model.predict_one([bad, 0])

    def test_ragged_and_empty_rows(self):
        for rows in ([(0, 1), (1,)], [(), ()]):
            with self.assertRaises(ValueError):
                NearestCentroid.fit(rows, ["a", "b"])

    def test_wrong_query_width(self):
        for row in ((), (1,), (1, 2, 3)):
            with self.assertRaises(ValueError):
                self.model.predict_one(row)

    def test_bad_training_pairs(self):
        for X, y in (([], []), (self.X, self.y[:-1]), (self.X, self.y + ["a"])):
            with self.assertRaises(ValueError):
                NearestCentroid.fit(X, y)

    def test_single_class(self):
        with self.assertRaises(ValueError):
            NearestCentroid.fit([(1,), (2,)], ["a", "a"])

    def test_missing_or_blank_label(self):
        for bad in (None, "", "   ", 1):
            with self.assertRaises(ValueError):
                NearestCentroid.fit([(1,), (2,)], ["a", bad])

    def test_invalid_snapshot(self):
        for labels, centers in (
            (("b", "a"), ((1,), (2,))),
            (("a", "a"), ((1,), (2,))),
            (("a", "b"), ((1,),)),
            (("a", "b"), ((1,), (math.nan,))),
            (("a", "b"), ([1], [2])),
        ):
            with self.assertRaises(ValueError):
                NearestCentroid(labels, centers)

    def test_objective_rejects_bad_labels(self):
        for y in ([], ["unknown"]):
            with self.assertRaises(ValueError):
                objective(self.model, [QUERY], y)

    def test_distance_rejects_truncation(self):
        with self.assertRaises(ValueError):
            squared_distance((1, 2), (1,))

    def test_extreme_distance_overflow(self):
        with self.assertRaises(OverflowError):
            squared_distance((1e308,), (-1e308,))

    def test_undefined_accuracy(self):
        for a, b in (([], []), (["a"], [])):
            with self.assertRaises(ValueError):
                accuracy(a, b)
