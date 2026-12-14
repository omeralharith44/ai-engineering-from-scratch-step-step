"""Check the data contract, reproducibility, streaming and classification."""

import json
import math
import random
import statistics
import unittest
from dataclasses import FrozenInstanceError, replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from main import Decision, dot, evaluate, fit_centers, fit_scaler, mean, population_std
from measure import compare_scaling, measure
from pitfalls import demonstrate
from windows import COLUMNS, DATA, Window, batches, load, parse, save, split

LAB = DATA.parent.parent


class FileTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory(dir=LAB)
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.rows = load(DATA)

    def test_round_trip_both_formats(self) -> None:
        for suffix in (".csv", ".json"):
            path = self.folder / ("trial" + suffix)
            save(self.rows, path)
            self.assertEqual(load(path), self.rows)

    def test_existing_input_preserved(self) -> None:
        path = self.folder / "old.csv"
        path.write_text("original", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            save(self.rows, path)
        self.assertEqual(path.read_text(encoding="utf-8"), "original")

    def test_field_order_and_quoted_comma(self) -> None:
        path = self.folder / "one.csv"
        path.write_text(
            'review,window_id,latency_ms,retries\n1,"A,B",1.25,2\n', encoding="utf-8"
        )
        expected = [Window("A,B", 2, 1.25, 1)]
        self.assertEqual(load(path), expected)
        obj = {"review": 1, "latency_ms": 1.25, "window_id": "A,B", "retries": 2}
        path = path.with_suffix(".json")
        path.write_text(json.dumps([obj]), encoding="utf-8")
        self.assertEqual(load(path), expected)

    def test_reject_duplicate_fields_and_malformed_files(self) -> None:
        header = ",".join(COLUMNS)
        for suffix, text in [
            (".csv", header + ",review\nR,2,1,0,1"),
            (".csv", header + "\nR,2,1,0,1"),
            (".csv", header + "\nR,2,1"),
            (".csv", header + "\nR,2,1,0\nR,2,1,1"),
            (".csv", header + "\n"),
            (
                ".json",
                '[{"window_id":"A","retries":2,"latency_ms":10,"review":0,"review":1}]',
            ),
            (".json", "{}"),
            (".json", "[]"),
            (".json", "[null]"),
            (".txt", "data"),
        ]:
            with self.subTest(text=text):
                path = self.folder / ("bad" + suffix)
                path.write_text(text, encoding="utf-8")
                with self.assertRaises(ValueError):
                    load(path)

    def test_reject_invalid_values(self) -> None:
        valid = dict(zip(COLUMNS, ["A", 1, 50, 0], strict=True))
        for key, values in {
            "window_id": ["", " ", 3],
            "review": [False, 0.5, 2, None],
            "retries": [-1, 1.5, True, "two"],
            "latency_ms": [True, math.nan, "inf", -1, None, "slow"],
        }.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    parse({**valid, key: value})

    def test_frozen_window(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            self.rows[0].review = 1


class SplitAndBatchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = load(DATA)

    def test_split_is_a_disjoint_cover(self) -> None:
        train, test = split(self.rows, seed=7)
        self.assertEqual((len(train), len(test)), (16, 4))
        self.assertTrue(set(train).isdisjoint(test))
        self.assertCountEqual(train + test, self.rows)

    def test_split_preserves_input_and_global_rng(self) -> None:
        before, state = self.rows.copy(), random.getstate()
        split(self.rows, seed=7)
        self.assertEqual(self.rows, before)
        self.assertEqual(random.getstate(), state)

    def test_reproducible_across_file_reordering(self) -> None:
        original = split(self.rows, seed=7)
        self.assertEqual(original, split(self.rows[::-1], seed=7))
        self.assertNotEqual(original[1], split(self.rows, seed=8)[1])

    def test_guard_split_boundaries(self) -> None:
        for fraction in [0, 1, math.nan, -0.1]:
            with self.assertRaises(ValueError):
                split(self.rows, seed=7, fraction=fraction)
        self.assertEqual([len(g) for g in split(self.rows[:2], seed=7)], [1, 1])
        for rows in [self.rows[:1], self.rows + self.rows[:1]]:
            with self.assertRaises(ValueError):
                split(rows, seed=7)

    def test_lazy_iterator_does_not_read_ahead(self) -> None:
        source = iter(range(10))
        stream = batches(source, 3)
        self.assertEqual(next(stream), (0, 1, 2))
        self.assertEqual(next(source), 3)

    def test_rebuild_each_pass(self) -> None:
        train, _ = split(self.rows, seed=7)
        reused = batches(train, 6)
        self.assertEqual([sum(map(len, reused)) for _ in range(2)], [16, 0])
        self.assertEqual([sum(map(len, batches(train, 6))) for _ in range(2)], [16, 16])

    def test_short_tail_and_empty_source(self) -> None:
        self.assertEqual(list(map(len, batches(range(7), 3))), [3, 3, 1])
        self.assertEqual(list(map(len, batches(range(7), 3, drop_last=True))), [3, 3])
        self.assertEqual(list(batches([], 3)), [])

    def test_bad_batch_size_rejected_before_iteration(self) -> None:
        for size in [0, -1, True, 1.2]:
            with self.assertRaises(ValueError):
                batches(self.rows, size)

    def test_state_does_not_escape_the_demo(self) -> None:
        for _ in range(2):
            shared, fresh, bad, good = demonstrate()
            self.assertIs(shared[0], shared[1])
            self.assertIsNot(fresh[0], fresh[1])
            self.assertEqual((bad, good), ([6, 4], [4]))


class MathTests(unittest.TestCase):
    def setUp(self) -> None:
        self.train, self.test = split(load(DATA), seed=7)

    def test_dot_and_population_convention(self) -> None:
        column = [r.latency_ms for r in self.train]
        self.assertEqual(dot([1, 2], [4, 5]), 14)
        self.assertEqual(mean(column), statistics.fmean(column))
        self.assertAlmostEqual(population_std(column), statistics.pstdev(column))

    def test_empty_or_ragged_inputs(self) -> None:
        for fn in (mean, population_std, fit_scaler):
            with self.assertRaises(ValueError):
                fn([])
        with self.assertRaises(ValueError):
            dot([1, 2], [1])
        with self.assertRaises(ValueError):
            fit_scaler([(1.0,), (2.0, 3.0)])

    def test_scaler_remembers_training_and_handles_constant(self) -> None:
        scale = fit_scaler([(2.0, 7.0), (6.0, 7.0)])
        self.assertEqual(scale((2.0, 7.0)), (-1, 0))
        self.assertEqual(scale((10.0, 7.0)), (3, 0))
        with self.assertRaises(ValueError):
            scale((1.0,))

    def test_center_weights_each_record(self) -> None:
        pairs = [(r.features, r.review) for r in self.train]
        for size in (1, 6, 16, 30):
            self.assertEqual(
                fit_centers(batches(pairs, size)), {0: (2, 150), 1: (6, 250)}
            )

    def test_unusable_training_set_and_overlapping_ids(self) -> None:
        with self.assertRaises(ValueError):
            fit_centers([[((1.0,), 0)]])
        with self.assertRaises(ValueError):
            evaluate(self.train, self.train[:1], seconds=False, standardize=True)

    def test_raw_prediction_changes_with_units(self) -> None:
        ms, sec = [
            evaluate(self.train, self.test, seconds=s, standardize=False)[0]
            for s in (False, True)
        ]
        self.assertEqual(ms.window_id, "R18")
        self.assertEqual(ms.distances, (2516, 22500))
        self.assertEqual((ms.predicted, sec.predicted), (0, 1))

    def test_scaled_distances_survive_unit_conversion(self) -> None:
        ms, sec = [
            evaluate(self.train, self.test, seconds=s, standardize=True)
            for s in (False, True)
        ]
        for a, b in zip(ms, sec, strict=True):
            self.assertEqual(a.predicted, b.predicted)
            for x, y in zip(a.distances, b.distances, strict=True):
                self.assertAlmostEqual(x, y)
        self.assertAlmostEqual(ms[0].distances[0], 3.45)
        self.assertAlmostEqual(ms[0].distances[1], 2.25)
        self.assertEqual([r.window_id for r in ms if r.predicted != r.actual], ["R19"])

    def test_other_test_rows_cannot_change_a_decision(self) -> None:
        altered = [self.test[0], replace(self.test[1], latency_ms=1e9)]
        original, changed = [
            evaluate(self.train, rows, seconds=False, standardize=True)
            for rows in (self.test, altered)
        ]
        self.assertEqual(original[0], changed[0])

    def test_tie_uses_lower_label(self) -> None:
        self.assertEqual(Decision("Q", 1, (1.0, 1.0)).predicted, 0)

    def test_measurement_rejects_different_results(self) -> None:
        with self.assertRaises(ArithmeticError):
            measure(lambda: 3.0, 4.0)

    @unittest.skipUnless(find_spec("numpy"), "Optional NumPy comparison")
    def test_numpy_uses_same_two_columns(self) -> None:
        self.assertEqual(compare_scaling(), (16, 2))
