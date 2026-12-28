import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from centroid import NearestCentroid, accuracy
from experiments import QUERY, hand_data, label_baselines, queue_rule, sample
from main import export_example


class ExperimentsTests(unittest.TestCase):
    def test_reproducibility_and_new_draws(self):
        self.assertEqual(sample(10, 11), sample(10, 11))
        self.assertNotEqual(sample(10, 11), sample(10, 12))

    def test_balanced_bounded_counts(self):
        X, y = sample(30, 13, signal=4, noise=3)
        self.assertEqual((len(X), len(y), y.count("slow")), (60, 60, 30))
        self.assertTrue(all(len(row) == 7 for row in X))
        self.assertTrue(all(0 <= v <= 10 and v.is_integer() for row in X for v in row))

    def test_extra_columns_keep_original_inputs(self):
        X, y = sample(11, 11)
        wide, labels = sample(11, 11, noise=12)
        self.assertEqual((X, y), ([row[:2] for row in wide], labels))

    def test_gap_changes_only_informative_columns(self):
        base, y = sample(20, 99, gap=0, noise=3)
        wider, labels = sample(20, 99, gap=6, noise=3)
        self.assertEqual(y, labels)
        for a, b, label in zip(base, wider, labels, strict=True):
            self.assertEqual(a[2:], b[2:])
            for j in (0, 1):
                if label == "normal":
                    self.assertLessEqual(b[j], a[j])
                else:
                    self.assertGreaterEqual(b[j], a[j])

    def test_bad_simulation_settings(self):
        for options in (dict(gap=9), dict(gap=-1), dict(noise=-1), dict(signal=0)):
            with self.assertRaises(ValueError):
                sample(5, 1, **options)
        with self.assertRaises(ValueError):
            sample(0, 1)

    def test_queue_rule_at_threshold(self):
        self.assertEqual(queue_rule((5, 0)), "slow")
        self.assertEqual(queue_rule(QUERY), "normal")

    def test_baselines_use_training_frequencies(self):
        result = label_baselines(["a", "a", "b"], ["b", "b", "a", "b"])
        self.assertEqual(result["majority"], 0.25)
        self.assertEqual(label_baselines(["a"], ["b"])["random"], 0)

    def test_majority_tie_is_stable(self):
        self.assertEqual(label_baselines(["b", "a"], ["a"])["majority"], 1)

    def test_baselines_require_data(self):
        for train, test in (([], ["a"]), (["a"], [])):
            with self.assertRaises(ValueError):
                label_baselines(train, test)

    def test_frozen_model_handles_independent_examples(self):
        model = NearestCentroid.fit(*sample(140, 11))
        X, y = sample(30, 12)
        score = accuracy(y, model.predict(X))
        self.assertGreater(score, accuracy(y, [queue_rule(row) for row in X]))

    def test_export_replays_without_training_rows(self):
        model = NearestCentroid.fit(*hand_data())
        with TemporaryDirectory(dir=Path(__file__).parent) as folder:
            file = Path(folder) / "snapshot.json"
            export_example(model, file)
            data = json.loads(file.read_text(encoding="utf-8"))
        self.assertEqual(data["features"], ["queued_jobs", "busy_workers"])
        self.assertEqual(data["tie"], "first_sorted_label")
        restored = NearestCentroid(
            tuple(data["labels"]), tuple(tuple(row) for row in data["centers"])
        )
        self.assertEqual(restored, model)
        self.assertEqual(restored.predict_one(QUERY), "slow")
