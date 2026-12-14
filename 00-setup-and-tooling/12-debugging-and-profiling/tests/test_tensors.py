"""CPU diagnostics and a real read-back of the TensorBoard events."""

import json
import math
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from main import LAB

HAS_TORCH = find_spec("torch") is not None
HAS_BOARD = find_spec("tensorboard") is not None
if HAS_TORCH:
    import torch
    from tensor_lab import checked_mse, describe, gradient_vector, record


@unittest.skipUnless(HAS_TORCH, "Install torch for CPU tensor checks")
class TensorTests(unittest.TestCase):
    def test_broadcasting_reproduces_the_silent_error(self) -> None:
        scores = torch.tensor([[0.8], [0.2]])
        labels = torch.tensor([1.0, 0.0])
        errors = (scores - labels).square()
        self.assertEqual(tuple(errors.shape), (2, 2))
        self.assertAlmostEqual(errors.mean().item(), 0.34, places=6)
        with self.assertRaisesRegex(ValueError, "matching"):
            checked_mse(scores, labels)
        self.assertAlmostEqual(checked_mse(scores.squeeze(-1), labels).item(), 0.04)

    def test_batch_of_one_keeps_the_batch_dimension(self) -> None:
        column = torch.tensor([[0.5]])
        label = torch.tensor([1.0])
        self.assertEqual(checked_mse(column.squeeze(-1), label).item(), 0.25)
        with self.assertRaises(ValueError):
            checked_mse(column.squeeze(), label)

    def test_two_columns_or_empty_inputs_are_rejected(self) -> None:
        for shape in ((2, 1), (0,)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                checked_mse(torch.ones(shape), torch.zeros(shape))

    def test_breakpoint_is_conditional_and_opt_in(self) -> None:
        with patch("builtins.breakpoint") as pause:
            checked_mse(torch.ones(1), torch.zeros(1), debug=True)
            with self.assertRaises(ValueError):
                checked_mse(torch.ones(1, 1), torch.zeros(1))
            pause.assert_not_called()
            with self.assertRaises(ValueError):
                checked_mse(torch.ones(1, 1), torch.zeros(1), debug=True)
            pause.assert_called_once_with()

    def test_dtype_and_device_checks_run_before_subtraction(self) -> None:
        with self.assertRaisesRegex(ValueError, "dtype"):
            checked_mse(torch.ones(2), torch.zeros(2, dtype=torch.int64))
        with self.assertRaisesRegex(ValueError, "Device"):
            checked_mse(torch.ones(2), torch.empty(2, device="meta"))

    def test_input_and_loss_must_be_finite(self) -> None:
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "scores"
            ):
                checked_mse(torch.tensor([value]), torch.ones(1))
        with self.assertRaisesRegex(ValueError, "loss"):
            checked_mse(torch.tensor([1e30]), torch.zeros(1))

    def test_description_handles_nonfinite_and_empty_tensors(self) -> None:
        report = describe("bad", torch.tensor([math.inf, math.nan, 0.25]))
        self.assertIn("nan=1 inf=1", report)
        self.assertIn("mean=0.2500", report)
        self.assertNotIn("mean=", describe("empty", torch.empty(0)))

    def test_bad_gradients_fail_before_an_update(self) -> None:
        model = torch.nn.Linear(1, 1)
        with self.assertRaisesRegex(ValueError, "Missing"):
            gradient_vector(model)
        model.weight.grad = torch.full_like(model.weight, math.inf)
        with self.assertRaisesRegex(ValueError, "weight gradient"):
            gradient_vector(model)

    @unittest.skipUnless(HAS_BOARD, "Install tensorboard for event verification")
    def test_event_history_matches_recorded_values(self) -> None:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )

        work = LAB / "work"
        work.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=work) as temp:
            history = record(Path(temp))
            (run,) = Path(temp).iterdir()
            self.assertEqual(
                json.loads((run / "history.json").read_text(encoding="utf-8")), history
            )
            events = EventAccumulator(str(run), size_guidance={"histograms": 0})
            events.Reload()
            for key, tag in (
                ("train", "loss/train"),
                ("validation", "loss/validation"),
                ("gradient_norm", "diagnostics/gradient_norm"),
            ):
                series = events.Scalars(tag)
                self.assertEqual([event.step for event in series], list(range(1, 21)))
                for event in series:
                    self.assertAlmostEqual(event.value, history[event.step - 1][key])
            for tag in ("parameters", "gradients"):
                self.assertEqual(
                    [item.step for item in events.Histograms(tag)], [1, 5, 10, 15, 20]
                )
            best = min(range(20), key=lambda i: history[i]["validation"])
            self.assertEqual(best + 1, 9)
            self.assertGreater(history[best]["train"], history[-1]["train"])
            self.assertLess(history[best]["validation"], history[-1]["validation"])


if __name__ == "__main__":
    unittest.main()
