"""Reconstruct the digit grid from the preceding lab without shuffling pixels."""

from pathlib import Path

import numpy as np
from tensor import Tensor

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parent / "10-dimensionality-reduction" / ".cache" / "mnist.npz"


def reconstruct() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not ARCHIVE.is_file():
        raise FileNotFoundError("Run the Lesson 10 dataset verifier first.")
    with np.load(ARCHIVE, allow_pickle=False) as archive:
        digits = archive["x_train"][:48]
    if digits.shape != (48, 28, 28) or digits.dtype != np.uint8:
        raise ValueError("Expected 48 grayscale training images.")
    # A reference grid built independently by stacking complete tiles.
    grid = np.vstack([np.hstack(digits[i : i + 8]) for i in range(0, 48, 8)])
    flat = Tensor(digits.flat, digits.shape)
    tiles = flat.reshape((6, 8, 28, 28))
    correct = tiles.transpose(1, 2).reshape((168, 224))
    wrong = tiles.reshape((168, 224))

    def pixels(x: Tensor) -> np.ndarray:
        return np.fromiter(x.values(), dtype=np.uint8).reshape(x.shape)

    sheet, scrambled = pixels(correct), pixels(wrong)
    np.testing.assert_array_equal(sheet, grid)
    np.testing.assert_array_equal(np.sort(sheet.ravel()), np.sort(scrambled.ravel()))
    restored = (
        Tensor(sheet.flat, sheet.shape)
        .reshape((6, 28, 8, 28))
        .transpose(1, 2)
        .reshape(digits.shape)
    )
    np.testing.assert_array_equal(pixels(restored), digits)
    return digits, sheet, scrambled


if __name__ == "__main__":
    batch, image, wrong = reconstruct()
    errors = int(np.count_nonzero(wrong != image))
    print(f"Digit batch: {batch.shape} -> grid {image.shape} -> {batch.shape}")
    print(f"Pixel counts and histograms agree for both grids: {image.size} pixels.")
    print(
        f"Wrong positions: reshape alone={errors} ({errors/image.size:.2%}), permute then reshape=0"
    )
    print("Exact round trip: 48/48 digits.")
