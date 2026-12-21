"""Fetch and verify the public MNIST array archive used in the optional lab."""

import hashlib
import io
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

CACHE = Path(__file__).resolve().parent / ".cache"
ARCHIVE = CACHE / "mnist.npz"
URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
# Public checksum from the Keras MNIST loader.
SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


def verify(data: bytes) -> None:
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("MNIST archive checksum mismatch.")


def prepare() -> None:
    if ARCHIVE.exists():
        verify(ARCHIVE.read_bytes())
    else:
        with urllib.request.urlopen(URL, timeout=90) as response:
            content = response.read(12_000_000)
        verify(content)
        CACHE.mkdir(exist_ok=True)
        with ARCHIVE.open("xb") as file:
            file.write(content)
    print("Verified MNIST archive in the lesson cache.")


def mnist() -> tuple["np.ndarray", "np.ndarray"]:
    """Read exactly the first 5,000 training rows. No network access here."""
    import numpy as np

    if not ARCHIVE.is_file():
        raise FileNotFoundError("Run dataset.py to prepare the MNIST cache.")
    content = ARCHIVE.read_bytes()
    verify(content)
    with np.load(io.BytesIO(content), allow_pickle=False) as archive:
        features = archive["x_train"][:5000].reshape(5000, 784).astype(float) / 255
        labels = archive["y_train"][:5000].copy()
    return features, labels


if __name__ == "__main__":
    prepare()
