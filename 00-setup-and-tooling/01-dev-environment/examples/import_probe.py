"""Run this exact file with two interpreters to observe their import paths."""

import sys


def main() -> int:
    print(f"Python {sys.version.split()[0]} | {sys.executable}")
    print(f"Virtual environment: {sys.prefix != sys.base_prefix}")
    try:
        import numpy as np
    except ModuleNotFoundError as error:
        print(f"ModuleNotFoundError: {error}")
        return 1

    print(f"NumPy loaded from {np.__file__}")
    vector = np.array([1, 2, 3])
    print(f"np.dot(vector, vector) = {np.dot(vector, vector)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
