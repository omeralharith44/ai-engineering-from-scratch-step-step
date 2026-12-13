"""Run this file unchanged with each interpreter and report what it imported."""

import json
import sys
import warnings
from pathlib import Path
from typing import Sequence


def select_tickets(tickets: Sequence[str], urgent_ids: Sequence[str]) -> list[str]:
    """Preserve input order and every matching occurrence."""
    allowed = set(urgent_ids)
    return [ticket for ticket in tickets if ticket in allowed]


def probe() -> dict[str, object]:
    import numpy as np

    tickets = ["T1", "T2", "T3", "T4", "T5"]
    urgent_ids = ["T4", "T5"]
    expected = select_tickets(tickets, urgent_ids)
    ids = np.asarray(tickets)

    # This old call is intentional. Only a missing API is an expected exception.
    try:
        old_filter = np.in1d
    except AttributeError:
        old_status = "AttributeError"
    else:
        with warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter("always", DeprecationWarning)
            old_result = ids[old_filter(ids, urgent_ids)].tolist()
        if old_result != expected:
            raise RuntimeError("The old filter disagreed with the Python result.")
        deprecated = any(issubclass(w.category, DeprecationWarning) for w in notices)
        old_status = "DeprecationWarning" if deprecated else "available"

    selected = ids[np.isin(ids, urgent_ids)].tolist()
    if selected != expected:
        raise RuntimeError("The replacement filter disagreed with the Python result.")

    return {
        "python": sys.executable,
        "prefix": sys.prefix,
        "is_venv": sys.prefix != sys.base_prefix,
        "version": np.__version__,
        "module": str(Path(np.__file__).resolve()),
        "old_status": old_status,
        "selected": selected,
    }


if __name__ == "__main__":
    print(json.dumps(probe()))
