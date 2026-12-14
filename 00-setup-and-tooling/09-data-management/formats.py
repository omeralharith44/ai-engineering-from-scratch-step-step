"""Compare lossless local exports and check the Hugging Face dataset cache."""

import csv
import json
import os
from dataclasses import asdict, replace
from itertools import islice
from pathlib import Path

from main import SOURCE, WORK, Ticket, json_line, read_tickets


def compare_formats(rows: list[Ticket], directory: Path) -> dict[str, int]:
    """Write the same logical rows four ways and compare every reloaded value."""
    if not rows:
        raise ValueError("Provide at least one ticket to infer the export schema.")

    import pyarrow as pa
    import pyarrow.parquet as pq

    directory.mkdir(parents=True, exist_ok=True)
    paths = {
        ext: directory / f"tickets.{ext}"
        for ext in ("csv", "jsonl", "parquet", "arrow")
    }
    records = [asdict(row) for row in rows]
    with paths["csv"].open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    with paths["jsonl"].open("w", encoding="utf-8", newline="\n") as out:
        out.writelines(json_line(row) for row in rows)

    table = pa.Table.from_pylist(records)
    pq.write_table(table, paths["parquet"], compression="zstd")
    with pa.ipc.new_file(str(paths["arrow"]), table.schema) as writer:
        writer.write_table(table)

    with paths["jsonl"].open(encoding="utf-8") as source:
        restored = [json.loads(line) for line in source]
    if list(read_tickets(paths["csv"])) != rows or restored != records:
        raise ValueError("CSV or JSONL changed a ticket.")
    if not pq.read_table(paths["parquet"]).equals(table):
        raise ValueError("Parquet round trip failed.")
    with pa.memory_map(str(paths["arrow"]), "r") as source:
        if not pa.ipc.open_file(source).read_all().equals(table):
            raise ValueError("Arrow round trip failed.")
    return {name: path.stat().st_size for name, path in paths.items()}


def check_local_dataset(cache: Path) -> None:
    """Use only the local CSV. Confirm lazy iteration and actual cache reuse."""
    os.environ["HF_HOME"] = str(cache)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_DATASETS_DISABLE_PROGRESS_BARS"] = "1"
    from datasets import Dataset, IterableDataset, load_dataset

    def load(streaming: bool = False) -> Dataset | IterableDataset:
        return load_dataset(
            "csv",
            data_files=str(SOURCE),
            split="train",
            streaming=streaming,
            cache_dir=str(cache / "datasets"),
        )

    first = load()
    expected = [asdict(row) for row in read_tickets(SOURCE)]
    if list(first) != expected or list(islice(load(streaming=True), 3)) != expected[:3]:
        raise ValueError("The loaded data or streamed preview differs from the CSV.")

    def files(dataset: Dataset) -> dict[Path, int]:
        paths = [Path(item["filename"]) for item in dataset.cache_files]
        return {path: path.stat().st_mtime_ns for path in paths}

    if not isinstance(first, Dataset):
        raise TypeError("Expected a map-style dataset for the cache check.")
    before = files(first)
    second = load()
    if not isinstance(second, Dataset):
        raise TypeError("Expected a map-style dataset on reload.")
    if not before or files(second) != before or list(second) != expected:
        raise ValueError("Reload did not reuse the same local Arrow files and values.")
    print(f"Hugging Face: {len(first)} rows | preview: 3 | cache reused: yes")


def main() -> None:
    rows = list(read_tickets(SOURCE))
    check_local_dataset(WORK / "hf")
    # Repeated summaries expose compression effects. Keep these copies out of splits.
    copies = [
        replace(row, ticket_id=f"{row.ticket_id}-{index}")
        for index in range(100)
        for row in rows
    ]
    for batch in (rows, copies):
        sizes = compare_formats(batch, WORK / "formats" / str(len(batch)))
        detail = " | ".join(f"{ext}: {size:,}" for ext, size in sizes.items())
        print(f"{len(batch):,} rows (bytes) | {detail}")
    print("All four formats preserved every row in both batches.")


if __name__ == "__main__":
    main()
