"""Fetch two pinned public files or verify their local cache without a network."""

import argparse
import json
import os
from pathlib import Path

CACHE = Path(__file__).resolve().parent / "work" / "hf"
DATA_REVISION = "aa13bc287fa6fcab6daf52f0dfb9994269ffea28"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use cached files only.")
    args = parser.parse_args()

    # These settings belong to this process. Read them before importing the Hub client.
    os.environ["HF_HOME"] = str(CACHE)
    os.environ["HF_XET_CACHE"] = str(CACHE / "xet")
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    def fetch(repo: str, kind: str, name: str, revision: str) -> Path:
        path = hf_hub_download(
            repo_id=repo,
            repo_type=kind,
            filename=name,
            revision=revision,
            cache_dir=CACHE / "hub",
            token=False,
            local_files_only=args.offline,
        )
        return Path(path)

    config = fetch(
        "sentence-transformers/all-MiniLM-L6-v2", "model", "config.json", MODEL_REVISION
    )
    settings = json.loads(config.read_text(encoding="utf-8"))
    print(f"Config: {settings['model_type']} ({config.stat().st_size:,} bytes)")
    source = fetch(
        "cornell-movie-review-data/rotten_tomatoes",
        "dataset",
        "train.parquet",
        DATA_REVISION,
    )
    with pq.ParquetFile(source) as table:
        print(
            f"Train: {table.metadata.num_rows:,} rows ({source.stat().st_size:,} bytes)"
        )
        print(f"Columns: {', '.join(table.schema_arrow.names)}")
        # Inspect just one batch without printing the original review text.
        batch = next(table.iter_batches(batch_size=3))
        print(f"First batch: {batch.num_rows} rows")
    print("Source: local cache only" if args.offline else "Source: Hub or local cache")


if __name__ == "__main__":
    main()
