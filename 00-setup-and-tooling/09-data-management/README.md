# 09 · Data Management

[Phase 00](../../ROADMAP.md#phase-00) · [Dataset](data/tickets.csv) · [Splitter](main.py) · [Saved assignments](outputs/split-manifest.json) · [Dataset selection brief](outputs/prompt-data-helper.md)

## 1. The problem

A ticket router marks every request as routine. On a validation set containing T10 and T20 it gets both answers right. Neither ticket is urgent. A perfect score on those two examples tells us nothing about the router's ability to flag an outage.

This lab reproduces that failure, changes how rows are assigned and keeps the data and seed fixed. It also tests a different failure where the same ticket reaches two splits even though the counts still look right. No model training is needed.

## 2. The concept

The [CSV](data/tickets.csv) has 20 synthetic support requests. Each row has a stable `ticket_id`, the initial `summary` available at prediction time and an example label `urgent` (1 for urgent, 0 for routine). The ID tracks membership. The target label supplies the expected answer. The earlier ticket scores are absent so the example cannot use the previous decision as an input.

| Split | Role | What would make the result misleading |
|---|---|---|
| Train | Examples used to learn a rule | Including future information in an input |
| Validation | Examples used to compare choices during development | Leaving out a class the system must detect |
| Test | A held-out check after choices are fixed | Repeatedly adjusting the rule to improve this score |

**Data leakage** occurs when information reaches a stage that should not have it. A copied ticket in training and testing can reward memorization. Disjoint IDs address one form of leakage. Identical text under two IDs, related incidents and time-dependent data need additional checks.

## 3. Under the hood

- A generator reads one CSV record at a time. `islice` requests three IDs for a preview. A quoted comma stays inside its field. The full split then reads the complete file and rejects missing fields, invalid labels and duplicate IDs.
- For each ID the program hashes a string such as `42:T9` using SHA-256. Sorting by the resulting bytes gives a deterministic shuffle. An ID breaks ties. Changing the file order leaves the assignment unchanged. A different seed changes the ordering.
- Plain splitting cuts that order into three slices. Stratified splitting keeps the same order inside each class, then allocates urgent and routine tickets in approximately their source proportions.
- Before export, the program checks that no ID repeats and that the combined IDs equal the source IDs. The [manifest](outputs/split-manifest.json) saves membership, seed, strategy and the SHA-256 digest of **all** normalized records in ID order. The digest covers the text and labels as well as IDs.

The ranking hash and the dataset fingerprint have different jobs. Correcting a summary leaves its ID rank unchanged and changes the dataset fingerprint. Changing a label can also change membership under stratification. Adding rows can shift split boundaries. Preserve the original manifest for any result that must be replayed.

## 4. Mathematics

Let `N` be the row count, `U` the number of urgent rows, and `p` and `q` the train and validation percentages. Use integer division to round the first two sizes down. Assign the remainder to test.

```text
train      = (N * p) // 100 = (20 * 80) // 100 = 16
validation = (N * q) // 100 = (20 * 10) // 100 =  2
test       = N - train - validation = 20 - 16 - 2 = 2
```

**Check the denominator.** The [course page](https://aiengineeringfromscratch.com/learn/setup-and-tooling/data-management) illustrates reserving 20% for test, then taking 12.5% of the remaining 80% for validation. On 20 rows this gives 4 test, 2 validation and 14 train. To obtain 16/2/2 in two stages, reserve 4 rows for both holdouts together and divide those 4 equally. The [reference utility](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/09-data-management/code/data_utils.py) uses the combined holdout approach. The local implementation computes counts directly.

For stratification, `U / N = 9 / 20 = 45%`. Let `A(k)` count how many urgent rows should appear in the first `k` positions. Round cumulative counts to the nearest integer, with halves rounded up.

```text
A(k)  = (k * U + N // 2) // N
A(16) = (16 * 9 + 10) // 20 = 7
A(18) = (18 * 9 + 10) // 20 = 8
A(20) = (20 * 9 + 10) // 20 = 9
```

The three urgent counts are 7, 8 − 7 = 1 and 9 − 8 = 1. Taking differences preserves the total. Very rare classes may still be absent from a split.

## 5. Visualization

```mermaid
flowchart TD
    A["20 unique tickets, 9 urgent"] --> B["Rank by seed and ID"]
    B --> C["Plain split"]
    B --> D["Stratified split"]
    C --> E["Validation has T10 and T20, both routine"]
    D --> F["Validation has T9 urgent and T20 routine"]
    F --> G["Check coverage, overlap and fingerprint"]
    G --> H["Three JSONL files and a manifest"]
```

## 6. Build from scratch

The [main program](main.py) uses the standard library. The preview consumes only three records. A separate pass materializes the validated data for sorting.

```python
preview = [row.ticket_id for row in islice(read_tickets(SOURCE), 3)]
tickets = list(read_tickets(SOURCE))
groups = split_tickets(tickets, seed=42)
record = manifest(tickets, groups, 42, True)
```

Run the default command with `--verify` to compare the new record with the committed baseline before writing outputs. Each successful run refreshes the generated files in `work/splits/`. The input CSV and the saved baseline remain untouched. JSON Lines stores one complete JSON object per line for incremental reading.

## 7. Code explanation

- A frozen `Ticket` dataclass resembles a Java record with value equality. Type annotations describe the fields. The CSV reader still needs explicit validation and integer conversion.
- A Python generator suspends at `yield`. Calling `next` resumes it. The preview behaves like a Java stream with `limit(3)`. Opening a new reader for the full pass starts again at the first ticket.
- `take_range(start, stop)` selects urgent positions from `A(start)` through `A(stop) - 1`. The remaining slots come from the routine list. Sorting the selected records by rank again avoids a block of urgent examples at the front.
- For `N` bounded-size records the full split and fingerprint each take `O(N log N)` time and `O(N)` working memory. The preview holds only the requested records plus reader buffers. Reading from a stream does not make a later in-memory sort bounded in memory.

## 8. Execution

From the repository root in PowerShell, follow the [initial setup](../../README.md#quick-start). The first three runs use only Python.

```powershell
$lab = '.\00-setup-and-tooling\09-data-management'
$python = '.\.venv\Scripts\python.exe'
& $python -B "$lab\main.py" --plain
& $python -B "$lab\main.py" --train 70 --validation 15
& $python -B "$lab\main.py" --verify
```

| Run | Train | Validation | Test | Urgent counts in the same order |
|---|---:|---:|---:|---|
| Plain | 16 | 2 | 2 | 8 / 0 / 1 |
| Stratified with custom percentages | 14 | 3 | 3 | 6 / 2 / 1 |
| Stratified baseline | 16 | 2 | 2 | 7 / 1 / 1 |

```text
Stream preview: T1, T2, T3
Rows: 20 | Seed: 42 | Stratified: True
train: 16 (80.0%) | urgent: 7
validation: 2 (10.0%) | urgent: 1
test: 2 (10.0%) | urgent: 1
ID overlap: 0 | Coverage: 100%
Dataset SHA-256: 4675d1b6f6d172c1c13987e0a7de640e1258502e9a7bc6eff7aa3722c2a64e9d
Baseline: matched
```

`--seed 43 --verify` deliberately fails with exit code 2 because membership changed. The [tests](tests/test_main.py) also replace a test ticket with a training ticket. The sizes are still correct, yet duplicate membership is detected.

### Compare storage formats and the local dataset cache

Install the [optional libraries](requirements.txt) in the repository environment. [formats.py](formats.py) uses a local CSV for Hugging Face Datasets. It compares the loaded records and streamed preview with the standard-library reader. On reload it checks the file paths, modification times and data values of the Arrow cache.

```powershell
& $python -m pip install -r "$lab\requirements.txt"
& $python -B "$lab\formats.py"
& $python -B -m unittest discover -s $lab -v
& $python -B -m pip check
```

These are measured file sizes in bytes. Each format was read back and checked against the source values.

| Format | 20 rows | 2,000 rows | Useful property |
|---|---:|---:|---|
| CSV | 786 | 81,925 | Simple table exchange with explicit parsing |
| JSONL | 1,499 | 155,700 | One named record per line, compatible with nested fields |
| Parquet with Zstandard | 1,685 | 6,919 | Compressed column storage and selective reads |
| Arrow IPC file | 1,818 | 106,514 | Typed column buffers and memory-mapped reads |

The second batch repeats the same 20 summaries 100 times with new IDs. It is a compression demonstration and is excluded from all splits. Metadata is a large fraction of a tiny Parquet file. Repetition makes the larger sample especially compressible. These sizes do not predict read speed or compression on diverse text. Arrow IPC is a file representation of Arrow data. Its size here measures disk usage only.

### Verify the Hub cache

The optional [Hub example](hub_cache.py) fetches a pinned public [training file](https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes) and a [model configuration](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). The initial command needs network access unless both files are already cached. No model weights are required. The second command disables network access for the Hub client.

```powershell
& $python -B "$lab\hub_cache.py"
& $python -B "$lab\hub_cache.py" --offline
```

```text
Config: bert (612 bytes)
Train: 8,530 rows (698,845 bytes)
Columns: text, label
First batch: 3 rows
Source: local cache only
```

The complete Parquet file is cached before reading a three-row batch. Remote streaming instead begins iteration without requiring a full local copy. Streaming can still buffer blocks. The [Datasets streaming guide](https://huggingface.co/docs/datasets/en/stream) explains the iterable interface. On Windows the Hub may copy files when symlinks are unavailable, which can use additional disk space.

## 9. Production approach

- **Storage.** The [ignore rule](.gitignore) keeps generated exports and downloaded files in `work/` outside version control. The small synthetic source and ID manifest remain shareable. A cache accelerates repeat reads. A reproducible run also needs a retrievable source revision, transformation code, dependencies and split membership.
- **Versioning.** [Git LFS](https://git-lfs.com/) tracks file pointers in Git and stores the large content separately. [DVC](https://dvc.org/doc/start/data-management/data-versioning) can version dataset references and use shared remote storage. Use a controlled object store when multiple systems need the same artifacts. This lab uses local storage only.
- **Evaluation.** Keep related requests in the same group, use chronological holdouts for future predictions and learn preprocessing parameters from training rows only. Record label counts, missing values and duplicate checks. A two-row validation sample demonstrates a failure mode and cannot establish production quality.
- **Scale.** Use Parquet column selection and batch readers when only a subset is needed. For large datasets, persist assignments or partition by a stable group key. The in-memory splitter here requires the complete set.

## 10. Real-world applications

A Java backend can emit a stable ticket ID and the original request. A Python job joins the reviewed outcome later. Before building an experiment, keep the outcome out of the input features and group messages belonging to the same incident. Comparing two runs against the same saved test IDs makes their results easier to interpret.

[Course lesson](https://aiengineeringfromscratch.com/learn/setup-and-tooling/data-management) · [Reference files](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/09-data-management) · [Dataset cache](https://huggingface.co/docs/datasets/en/cache) · [Hub downloads](https://huggingface.co/docs/huggingface_hub/en/guides/download) · [Apache Parquet](https://parquet.apache.org/docs/overview/) · [Apache Arrow](https://arrow.apache.org/docs/format/Columnar.html)

[Previous · Editor Setup](../08-editor-setup/README.md) · [Next · Terminal & Shell](../10-terminal-and-shell/README.md)
