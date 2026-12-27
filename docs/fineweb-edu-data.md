# FineWeb-Edu Dataset Pipeline

This pipeline ingests pinned FineWeb-Edu Parquet shards, filters and deduplicates documents, splits train/validation deterministically at the document level, tokenizes with the canonical GPT-2 BPE tokenizer, and writes checksummed, sharded little-endian `uint16` token streams alongside a `schema_version: 2` `manifest.json`.

It is compatible with `load_gpt2_token_streams`, `scripts/train_gpt2.py`, and `scripts/evaluate_gpt2.py`.

## Pinned defaults

- Repository: `HuggingFaceFW/fineweb-edu`
- Configuration: `sample-10BT`
- Revision: `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`
- Default sample file: `sample/10BT/000_00000.parquet`

## Optional dependencies

Reading Parquet files requires `pyarrow` in addition to `tiktoken` (`requirements-gpt2.txt`):

```powershell
uv pip install --python .venv-cuda\Scripts\python.exe -r requirements-gpt2.txt pyarrow
```

## Build the initial 10M-token subset

```powershell
.venv-cuda\Scripts\python.exe scripts/prepare_fineweb_edu.py `
  --download `
  --output-dir data/fineweb_edu `
  --max-train-tokens 10000000 `
  --max-validation-tokens 200000 `
  --shard-size-tokens 10000000 `
  --validation-fraction 0.01 `
  --split-seed 1337 `
  --min-chars 100 `
  --min-score 2.0 `
  --language en
```

Or ingest local Parquet files:

```powershell
.venv-cuda\Scripts\python.exe scripts/prepare_fineweb_edu.py `
  "data/raw/fineweb-edu/*.parquet" `
  --output-dir data/fineweb_edu
```

## Guarantees and provenance

- **Document-level deterministic split:** SHA-256 hash bucketing on `f"{split_seed}:{doc_key}"` prevents train/validation leakage and is independent of input order.
- **Exact deduplication:** SHA-256 over lowercased, whitespace-collapsed text.
- **Filtering:** Minimum/maximum character length, optional educational quality `score` threshold, and optional `language` filter when those columns are present.
- **Sharded storage:** Little-endian `uint16` token streams (`train_00000.bin`, `validation_00000.bin`, ...).
- **Manifest (`manifest.json`):** Records repo, config, pinned revision, source file SHA-256 hashes, filter thresholds, drop/keep counts, tokenizer metadata, split policy, and per-shard SHA-256 checksums.

## Limitations

- Deduplication is exact (normalized SHA-256), not fuzzy MinHash/LSH.
- A subset capped with `--max-train-tokens` must be reported as a subset, not the full FineWeb-Edu corpus.
