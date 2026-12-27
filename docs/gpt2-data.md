# GPT-2 Dataset Preparation

This pipeline converts locally supplied UTF-8 text files into deterministic GPT-2
token streams. It does not download a corpus or silently select a training
subset. This keeps dataset selection, licensing, filtering, and provenance
explicit.

## Prepare a corpus

Install the optional canonical tokenizer dependency:

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements-gpt2.txt
```

Place the chosen, licensed text shards in a local directory, then run:

```powershell
uv run python scripts/prepare_gpt2_data.py data\fineweb_edu_subset\*.txt --output-dir data\gpt2 --validation-fraction 0.01
```

The command processes files in lexicographic absolute-path order. Each file is
treated as a document and terminated with GPT-2's end-of-text token. Text is
UTF-8 decoded without normalization. The final validation split is a
contiguous tail of the token stream; documents are not shuffled.

## Artifacts

- `train.bin`: little-endian-compatible uint16 token IDs on standard
  little-endian hosts.
- `validation.bin`: held-out uint16 token IDs.
- `manifest.json`: source paths, source SHA-256 hashes, tokenizer identity,
  split policy, token counts, storage dtype, and output checksums.

GPT-2's 50,257-token vocabulary fits in uint16. The manifest is the dataset
identity record; training must verify its artifact checksums before use.

## Determinism and limitations

Given identical source bytes, tokenizer version, and input paths, the output
token stream and split are deterministic. Files are sorted before processing.
The preparation routine makes two tokenization passes so it can calculate the
split boundary without retaining the complete corpus in RAM. Each individual
text file is still read into memory, so split very large corpora into
moderately sized text shards before running this command.

This is a local-file ingestion layer, not a FineWeb-Edu downloader, parquet
reader, deduplicator, or quality-filtering pipeline. Record the upstream
dataset revision, filters, license, and subset-selection procedure alongside
the source files before making research claims. Do not describe a locally
selected subset as the full FineWeb-Edu corpus.

The data pipeline is intentionally separate from the existing character-level
Tiny Shakespeare pipeline. It does not change `data/processed` or the
character-model trainer.
