# Reproducing the data preparation pipeline

## Requirements

- Python 3.11, 3.12, or 3.13.
- uv.
- Network access for the default Tiny Shakespeare download, or a local UTF-8 text file.

## Fresh checkout

~~~powershell
git clone https://github.com/NotShubham1112/GPT.git
cd GPT
uv sync --locked
uv run python -m unittest discover -s tests -v
~~~

## Prepare the default corpus

~~~powershell
uv run python scripts/prepare_data.py
~~~

The script downloads a commit-pinned text file, verifies its SHA-256 digest, and creates data/raw/ and data/processed/ artifacts. Subsequent runs reuse the raw file only if its checksum still matches.

## Verify the generated files

Inspect:

- data/processed/manifest.json for source and split metadata.
- data/processed/tokenizer.json for the exact vocabulary and token-ID order.
- The artifact SHA-256 values in the manifest.

The preparation process is deterministic for identical source bytes and command-line arguments. File checksums should therefore match across operating systems.

## Test and quality checks

~~~powershell
uv run python -m unittest discover -s tests -v
uvx --from ruff==0.17.7 ruff check .
uvx --from ruff==0.17.7 ruff format --check .
~~~

No model training or PyTorch installation is required for this milestone.
