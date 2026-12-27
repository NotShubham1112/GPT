# Dataset and preprocessing

## Starter dataset

The first end-to-end data example uses Tiny Shakespeare, a small text corpus of approximately 40,000 lines drawn from a variety of Shakespeare plays. It is intended for validating a character-level language-modeling pipeline, not for making claims about broad language understanding.

Dataset source, revision, expected SHA-256, attribution, and licensing caveats are documented in data/README.md.

## Preparation command

From the repository root:

~~~powershell
uv run python scripts/prepare_data.py
~~~

The script downloads the source only when the local raw file is missing. It verifies the pinned SHA-256 before writing the download to data/raw/tinyshakespeare.txt. If the existing raw file has a different checksum, preparation stops rather than overwriting it silently.

To use another UTF-8 file:

~~~powershell
uv run python scripts/prepare_data.py --input-file path/to/corpus.txt
~~~

Optional output and split settings:

~~~powershell
uv run python scripts/prepare_data.py --validation-fraction 0.1 --output-dir data/processed
~~~

## Split policy

The default split is a contiguous tail holdout:

- The first 90% of characters are the training segment.
- The final 10% of characters are the validation segment.
- Character order is preserved.
- No random shuffling or text normalization is applied.

The exact split index and realized character counts are saved in manifest.json. A contiguous split is intentionally chosen for next-character prediction so validation data is not interleaved with training data.

## Generated artifacts

| Artifact | Description |
| --- | --- |
| train.txt | Initial contiguous training segment. |
| validation.txt | Held-out tail segment. |
| tokenizer.json | Versioned character vocabulary. |
| manifest.json | Dataset source, checksum, preprocessing, and artifact checksums. |

The manifest is the record to cite when documenting an experiment. The raw and generated files are ignored by Git; regenerate them using the documented command.

## Integrity and reproducibility

The default source is pinned to an upstream Git commit and checked against a known SHA-256 digest. The manifest includes the raw source checksum and checksums for processed artifacts. The text is decoded as UTF-8 without newline or Unicode normalization, and output files are written without platform-specific newline conversion.

For a custom local corpus, the manifest stores the input filename and checksum, but it cannot make an unshared private file available to another developer. To reproduce that run, provide the same source file separately and verify its checksum.
