# Reproducing the GPT project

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

The script downloads a commit-pinned text file, verifies its SHA-256 digest, and creates
data/raw/ and data/processed/ artifacts. Subsequent runs reuse the raw file only if
its checksum still matches.

## Train the starter GPT

~~~powershell
uv run python scripts/train.py --config configs/tiny.toml
~~~

The default training run writes resolved_config.json, metrics.jsonl, and checkpoints
under runs/tiny-shakespeare/. Local run artifacts are ignored by Git.

Resume from the last checkpoint:

~~~powershell
uv run python scripts/train.py --config configs/tiny.toml --resume
~~~

To run a short CPU smoke experiment without changing the tracked config:

~~~powershell
uv run python scripts/train.py --config configs/tiny.toml --device cpu --max-steps 10 --warmup-steps 0 --run-dir runs/cpu-smoke
~~~

## Generate text

Use the checkpoint and tokenizer produced by the same training run:

~~~powershell
uv run python scripts/generate.py --checkpoint runs/tiny-shakespeare/checkpoints/best.pt --tokenizer data/processed/tokenizer.json --prompt "ROMEO: " --max-new-tokens 200 --temperature 0.8 --top-k 20 --seed 1337
~~~

Add --output runs/tiny-shakespeare/samples/romeo.json to save generated text and
decoding metadata. See generation.md for sampling, checkpoint compatibility, and
security notes.

## Evaluate a checkpoint

Measure held-out cross-entropy/perplexity on the processed validation split and generate
from the fixed prompts in configs/evaluation.toml:

~~~powershell
uv run python scripts/evaluate.py --checkpoint runs/tiny-shakespeare/checkpoints/best.pt --output runs/tiny-shakespeare/evaluation.json
~~~

Repeat --checkpoint to compare checkpoints under the same protocol:

~~~powershell
uv run python scripts/evaluate.py --checkpoint runs/cpu-smoke/checkpoints/best.pt --checkpoint runs/tiny-shakespeare/checkpoints/best.pt --output runs/evaluation/comparison.json
~~~

The CLI verifies dataset, tokenizer, and checkpoint fingerprints before measuring full
non-overlapping validation windows. Use --max-eval-batches to run a smaller deterministic
smoke check. See evaluation.md for the protocol, report fields, and limitations.

## Verify the generated files

Inspect:

- data/processed/manifest.json for source and split metadata.
- data/processed/tokenizer.json for the exact vocabulary and token-ID order.
- runs/tiny-shakespeare/resolved_config.json for model, optimizer, device, precision,
  and data fingerprints.
- runs/tiny-shakespeare/metrics.jsonl for step-wise training and validation measurements.
- runs/tiny-shakespeare/checkpoints/last.pt and best.pt for resumable and best-validation
  model states.
- runs/tiny-shakespeare/evaluation.json for held-out loss/perplexity, fixed-prompt
  samples, protocol settings, and checkpoint/dataset fingerprints.

The preparation process is deterministic for identical source bytes and command-line
arguments. Training additionally records random seeds and RNG state, but bit-for-bit
identity across different hardware and software stacks is not guaranteed.

## Test and quality checks

~~~powershell
uv run python -m unittest discover -s tests -v
uvx --from ruff==0.17.7 ruff check .
uvx --from ruff==0.17.7 ruff format --check .
~~~
