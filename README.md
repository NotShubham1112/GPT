# GPT from Scratch

A from-scratch GPT-style language model in PyTorch, with a character-level baseline and a separate GPT-2 124M training path. The repo covers data preparation, tokenization, model code, training, checkpointing, generation, evaluation, and tests.

## Architecture

### Dataset preparation pipeline

![Dataset preparation pipeline from a pinned source to verified processed artifacts](docs/images/data_pipeline.svg)

### Tokenization and batching

![Text encoded to token IDs and split into shifted input and target batches](docs/images/tokenizer_batching.svg)

### Transformer block

![Pre-LayerNorm Transformer block with causal attention, feed-forward network, and residual connections](docs/images/transformer_block.svg)

## What's in this repo

- **Character-level baseline (Tiny Shakespeare).** A small, inspectable end-to-end path: prepare data, train, generate, evaluate.
- **GPT-2 124M path.** GPT-2 byte-level BPE tokenization, a reference GPT-2-style model, deterministic token-stream preparation, training with checkpoints, checkpoint-based generation, and held-out evaluation.
- **Docs and tests.** Architecture, tokenizer, data, training, generation, evaluation, and reproduction notes live in [`docs/`](docs/). Tests cover the tokenizer, data pipeline, model, training, generation, and evaluation.

## Project structure

```text
GPT/
├── configs/                  # Training and evaluation TOML configs
├── data/                     # Local datasets and processed artifacts (gitignored)
├── docs/                     # Architecture, data, training, evaluation notes
│   └── images/               # Diagram sources (SVG)
├── scripts/                  # Data prep, training, generation, evaluation entry points
├── src/gpt/                  # Package source
│   ├── data/                 # Dataset prep, splitting, batching, GPT-2 stream
│   ├── model/                # Embeddings, attention, MLP, Transformer block, GPT
│   ├── tokenizer/            # Character tokenizer and GPT-2 BPE tokenizer
│   ├── training/             # Config, reproducibility, checkpoints, trainer
│   ├── evaluation.py
│   └── generation.py
├── tests/                    # Unit and regression tests
└── runs/                     # Local run outputs and checkpoints (gitignored)
```

## Getting started

Requires Python 3.11-3.13 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/NotShubham1112/GPT.git
cd GPT

# Create the environment and install dependencies from the lockfile.
uv sync --locked

# Run the smoke tests.
uv run python -m unittest discover -s tests -v

# Lint and format checks (same as CI).
uvx --from ruff==0.17.7 ruff check .
uvx --from ruff==0.17.7 ruff format --check .
```

PyTorch and NumPy are locked dependencies. CPU execution works for the unit tests and the small character-level workflow.

## Character-level baseline (Tiny Shakespeare)

```bash
# Download and prepare the Tiny Shakespeare corpus.
uv run python scripts/prepare_data.py

# Train the small starter config (writes to runs/, which is gitignored).
uv run python scripts/train.py --config configs/tiny.toml

# Generate from a trained checkpoint.
uv run python scripts/generate.py \
  --checkpoint runs/tiny-shakespeare/checkpoints/best.pt \
  --tokenizer data/processed/tokenizer.json \
  --prompt "ROMEO: " \
  --max-new-tokens 200 \
  --temperature 0.8 \
  --top-k 20 \
  --seed 1337

# Evaluate held-out loss/perplexity and fixed prompts.
uv run python scripts/evaluate.py \
  --checkpoint runs/tiny-shakespeare/checkpoints/best.pt \
  --output runs/tiny-shakespeare/evaluation.json
```

## GPT-2 124M path

The GPT-2 tokenizer and model live alongside the character baseline, not on top of it. The data-preparation command builds checksummed uint16 token streams and a provenance manifest from local UTF-8 text; it does not download FineWeb-Edu or run corpus filtering/deduplication.

Install the optional GPT-2 tokenizer dependency before preparing data, generating, or evaluating:

```bash
uv pip install --python .venv/Scripts/python.exe -r requirements-gpt2.txt
# On Linux/macOS, use .venv/bin/python
```

```bash
# Prepare local UTF-8 corpus shards into GPT-2 token streams.
uv run python scripts/prepare_gpt2_data.py "data/raw/*.txt" --output-dir data/gpt2

# Train (example: CUDA run with a TOML config).
uv run python scripts/train_gpt2.py \
  --config configs/gpt2-124m-colab.toml \
  --device cuda \
  --max-steps 100 \
  --run-dir runs/gpt2-cuda-strict-100step

# Evaluate a checkpoint against the held-out split.
uv run python scripts/evaluate_gpt2.py \
  --checkpoint runs/gpt2-cuda-strict-100step/checkpoints/best.pt \
  --config configs/gpt2-evaluation.toml \
  --data-dir data/gpt2 \
  --output runs/gpt2-cuda-strict-100step/evaluation.json

# Generate from a GPT-2 checkpoint.
uv run python scripts/generate_gpt2.py \
  --checkpoint runs/gpt2-cuda-strict-100step/checkpoints/best.pt \
  --prompt "The meaning of life is" \
  --max-new-tokens 50
```

For the full plan and notes, see [`docs/gpt2-124m.md`](docs/gpt2-124m.md), [`docs/gpt2-training.md`](docs/gpt2-training.md), and [`docs/gpt2-data.md`](docs/gpt2-data.md).

### Default GPT-2 experiment config (`configs/gpt2-124m-colab.toml`)

- Seed: `1337` (deterministic mode)
- Precision: `auto` (BF16 on supported CUDA GPUs)
- Batch size: `1`, sequence length: `256`, gradient accumulation: `16`
- Warmup: `50` steps, max steps: `1000` (override with `--max-steps` for smoke runs)

## Reproducibility notes

Deterministic mode is validated by back-to-back 5-step same-seed CUDA preflight runs (RTX 3050 6GB Laptop GPU, BF16, `warmup_steps = 0`, 0 nondeterminism warnings; full details in [`docs/gpt2-gpu-experiment-record.md`](docs/gpt2-gpu-experiment-record.md)):

| Measurement | Strict run | Same-seed repeat |
| --- | ---: | ---: |
| Peak allocated VRAM | 2,546.9 MiB | 2,546.9 MiB |
| Peak reserved VRAM | 2,874.0 MiB | 2,874.0 MiB |
| Training loss (step 5) | 9.0058 | 9.0058 |
| Validation loss (step 5) | 8.6968 | 8.6968 |
| Throughput | 2,704.7 tok/s | 2,817.0 tok/s |

Current smoke/preflight and 100-step runs use a small Tiny Shakespeare-derived corpus to verify the pipeline and determinism, not to claim model convergence or language quality. Throughput varies between runs and is not a general hardware benchmark.

## Testing

```bash
# Unit tests (character baseline + GPT-2 components)
uv run python -m unittest discover -s tests -v

# Lint / format
uvx --from ruff==0.17.7 ruff check .
uvx --from ruff==0.17.7 ruff format --check .
```

## Documentation

- [`docs/architecture.md`](docs/architecture.md) - character-level model architecture and tensor shapes
- [`docs/tokenizer.md`](docs/tokenizer.md) - character tokenizer contract
- [`docs/dataset.md`](docs/dataset.md) - character-level data preparation and batching
- [`docs/training.md`](docs/training.md) - training loop and checkpoints
- [`docs/generation.md`](docs/generation.md) - autoregressive decoding
- [`docs/evaluation.md`](docs/evaluation.md) - evaluation metrics and reports
- [`docs/reproduction.md`](docs/reproduction.md) - step-by-step reproduction
- [`docs/gpt2-124m.md`](docs/gpt2-124m.md) - GPT-2 124M plan and gates
- [`docs/gpt2-architecture.md`](docs/gpt2-architecture.md) - GPT-2 124M architecture and parameter layout
- [`docs/gpt2-data.md`](docs/gpt2-data.md) - GPT-2 token-stream preparation and provenance
- [`docs/gpt2-training.md`](docs/gpt2-training.md) - GPT-2 training loop and configuration
- [`docs/gpt2-generation-evaluation.md`](docs/gpt2-generation-evaluation.md) - GPT-2 generation and evaluation protocol
- [`docs/gpt2-gpu-experiment-record.md`](docs/gpt2-gpu-experiment-record.md) - strict CUDA preflight and 100-step experiment record

## Status

The character-level baseline (Milestones 0-4) is implemented. The GPT-2 124M path includes the tokenizer, reference architecture, deterministic token-stream preparation, training/checkpointing, checkpoint-based generation, and deterministic held-out evaluation. GPU profiling and measured optimization experiments are still open.
