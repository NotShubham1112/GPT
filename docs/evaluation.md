# Evaluation and experiment comparison

## Protocol

The evaluation CLI measures a trusted training checkpoint on the processed held-out
validation split and on a fixed set of prompts. One run records:

- **Held-out cross-entropy:** mean cross-entropy loss per predicted token on deterministic
  validation windows.
- **Held-out perplexity:** `exp(cross_entropy_loss)` using the character-level vocabulary.
- **Fixed-prompt continuations:** one seeded continuation per configured prompt.

Validation windows are non-overlapping and start at token index 0. Each window has
`sequence_length` input tokens and the shifted next-token targets. Windows advance by
`sequence_length`, so the final remainder shorter than a full window is not evaluated. The
report records both `available_windows` and `windows_evaluated`; if `max_eval_batches` is
set, only the first `max_eval_batches * batch_size` windows are evaluated and the report
makes that cap explicit. Windows are identical for every checkpoint in a comparison.

## Compatibility checks

Before computing metrics, the evaluator verifies:

- The processed dataset manifest checksums for `validation.txt` and `tokenizer.json`.
- The tokenizer vocabulary size matches the dataset manifest.
- Each checkpoint's tokenizer SHA-256 matches `tokenizer.json`.
- Each checkpoint's `dataset_manifest_sha256` matches the current `manifest.json`.
- The checkpoint model configuration matches the loaded model state.

A mismatched tokenizer or dataset is rejected rather than evaluated. Checkpoints are
loaded from trusted project runs only; PyTorch training checkpoints use pickle-backed
serialization (`weights_only=False`), so loading an untrusted file can execute arbitrary
code.

## Fixed prompts and sampling

`configs/evaluation.toml` defines the protocol defaults and fixed prompts. The
`[protocol]` table sets batch size, sequence length, optional batch cap, generation
length, temperature, top-k, and seed. Prompt `i` uses seed `seed + i`, temperature, top-k,
and `max_new_tokens` from the same protocol. Each result records the prompt, seed, token
counts, and complete generated text.

Generation uses the same autoregressive sampling implementation as
[scripts/generate.py](../scripts/generate.py). The generated samples are deterministic
for a fixed checkpoint, device, and software stack, but they are not a measure of
language quality and should not be presented as benchmark text.

## Commands

Evaluate the starter run on the full validation split:

```powershell
uv run python scripts/evaluate.py --checkpoint runs/tiny-shakespeare/checkpoints/best.pt --output runs/tiny-shakespeare/evaluation.json
```

The evaluation command prints the JSON report to standard output and, with `--output`,
also writes it atomically to the requested path. Compare multiple checkpoints under the
same protocol by repeating `--checkpoint`:

```powershell
uv run python scripts/evaluate.py --checkpoint runs/cpu-smoke/checkpoints/best.pt --checkpoint runs/tiny-shakespeare/checkpoints/best.pt --output runs/evaluation/comparison.json
```

Useful overrides include `--data-dir`, `--device`, `--max-eval-batches`,
`--batch-size`, `--sequence-length`, `--max-new-tokens`, `--temperature`, `--top-k`, and
`--seed`. Override values are recorded in the report's `protocol` section.

Run a quick capped smoke evaluation:

```powershell
uv run python scripts/evaluate.py --checkpoint runs/cpu-smoke/checkpoints/best.pt --max-eval-batches 4 --device cpu --output runs/cpu-smoke/evaluation.json
```

## Report contents

The JSON report has `schema_version`, resolved `device`, dataset fingerprints
(`validation_sha256`, `tokenizer_sha256`, `manifest_sha256`), token counts, the resolved
`protocol`, and one entry per checkpoint under `results`:

- `checkpoint`: path, SHA-256, global step, recorded best validation loss, model
  configuration, parameter count, and compatibility fingerprints.
- `held_out`: `cross_entropy_loss`, `perplexity`, `available_windows`,
  `windows_evaluated`, and `target_tokens_evaluated`.
- `prompt_generations`: per-prompt seed, prompt token count, generated token count,
  new-token count, and generated text.

Environment details are recorded under `environment`. Reports and checkpoints are local
ignored artifacts; do not commit them to Git.

## Limitations

- This is held-out validation loss and sampled generation, not a separate held-out test
  benchmark or a claim of convergence.
- Perplexity is defined on the character-level tokenizer. Values are not comparable across
  different tokenizers or granularities without stating the tokenization basis.
- The final validation remainder tokens are excluded from full-window evaluation.
- Exact floating-point values can differ across devices, PyTorch/CUDA versions, and
  hardware. Get the same checkpoint, dataset, configuration, and environment for the
  closest reproduction.
- A 10-step CPU smoke checkpoint exists only to verify mechanics and is not a meaningful
  quality baseline. Always state the checkpoint step and configuration alongside any
  reported metric.
