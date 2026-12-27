# GPT-2 generation and held-out evaluation

## Checkpoint-based generation

The GPT-2 path has its own inference CLI and does not use the character-tokenizer
loader. It loads the GPT-2 model configuration and weights from a trusted training
checkpoint, constructs the canonical GPT-2 byte-level BPE tokenizer, and compares
its canonical metadata fingerprint with the fingerprint stored in the checkpoint.

Example:

~~~powershell
uv pip install --python .venv\Scripts\python.exe -r requirements-gpt2.txt
uv run python scripts/generate_gpt2.py --checkpoint runs/gpt2-124m/checkpoints/best.pt --prompt "The future of artificial intelligence" --max-new-tokens 100 --temperature 0.8 --top-k 50 --seed 1337 --device auto
~~~

Use --output to write a JSON record containing generated text, checkpoint SHA-256,
training step, tokenizer fingerprint, dataset-manifest fingerprint, device, and
sampling settings. The CLI prints generated text to standard output.

The generator uses autoregressive sampling with temperature and optional top-k
filtering. It crops the context to the model's configured maximum and restores the
model's original train/eval mode after generation. A KV cache is not implemented:
the full available context is recomputed for each generated token.

Only load checkpoints from trusted sources. The training checkpoint includes
pickle-backed state and uses the project's trusted checkpoint loader.

## Held-out evaluation

The evaluator verifies the GPT-2 token-stream manifest and both binary artifact
checksums before evaluation. It checks the canonical tokenizer metadata fingerprint
and rejects checkpoints whose tokenizer or dataset-manifest fingerprint differs
from the selected data directory.

Example:

~~~powershell
uv run python scripts/evaluate_gpt2.py --checkpoint runs/gpt2-124m/checkpoints/best.pt --config configs/gpt2-evaluation.toml --data-dir data/gpt2 --device auto --output runs/gpt2-124m/evaluation.json
~~~

Repeat --checkpoint to compare multiple checkpoints under the exact same held-out
stream and evaluation protocol. Use --max-eval-batches for a capped smoke evaluation;
omit it to evaluate the full validation stream. The protocol records the batch size,
sequence length, cap, generation length, temperature, top-k, and seed.

### Cross-entropy and perplexity protocol

For sequence length L, each evaluation window contains L input tokens and GPT-2's
shifted loss scores the next L-1 tokens. Windows begin at indices 0, L-1, 2(L-1),
and so on. This one-token overlap between inputs ensures each evaluated target token
is counted exactly once. The report records available windows, evaluated windows,
target tokens evaluated, mean token cross-entropy, and perplexity exp(loss).

The final incomplete window is excluded. A capped run evaluates the first
max_eval_batches * batch_size windows and reports that cap explicitly. Comparisons
are meaningful only when checkpoints use the same tokenizer, manifest, and protocol.

### Fixed-prompt generations

Each prompt uses seed + its zero-based prompt index, so repeated runs with the same
checkpoint, device, prompt list, and software stack reproduce the same sample tokens.
Generated samples are qualitative inspection artifacts, not a benchmark or evidence
of convergence.

### Report contents

The JSON report contains the selected device, dataset and tokenizer fingerprints,
validation token count, resolved protocol, environment, and one result per checkpoint.
Each checkpoint record includes its path and SHA-256, global training step, best
recorded training validation loss, model configuration and parameter count. Each
result also includes held-out cross-entropy/perplexity and fixed-prompt generations.

The checkpoint's recorded best validation loss is training-loop metadata; the
independent held-out result in this report is calculated by this evaluation protocol.
Do not conflate the two values.

## Limitations

- This is held-out validation evaluation, not a separate test benchmark.
- A short capped evaluation is a smoke check, not a final quality result.
- Perplexity is defined over GPT-2's 50,257-token byte-level BPE vocabulary and
  should not be compared directly with character-tokenizer perplexity.
- Generation recomputes attention at every step and does not implement a KV cache.
- No OpenAI pretrained checkpoint is loaded. This evaluates the trained weights
  produced by this repository's GPT-2 training path.
