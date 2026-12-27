# GPT-2 training

## Entry point

The GPT-2 training path is separate from the Tiny Shakespeare character-model CLI.
It reuses the tested optimizer/checkpoint engine in `gpt.training.Trainer`, while
constructing `GPT2LMHeadModel` and loading GPT-2's uint16 token streams.

Install the optional canonical tokenizer package before preparing text data:

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements-gpt2.txt
uv run python scripts/prepare_gpt2_data.py 'data/fineweb_edu_subset/*.txt' --output-dir data/gpt2 --validation-fraction 0.01
```

Then run:

```powershell
uv run python scripts/train_gpt2.py --config configs/gpt2-124m-colab.toml --device auto
```

Resume from the run's last checkpoint:

```powershell
uv run python scripts/train_gpt2.py --config configs/gpt2-124m-colab.toml --resume
```

A specific trusted checkpoint can be selected with `--resume-from PATH`.
The CLI validates the manifest, storage format, tokenizer identity, token counts,
artifact checksums, and token-ID range before training. Checkpoints bind to both
the tokenizer metadata fingerprint and dataset manifest fingerprint.

## Initial hardware configuration

The checked-in configuration starts at microbatch 1, sequence length 256, and
gradient accumulation 16. It selects CUDA and precision automatically when
available; FP16 uses gradient scaling, BF16 is selected only when supported,
and CPU falls back to FP32. These are starting settings, not a guarantee that
the full 124M model fits every 6 GB GPU configuration. Reduce sequence length
or use a smaller test configuration if the first allocation fails.

The first run should be a short smoke test, for example:

```powershell
uv run python scripts/train_gpt2.py --config configs/gpt2-124m-colab.toml --max-steps 2 --warmup-steps 0 --device cpu --run-dir runs/gpt2-cpu-smoke
```

The 124M CPU smoke is for pipeline correctness only and will be slow. It is not
a convergence or model-quality experiment. Use a reduced GPT2Config for fast
unit tests; do not mistake those tests for 124M training.

## Reproducibility and limits

The run records model/training configuration, runtime environment, parameter
count, tokenizer and dataset fingerprints, validation loss, gradient norm,
learning rate, elapsed time, and tokens per second. Resume requires the same
model, data, tokenizer, and training settings; only increasing `max_steps` is
permitted.

No FineWeb-Edu corpus download, cloud runtime creation, or training run is
performed by this code change. The data-preparation command accepts local UTF-8
text files; source revision, licensing, filtering, and subset provenance remain
the user's responsibility and must be recorded before research claims.

This milestone establishes a GPT-2 training path. It does not claim that mixed
precision, gradient accumulation, or any optimizer configuration improves
throughput or quality. Those require controlled benchmarks on the target GPU.
