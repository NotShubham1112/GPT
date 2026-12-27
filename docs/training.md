# Training and checkpoints

## Quick start

Prepare the dataset if it has not already been generated:

~~~powershell
uv run python scripts/prepare_data.py
~~~

Run the starter configuration:

~~~powershell
uv run python scripts/train.py --config configs/tiny.toml
~~~

The default configuration is intentionally small: a four-layer, 128-dimensional model with a 128-token context, batch size 16, and 2,000 optimizer steps. It is a first training experiment, not a promised convergence setting or benchmark.

## Configuration

The trainer uses TOML, parsed by Python's standard-library tomllib. The example at configs/tiny.toml contains four sections:

| Section | Responsibility |
| --- | --- |
| model | GPT architecture dimensions and dropout. Vocabulary size is derived from tokenizer.json. |
| training | Batch shape, optimizer, schedule, gradient handling, seed, device, and precision. |
| data | Processed dataset directory. |
| run | Output directory for resolved configuration, metrics, and checkpoints. |

TrainingConfig validates numeric ranges and rejects unknown keys. The CLI supports explicit overrides for device, maximum steps, warmup steps, and output directory:

~~~powershell
uv run python scripts/train.py --config configs/tiny.toml --device cpu
uv run python scripts/train.py --config configs/tiny.toml --max-steps 10 --warmup-steps 0
uv run python scripts/train.py --config configs/tiny.toml --run-dir runs/cpu-smoke
~~~

## Training loop

Each optimizer step performs the following:

1. Sample one or more random context windows from the training token stream.
2. Convert input and one-token-shifted target windows to torch.long tensors.
3. Run the GPT forward pass and compute mean cross-entropy loss.
4. Divide the loss by gradient_accumulation_steps and accumulate gradients.
5. Unscale mixed-precision gradients when needed.
6. Clip the global gradient norm.
7. Apply the AdamW optimizer update.
8. Advance the warmup + cosine learning-rate schedule only after a successful optimizer update.

The trainer reports the training loss averaged across microbatches at evaluation points. The validation loss is the mean over eval_batches freshly sampled validation windows.

## Optimizer and schedule

The starter uses AdamW with configurable learning rate, betas, and weight decay. The learning-rate schedule linearly warms up for warmup_steps, then decays using a cosine curve to min_lr_ratio times the initial learning rate.

Gradient clipping uses torch.nn.utils.clip_grad_norm_ with a configurable maximum norm. Gradient accumulation allows a larger effective batch without storing every microbatch's activations simultaneously.

## Device and precision behavior

- device = "auto" selects CUDA when available and CPU otherwise.
- precision = "auto" selects FP32 on CPU. On CUDA it prefers BF16 when the GPU reports support, otherwise FP16.
- FP16 uses torch.amp.GradScaler. BF16 does not require gradient scaling.
- Explicit FP16/BF16 requests require CUDA. CPU training uses FP32.
- The effective device and precision are written to resolved_config.json.

Mixed precision is optional. Keep FP32 as the debugging baseline when investigating numerical issues.

## Reproducibility

The configured seed initializes Python, NumPy, PyTorch CPU, and CUDA random generators. Dataset-window samplers use separate seeded random.Random instances so their states can be saved and restored independently.

Deterministic PyTorch algorithms are requested by default with warn_only=True. Some backend operations and cross-device/version differences may still prevent bit-for-bit identical training. The resolved configuration records software versions and hardware.

The run directory contains:

~~~text
runs/tiny-shakespeare/
├── resolved_config.json
├── metrics.jsonl
└── checkpoints/
    ├── best.pt
    └── last.pt
~~~

metrics.jsonl is append-only and records step, training loss, validation loss, learning rate, gradient norm, elapsed time, token count, and measured throughput at each evaluation point. Step 0 records the initial validation baseline.

## Checkpoint contents and resume

A full training checkpoint stores:

- Model weights.
- AdamW state.
- Learning-rate scheduler state.
- Mixed-precision scaler state.
- GPT and training configurations.
- Global optimizer step and best validation loss.
- Python, NumPy, PyTorch CPU/CUDA RNG states.
- Independent train/validation batch-sampler RNG states.
- Tokenizer and dataset-manifest SHA-256 checksums.
- Accumulated elapsed time.

The last.pt checkpoint is updated at checkpoint_interval and at the final step. best.pt is saved whenever validation loss improves.

Resume the default run:

~~~powershell
uv run python scripts/train.py --config configs/tiny.toml --resume
~~~

Or resume from a specific checkpoint:

~~~powershell
uv run python scripts/train.py --config configs/tiny.toml --resume-from runs/tiny-shakespeare/checkpoints/last.pt
~~~

Resume requires the same model, dataset, tokenizer, and training hyperparameters. max_steps may remain unchanged or be increased to extend a run. It may not be reduced below the value recorded in the checkpoint. Use the same configuration file for the most faithful continuation.

**Checkpoint security:** PyTorch checkpoints use Python/NumPy RNG state, so loading uses weights_only=False. Only load checkpoints produced by this project or from another source you explicitly trust. Do not load unknown checkpoint files.

## Resource guidance

Start with the tiny configuration and monitor GPU memory. If CUDA runs out of memory, reduce batch_size first, then context_length and embedding_dim/num_layers as needed. Record the effective configuration when comparing runs. CPU mode is supported for correctness and short smoke tests, but full training will be slower.

No benchmark or convergence claim should be made until a real run's configuration, validation metrics, and environment have been recorded.
