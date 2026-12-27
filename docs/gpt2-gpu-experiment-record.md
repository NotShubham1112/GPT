# GPT-2 GPU Experiment Record

## Scope and context

This record documents the GPT-2 generation/evaluation pipeline and GPU experiments performed after PR #6 was merged. It covers environment setup, a CPU pipeline smoke test, warning-only and strict CUDA preflights, same-seed repeatability, a 100-step strict CUDA run, held-out evaluation, validation, and an unresolved Windows test issue.

This is a pipeline and determinism record. It makes no claim of GPT-2 model convergence or language-quality improvement.

PR #6 (`feat/gpt2-generation-evaluation`) was merged to `main` as commit `a8955d0`; the latest PR commit was `05218d4`. The PR added GPT-2 generation/evaluation scripts, docs/configuration, and tests. Prior CI passed 132 tests under Python 3.11/3.12/3.13 with 2 expected skips, including tokenizer integration on Python 3.13. These results do not establish trained GPT-2 quality.

The repository HEAD during the local experiment was `a8955d0`. The determinism source/test edits were uncommitted at run time, and `resolved_config.json` records `git_commit: null`; consequently, the checkpoint is tied to its recorded config/data fingerprints but not to a committed determinism-fix revision. No commit or push was made.

The 100-step training run was performed after the strict preflight passed; its results are recorded below.

## Hardware and CUDA environment

- GPU: NVIDIA GeForce RTX 3050 6GB Laptop GPU
- GPU capability: 8.6
- NVIDIA driver: 617.71
- CUDA environment: `.venv-cuda`
- PyTorch: 2.16.0+cu132
- CUDA runtime: 13.2
- CUDA available: yes
- Python: 3.13.12
- NumPy: 2.4.6
- tiktoken: 0.14.0
- Dependency check: `uv pip check` reported all 33 dependencies compatible

The existing CPU `.venv` was retained unchanged with CPU PyTorch 2.16.0+cpu. `.venv-cuda` was created separately.

The runtime package `nvidia-cuda-runtime==13.2.86` initially timed out at `pypi.nvidia.com`. The exact wheel was subsequently installed from public PyPI.

## Dataset and tokenizer identity

The existing local Tiny Shakespeare source `data/raw/tinyshakespeare.txt` was prepared into `data/gpt2`:

- Training tokens: 334646
- Validation tokens: 3380
- Vocabulary size: 50257
- Tokenizer SHA256: `059658e3ad5177078caa46462cd96a64d892a6985964c2a84d89834c5c8bbc51`
- Dataset manifest SHA256: `685f4e0b3df0af0c059472c4bb32ae8e884d32df0631ec0dcea9618cbc2ee1bc`

## CPU pipeline smoke baseline

`runs/gpt2-cpu-smoke` completed a 2-step full 124M-parameter training smoke run:

- Parameters: 124439808
- Global step: 2
- Best validation loss: 9.728266620635987
- CPU throughput: approximately 251.393 tokens/s

Full evaluation was written to `runs/gpt2-cpu-smoke/evaluation.json`:

- Held-out cross-entropy: 9.763702245859
- Perplexity: 17390.898016886487
- Held-out target tokens: 3315
- Evaluation windows: 13

The prompt continuation from this run was degenerate. The result is therefore a pipeline check, not evidence of trained GPT-2 quality.

## Initial warning-only CUDA preflight

The initial CUDA preflight used `runs/gpt2-cuda-preflight-cu132-5step` and `configs/gpt2-124m-colab.toml`:

- Maximum steps: 5
- Warmup: 0
- Microbatch: 1
- Sequence length: 256
- Gradient accumulation: 16
- Seed: 1337
- Precision: BF16
- Dataset: the dataset described above

All 5/5 steps completed:

- Train loss: 9.005782783031464
- Validation loss: 8.696764659881591
- Processed training tokens: 20480
- Logged throughput: 540.927 tokens/s
- Training interval: 42.1938 seconds
- Overall duration: 55.8021 seconds
- Peak allocated memory: 2546.9 MiB
- Peak reserved memory: 2874.0 MiB

This run used `torch.use_deterministic_algorithms(..., warn_only=True)`. It emitted a Flash Attention nondeterministic-algorithm warning.

## Strict determinism change

`src/gpt/training/reproducibility.py` was changed to pass `warn_only=False` instead of warning-only mode.

A regression assertion in `tests/test_training.py` now requires the exact call:

```python
True, warn_only=False
```

The focused test was run red first: the test observed the old value `warn_only=True`. It was then run green after the source change.

## Strict CUDA preflight

The strict CUDA preflight used `runs/gpt2-cuda-preflight-strict-cu132-5step` with the same configuration, seed, and dataset as the warning-only run:

- Maximum steps: 5
- Warmup: 0
- Microbatch: 1
- Sequence length: 256
- Gradient accumulation: 16
- Seed: 1337
- Precision: BF16
- Deterministic mode: strict

All 5/5 steps completed:

- Train loss: 9.005782783031464
- Validation loss: 8.696764659881591
- Gradient norm: 3.9570281505584717
- Processed training tokens: 20480
- Throughput: 2704.7256787441306 tokens/s
- Training interval: 8.1067 seconds
- Total duration: 11.2812 seconds
- Peak allocated memory: 2546.9 MiB
- Peak reserved memory: 2874.0 MiB

The strict run emitted no warning and encountered no CUDA error, out-of-memory failure, or non-finite loss.

Artifacts in the run directory:

- `best.pt`
- `last.pt`
- `metrics.jsonl`
- `resolved_config.json`

## Same-seed strict repeat

The strict repeat run, `runs/gpt2-cuda-preflight-strict-repeat-cu132-5step`, used the same seed and dataset identity as the first strict run.

The following values were exactly identical:

- Train loss: 9.005782783031464
- Validation loss: 8.696764659881591
- Gradient norm: 3.9570281505584717
- Processed token count: 20480
- Seed: 1337
- Tokenizer fingerprint: `059658e3ad5177078caa46462cd96a64d892a6985964c2a84d89834c5c8bbc51`
- Dataset manifest fingerprint: `685f4e0b3df0af0c059472c4bb32ae8e884d32df0631ec0dcea9618cbc2ee1bc`
- Peak allocated memory: 2546.9 MiB
- Peak reserved memory: 2874.0 MiB

The repeat logged 2816.971305792848 tokens/s, a 7.8036-second training interval, and a 10.9854-second total duration.

Throughput varied between strict runs, so runtime values should not be treated as a direct cold-run comparison against the earlier warning-only preflight. The model losses, grad norm, token count, seed, identity fingerprints, and memory values establish same-seed repeatability for the five-step strict execution.

## Strict 100-step CUDA experiment and held-out evaluation

After both strict five-step preflights completed, a fresh run was started from initialization in `runs/gpt2-cuda-strict-100step`; neither five-step checkpoint was resumed. The existing configuration was retained except for `max_steps=100` and the run directory. The configured 50-step warmup remained enabled.

- Completed optimizer steps: 100/100
- Precision: BF16 (automatic selection)
- Batch size / sequence length / gradient accumulation: 1 / 256 / 16
- Seed: 1337; deterministic mode: strict
- Input tokens processed: 409600
- Training loss at step 100: 5.894030302762985
- Best training validation loss: 5.9743610382080075
- Gradient norm at step 100: 0.7901049256324768
- Throughput: 3398.127322396746 tokens/s
- Training interval: 121.0628 seconds
- Total run duration: 124.1660 seconds
- Peak allocated VRAM: 2546.9 MiB
- Peak reserved VRAM: 2874.0 MiB
- CUDA OOM, non-finite loss, or determinism warning: none observed

The training wrapper passed these arguments to the GPT-2 training CLI; it wrapped `Trainer.train` only to reset/read CUDA peak-memory counters:

```text
--config configs/gpt2-124m-colab.toml
--device cuda
--max-steps 100
--run-dir runs/gpt2-cuda-strict-100step
```

`--warmup-steps` was not overridden. Run files are ignored by Git (`runs/*`) and remain local artifacts:

- [`metrics.jsonl`](../runs/gpt2-cuda-strict-100step/metrics.jsonl)
- [`resolved_config.json`](../runs/gpt2-cuda-strict-100step/resolved_config.json)
- [`best.pt`](../runs/gpt2-cuda-strict-100step/checkpoints/best.pt) and [`last.pt`](../runs/gpt2-cuda-strict-100step/checkpoints/last.pt)

The full held-out evaluation was run with the following command and written to [`evaluation.json`](../runs/gpt2-cuda-strict-100step/evaluation.json):

```powershell
.venv-cuda\Scripts\python.exe scripts/evaluate_gpt2.py `
  --checkpoint runs/gpt2-cuda-strict-100step/checkpoints/best.pt `
  --config configs/gpt2-evaluation.toml `
  --data-dir data/gpt2 `
  --output runs/gpt2-cuda-strict-100step/evaluation.json
```

It used the full validation stream:

- Held-out cross-entropy: 6.691789663754976
- Held-out perplexity: 805.7630073751241
- Target tokens evaluated: 3315 across 13 windows
- Checkpoint global step: 100
- Checkpoint SHA256: `35aa87638763f95d171cc62199c09007d9e1639eee29a3396f4e1f5a5e917d89`
- Tokenizer and dataset fingerprints match the recorded Tiny Shakespeare-derived dataset

The evaluation protocol from `configs/gpt2-evaluation.toml` used batch size 1, sequence length 256, all available validation windows (`max_eval_batches = null`), and fixed-prompt generation with 100 new tokens, temperature 0.8, top-k 50, and base seed 1337. Prompt seeds were 1337, 1338, and 1339 for these prompts:

1. `The future of artificial intelligence`
2. `In a distant land`
3. `Once upon a time`

The complete protocol, checkpoint metadata, environment, and generated text are preserved in [`evaluation.json`](../runs/gpt2-cuda-strict-100step/evaluation.json). The generated continuations were:

```text
Prompt: The future of artificial intelligence
The future of artificial intelligence
, I all be,But his:Who'd
,,,To
 R me
 I I,;And I shall by, my, it the
UIO
'll he.
,,And of or, in
, it
, will,Which to with to my's;I to at, am and
JI:This, a love
OUES:
 thou's.
 shall,And,Th all
, it's of;'s,Th

Prompt: In a distant land
In a distant land
, lord
C:And by, a:I, the,That to I
 I,,,And in,
LI:And your of by.
 you thy;,, I thou
, your,, shall to
 is I the, I be,And thou
JI:Now.
S's,And all, I the, it
CTER
L B,, to
 he and
 I in to-.
,,I:

Prompt: Once upon a time
Once upon a time, me
,And have my of
 thou my
S,, that the,' the,'s.
ROM: you
ROM:Your, is the in and to the.
an,; that'd
, be, he to.
CUS
, the of,Th,, this to with.
, will not
ENUS
GL you
ICI:And him
OU:O
KINGENY
, me a, to.
,
```

The training-time best validation loss (5.9744) was measured using the config's sampled validation batches (`eval_batches = 10`), while the final evaluation scored all 3315 held-out targets across 13 windows. These values come from different evaluation protocols and should not be compared as if they were the same estimate.

The 3398.1 tokens/s throughput is measured for this hardware, configuration, and software environment. It is not a general RTX 3050 benchmark and does not demonstrate an optimization improvement.

This 100-step run is a longer pipeline experiment on the small Tiny Shakespeare-derived corpus, not evidence of GPT-2 convergence or general language quality. FineWeb-Edu was not used.

## Validation and command results

- `git diff --check`: passed
- `uvx ruff check src/gpt/training/reproducibility.py tests/test_training.py tests/test_gpt2_stream.py`: passed after the cleanup fix
- `uvx ruff format --check src/gpt/training/reproducibility.py tests/test_training.py tests/test_gpt2_stream.py`: passed
- Strict-determinism regression test: passed
- GPT-2 stream module: 3 passed after the cleanup fix
- Full unittest discovery before cleanup: 132 passed, 2 skipped, 1 Windows cleanup error
- Full unittest discovery after cleanup: 133 tests passed, 2 skipped, no errors

The determinism implementation changes are limited to:

- `src/gpt/training/reproducibility.py`
- `tests/test_training.py`

No commit or push had been made when this record was first drafted.

### Windows memmap cleanup fix

Before the fix, full unittest discovery and isolated `pytest tests/test_gpt2_stream.py -vv` reproduced `PermissionError: WinError 32` while `TemporaryDirectory` tried to remove `train.bin`. The cause was that the test retained both returned NumPy memmaps until after the temporary directory attempted cleanup.

`tests/test_gpt2_stream.py` now closes each mapping's underlying `_mmap` in a `finally` block nested inside the `TemporaryDirectory` context, so mappings close before Windows removes the files. The focused stream module then passed all 3 tests, and full unittest discovery passed all 133 tests with 2 skips and no errors. No production loader behavior was changed.

This test-maintenance fix is separate from the CUDA training/determinism changes.

## Current status and remaining work

The 124M GPT-2 path has now completed the CPU pipeline smoke, warning-only CUDA preflight, strict CUDA preflight and same-seed repeat, and strict 100-step CUDA experiment with full held-out evaluation. The five-step strict repeat matched training and validation losses, gradient norm, token count, identity fingerprints, and memory peaks exactly.

The measured peak allocation was about 2.55 GiB and peak reservation about 2.87 GiB on a 6 GiB GPU for this exact configuration. That establishes headroom for this run configuration; it is not a broader device-capacity or performance benchmark. No optimization comparison was performed.

The Windows memmap cleanup test issue is resolved locally, and the complete suite passes with the two existing skips.

Before the next training experiment, use a larger corpus only after documenting its source, license/usage terms, revision, filtering, and checksum/provenance. Tiny Shakespeare is only a pipeline-validation corpus and supports no GPT-2 quality claim.

At experiment time, repository HEAD was `a8955d0`; the determinism source/test edits were uncommitted, and the run's resolved metadata has `git_commit: null`. The workspace also has a broad `README.md` rewrite (Git reports 123 insertions and 576 deletions) and an untracked `images/` directory with four SVGs linked by that README. `_tmp_scan.txt` appeared in an earlier status and its contents looked like README scan findings, but its provenance was unclear; it was absent in the final existence check, and it was not removed by this task. These items are outside the experiment and should be reviewed separately. Do not stage or commit unrelated workspace files without reviewing their diffs and purpose.