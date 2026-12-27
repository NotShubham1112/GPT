# GPT-2 FineWeb-Edu 1,000-Step Baseline Experiment Record

## Scope and context

This record documents the 1,000-step strict-deterministic BF16 GPT-2 124M baseline trained on a pinned, filtered, deduplicated 10M-token subset of FineWeb-Edu. It is kept separate from the earlier Tiny Shakespeare pipeline-validation record ([`docs/gpt2-gpu-experiment-record.md`](gpt2-gpu-experiment-record.md)).

Because this run processes **4,096,000 training tokens** against a 10,000,000-token training stream (~41% of one epoch), it establishes a reproducible baseline for controlled performance and scaling experiments rather than a converged GPT-2 model. It should not be compared against Tiny Shakespeare as a controlled model-quality comparison.

- Repository commit at training time: `8ed6c1b` (`config: add FineWeb-Edu GPT-2 baseline`)
- Training config: [`configs/gpt2-124m-fineweb-edu-1k.toml`](../configs/gpt2-124m-fineweb-edu-1k.toml)
- Run directory (gitignored): `runs/gpt2-fineweb-edu-strict-1000step`

## Hardware and software environment

- GPU: NVIDIA GeForce RTX 3050 6GB Laptop GPU
- Environment: `.venv-cuda`
- OS: Windows 11 (`Windows-11-10.0.26300-SP0`)
- Python: `3.13.12`
- PyTorch: `2.16.0+cu132`
- CUDA runtime: `13.2` (`cuda_available: true`)
- NumPy: `2.4.6`
- PyArrow: `27.0.0`
- tiktoken: `0.14.0`

## Dataset provenance and preprocessing

### Upstream source

- Repository: `HuggingFaceFW/fineweb-edu`
- Configuration: `sample-10BT`
- Pinned revision: `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`
- Shard downloaded: `sample/10BT/000_00000.parquet` (single shard only; ~2.15 GB)
- Local path: `data/raw/fineweb-edu/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/000_00000.parquet`
- Size: `2,152,819,114` bytes (verified against Hugging Face Hub LFS metadata)
- SHA-256: `b1ba7b2ce4cb5ea6ef42dca40263eabb85f37700d01693a68e9b30a31d78e871`

### Filtering, deduplication, and split policy

- Minimum character length: `100` (`max_chars: null`)
- Minimum FineWeb-Edu `score`: `2.0`
- Language filter: `"en"`
- Deduplication: exact SHA-256 over lowercased, whitespace-collapsed text (`deduplicate: true`)
- Split method: deterministic document-level SHA-256 hash bucketing (`seed = 1337`, `validation_fraction_requested = 0.01`)
- Document separator: GPT-2 `<|endoftext|>` token (`50256`) appended to each document
- Storage: sharded little-endian `uint16` token streams (`shard_size_tokens = 10,000,000`)

### Preprocessing statistics

- Rows seen: `11,117`
- Dropped (invalid text / length / score / language): `0 / 0 / 0 / 0`
- Dropped (duplicate): `1`
- Capped docs skipped (train / validation): `1,259 / 0`
- Kept documents (train / validation): `9,734 / 123`
- Output tokens (train / validation / total): `10,000,000 / 200,000 / 10,200,000`
- Document overlap check across all `11,117` rows processed: `0` overlapping document IDs, `0` overlapping normalized text hashes

### Output artifacts and fingerprints

- Dataset manifest schema version: `2`
- `train_00000.bin`: `10,000,000` tokens, `20,000,000` bytes, SHA-256 `5788a34d983907e8006acf53bca26648d725d9d998bf2dfd2dfdd307c5e5d0f1`
- `validation_00000.bin`: `200,000` tokens, `400,000` bytes, SHA-256 `3cf8e292694b49aad431ef9f2396bccd5d3ecf7ba917bdbd5a485f13995ec341`
- Tokenizer SHA-256: `059658e3ad5177078caa46462cd96a64d892a6985964c2a84d89834c5c8bbc51` (`gpt2`, `vocab_size: 50257`, `eot_token_id: 50256`)
- Manifest SHA-256: `76f6f86ef65b3023ee585e405adf8d5b2d21f2cc558e7263f81b316e80a40cdc`

## Model and training configuration

- Architecture: GPT-2 124M (`124,439,808` parameters)
  - `vocab_size = 50257`, `context_length = 1024`, `embedding_dim = 768`
  - `num_heads = 12`, `num_layers = 12`, `expansion_factor = 4`
  - `embedding_dropout = 0.1`, `residual_dropout = 0.1`, `attention_dropout = 0.1`
  - `layer_norm_epsilon = 1e-05`, `initializer_range = 0.02`
- Training:
  - `batch_size = 1`, `sequence_length = 256`, `gradient_accumulation_steps = 16` (4,096 tokens/step)
  - `max_steps = 1000` (4,096,000 training tokens processed)
  - `learning_rate = 0.0003`, `min_lr_ratio = 0.1`, `warmup_steps = 50`
  - `weight_decay = 0.1`, `beta1 = 0.9`, `beta2 = 0.95`, `grad_clip = 1.0`
  - `eval_interval = 100`, `eval_batches = 10`, `checkpoint_interval = 100`
  - `seed = 1337`, `device = "cuda"`, `precision = "bf16"` (auto-selected), `deterministic = true` (strict `warn_only=False`)

## Training curve and resource usage

- Total duration: `1,238.39` seconds (20m 38s)
- Peak allocated VRAM: `2,546.87 MiB`
- Peak reserved VRAM: `2,874.00 MiB`
- CUDA OOM, non-finite loss, or determinism warning: none observed

| Step | Train loss | Val loss (10-batch) | Learning rate | Grad norm | Throughput (tok/s) | Elapsed (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | — | 10.9740 | 6.000e-06 | — | — | 0.66 |
| 100 | 7.6275 | 7.6428 | 2.982e-04 | 0.6624 | 3,374.0 | 122.06 |
| 200 | 7.4419 | 7.3248 | 2.839e-04 | 0.7988 | 3,307.5 | 245.90 |
| 300 | 7.4967 | 7.6426 | 2.568e-04 | 0.6490 | 3,295.5 | 370.19 |
| 400 | 7.5409 | 7.7971 | 2.196e-04 | 0.8261 | 3,333.8 | 493.05 |
| 500 | 7.3681 | 7.4084 | 1.766e-04 | 0.6964 | 3,322.4 | 616.33 |
| 600 | 7.2466 | 7.3041 | 1.323e-04 | 0.6775 | 3,320.6 | 739.69 |
| 700 | 7.2868 | **7.2077** | 9.154e-05 | 0.6692 | 3,265.5 | 865.12 |
| 800 | 7.0984 | 7.4067 | 5.874e-05 | 0.7114 | 3,277.3 | 990.10 |
| 900 | 7.3008 | 7.4232 | 3.746e-05 | 0.6453 | 3,318.8 | 1,113.52 |
| 1,000 | 7.2992 | 7.3978 | 3.000e-05 | 0.6728 | 3,323.2 | 1,236.77 |

## Full held-out evaluation (corrected protocol)

Evaluated `runs/gpt2-fineweb-edu-strict-1000step/checkpoints/best.pt` against the full `validation_00000.bin` stream using [`configs/gpt2-evaluation.toml`](../configs/gpt2-evaluation.toml) after fixing two evaluation issues in `src/gpt/gpt2_evaluation.py`:

1. **Final partial window coverage:** Earlier evaluation scored only `784` full windows (`199,920` targets) and omitted the trailing `79` targets. The evaluator now appends one full-context trailing window with `ignore_index=-100` masking on earlier positions so all `199,999` targets are scored exactly once (`785` windows).
2. **Actual validation shard metadata:** The report now records `validation_file: "validation_00000.bin"` and `validation_files: ["validation_00000.bin"]` from the `schema_version: 2` manifest instead of hardcoding `validation.bin`.

- Checkpoint global step: `700`
- Checkpoint SHA-256: `9e4b6c4d7c7526a399920c68a97bdc9cf6519bb5d50570eb0f9f37ecc924e26c`
- Validation file(s): `validation_00000.bin`
- Protocol: `batch_size = 1`, `sequence_length = 256`, `max_eval_batches = null`, `max_new_tokens = 100`, `temperature = 0.8`, `top_k = 50`, `seed = 1337`
- Windows evaluated: `785 / 785`
- Target tokens evaluated: `199,999` (entire validation stream)
- Held-out cross-entropy loss: **`7.667934`** (previous 784-window value: `7.668098`)
- Held-out perplexity: **`2,138.66`** (previous 784-window value: `2,139.01`)
- Note: The training-time best validation loss (`7.2077`) was measured on 10 sampled batches, whereas the full evaluation scored all `199,999` held-out targets. They come from different evaluation protocols and should not be equated.
- Note: `evaluation.json` recorded `environment.git_commit: null` because the evaluator edits were uncommitted when the report was regenerated.

### Generated continuations (step 700 `best.pt`)

```text
Prompt: The future of artificial intelligence (seed 1337)
The future of artificial intelligence have, is more of, and as as ") we and, can not
 be to
 the.,, as
 you the, as as it the in. the as
 the., as,, of or, in,, and as, and,: to with,). a of
 to at, the and is a way
,, the of, this., a of, if is of, that as on-, it it't of and, the of

Prompt: In a distant land (seed 1338)
In a distant land a, had been. the of by years a of. the of in the to the in,, the, as in, to,, of in, a by. to the had,,, is the of, from,, as as, is, the at, only, the of,. the,,.,,,, this. a of than.,, a in,,,,,, the of, would in,-. the,, of.

Prompt: Once upon a time (seed 1339)
Once upon a time, and, a, have, by the that is that is the of that the, the. the to. the of of as as of, the, is the in, to the. of.,, () a of be, " is. " is much not the or,, it,, and the of. the,, not the., the.., it have the of.,, ()....,,, the and have to of, it
```

## Planned next phase (Phase 4 — controlled performance experiments)

Change one variable at a time against this frozen baseline:

1. Experiment A: Fused AdamW
2. Experiment B: SDPA backend comparison
3. Experiment C: Activation checkpointing
4. Experiment D: Data-loading optimizations
