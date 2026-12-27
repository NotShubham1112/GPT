# GPT from Scratch

A reproducible, well-documented implementation of a GPT-style, decoder-only language model using PyTorch.

> **Project status:** The original character-level workflow (Milestones 0–4) is implemented. The separate GPT-2 124M path includes the canonical tokenizer, reference architecture, deterministic token-stream preparation, a tested training/checkpoint path, checkpoint-based generation, and deterministic held-out evaluation. GPU profiling and measured optimization experiments remain outstanding.

The goal is to understand and implement the complete language-modeling workflow—not just produce text from a Transformer: data preparation, tokenization, model architecture, training, checkpointing, generation, evaluation, and reproducible experiments.

---

## Table of contents

- [Getting started](#getting-started)
- [Architecture diagrams](#architecture-diagrams)
- [Project goals](#project-goals)
- [Scope and non-goals](#scope-and-non-goals)
- [Intended architecture](#intended-architecture)
- [Repository layout](#repository-layout)
- [Development principles](#development-principles)
- [Reproducibility contract](#reproducibility-contract)
- [Testing and quality standards](#testing-and-quality-standards)
- [Experiment and result policy](#experiment-and-result-policy)
- [Roadmap and acceptance criteria](#roadmap-and-acceptance-criteria)
- [Environment and resource considerations](#environment-and-resource-considerations)
- [Documentation requirements](#documentation-requirements)
- [Instructions for AI coding agents](#instructions-for-ai-coding-agents)
- [References](#references)

---

## Getting started

This repository supports Python 3.11–3.13 and uses [uv](https://docs.astral.sh/uv/) for environment and dependency management.

```bash
# Install uv first: https://docs.astral.sh/uv/getting-started/installation/
git clone https://github.com/NotShubham1112/GPT.git
cd GPT

# Create the environment and install the project from the lockfile.
uv sync --locked

# Run the smoke tests.
uv run python -m unittest discover -s tests -v

# Download and prepare the Tiny Shakespeare starter corpus.
uv run python scripts/prepare_data.py

# Train the starter GPT configuration (writes to ignored runs/).
uv run python scripts/train.py --config configs/tiny.toml

# Generate from a trained checkpoint (after training completes).
uv run python scripts/generate.py --checkpoint runs/tiny-shakespeare/checkpoints/best.pt --tokenizer data/processed/tokenizer.json --prompt "ROMEO: " --max-new-tokens 200 --temperature 0.8 --top-k 20 --seed 1337

# Evaluate held-out loss/perplexity and fixed prompts.
uv run python scripts/evaluate.py --checkpoint runs/tiny-shakespeare/checkpoints/best.pt --output runs/tiny-shakespeare/evaluation.json

# Run the same lint and formatting checks used in CI.
uvx --from ruff==0.17.7 ruff check .
uvx --from ruff==0.17.7 ruff format --check .
```

PyTorch (2.16.0) and NumPy are locked runtime dependencies as of Milestone 2. CPU execution is supported; no GPU-specific configuration is required for the unit tests.

## GPT-2 124M path\n\nThe GPT-2-specific tokenizer and architecture are implemented separately from the character-level baseline. To prepare local UTF-8 corpus shards, install the optional tokenizer dependency and follow [GPT-2 dataset preparation](docs/gpt2-data.md). The preparation command writes checksummed uint16 token streams and a provenance manifest. It does not download FineWeb-Edu or perform corpus filtering/deduplication. See the [GPT-2 124M plan](docs/gpt2-124m.md) for the training and experiment gates.\n\n## Architecture diagrams

The diagrams below show the implemented data pipeline, tokenization and batching flow, and Transformer block. Their SVG sources are in [`docs/images/`](docs/images/).

### Dataset preparation pipeline

![Dataset preparation pipeline from pinned source to verified processed artifacts](docs/images/data_pipeline.svg)

### Tokenization and next-token batching

![Text encoded to token IDs and split into shifted input and target batches](docs/images/tokenizer_batching.svg)

### Transformer block

![Pre-LayerNorm Transformer block with causal attention, feed-forward network, and residual connections](docs/images/transformer_block.svg)

## Project goals

This repository is intended to become a technical portfolio project that demonstrates the ability to:

1. Explain the key ideas behind GPT-style decoder-only Transformers.
2. Implement the core model components using PyTorch tensor operations and modules.
3. Build a transparent data and tokenization pipeline.
4. Train a language model and resume training from a checkpoint.
5. Generate autoregressive text from a trained checkpoint.
6. Evaluate the model using clearly defined metrics.
7. Reproduce experiments from tracked configurations and documented commands.
8. Write engineering documentation that lets another developer understand and run the project.

The repository should be useful to both a learner studying language models and an engineer reviewing the implementation.

## Scope and non-goals

### In scope

- A GPT-style decoder-only Transformer.
- Explicit, readable implementations of embeddings, causal self-attention, multi-head attention, feed-forward layers, Transformer blocks, and the language-model head.
- A character-level baseline tokenizer and a separate GPT-2 byte-level BPE tokenizer.
- Dataset download, validation, preprocessing, encoding, and train/validation splitting.
- A configurable training loop with loss reporting and checkpointing.
- Autoregressive text generation and sampling strategies.
- Unit tests, smoke tests, evaluation, experiment records, and reproducibility instructions.

### Out of scope unless explicitly approved

- Training a frontier-scale or production-scale foundation model.
- Claiming equivalence to OpenAI GPT models.
- Serving a production inference API or building a chat product.
- Fine-tuning third-party pretrained model weights as a substitute for implementing and training the core model.
- Adding complex distributed-training infrastructure before a reliable single-device baseline exists.
- Optimizing for benchmark scores before correctness and reproducibility are established.

This is an educational and engineering implementation. It must describe its actual architecture, data, compute budget, and limitations honestly.

## Intended architecture

The implemented model is a **GPT-2-inspired decoder-only Transformer**, explained incrementally in the documentation. It is an educational implementation, not a reproduction of the GPT-2 model or its pretrained weights.

Expected high-level data flow:

`text → tokenizer → token IDs → token embeddings + position information → Transformer blocks → vocabulary logits → next-token sampling`

### Core components

| Component | Responsibility |
| --- | --- |
| Tokenizer | Convert text to token IDs and decode IDs back to text. |
| Data pipeline | Prepare datasets and construct batches of input/target sequences. |
| Token embeddings | Map token IDs to learned vectors. |
| Position embeddings | Represent token positions within the context window. |
| Causal self-attention | Let each position attend only to permitted previous/current positions. |
| Multi-head attention | Combine multiple attention projections. |
| Feed-forward network | Apply position-wise nonlinear transformations. |
| Transformer block | Combine normalization, attention, MLP, and residual paths. |
| Language-model head | Produce logits over the vocabulary. |
| Trainer | Optimize parameters and record training state and metrics. |
| Generator | Produce tokens autoregressively from a prompt. |
| Evaluator | Measure held-out loss and other explicitly defined metrics. |

### Architecture decisions

Before changing architectural behavior, record the decision and rationale in the relevant documentation or an Architecture Decision Record (ADR).

The implementation should make important choices explicit and configurable where appropriate, including:

- Vocabulary size.
- Context length / maximum sequence length.
- Number of layers.
- Number of attention heads.
- Embedding dimension.
- Attention and MLP bias settings.
- Normalization type and placement.
- MLP activation.
- Dropout.
- Weight initialization.
- Whether attention uses a manual implementation or PyTorch scaled dot-product attention.

Do not silently change model behavior while refactoring. Explain whether a change is for correctness, clarity, performance, or compatibility.

### Tokenizer progression

1. Start with a character-level tokenizer to make the data flow easy to inspect and test.
2. Add a subword tokenizer such as byte-pair encoding (BPE) as a separate, versioned component.
3. Store tokenizer configuration and vocabulary/merge artifacts with the corresponding experiment artifacts.
4. Never load a checkpoint with an incompatible tokenizer or vocabulary without an explicit migration procedure.

A tokenizer is part of the model interface: its identity and configuration must be recorded with every checkpoint.

## Repository layout

The following is the implemented repository structure. Local datasets, run outputs, and checkpoints are ignored by Git.

```text
GPT/
├── README.md
├── pyproject.toml
├── uv.lock
├── .python-version
├── .gitignore
│
├── configs/
│   ├── README.md
│   ├── tiny.toml
│   └── evaluation.toml
│
├── data/
│   └── README.md
│
├── docs/
│   ├── architecture.md
│   ├── tokenizer.md
│   ├── dataset.md
│   ├── training.md
│   ├── generation.md
│   ├── evaluation.md
│   ├── reproduction.md
│   └── images/
│       ├── data_pipeline.svg
│       ├── tokenizer_batching.svg
│       └── transformer_block.svg
│
├── src/
│   └── gpt/
│       ├── __init__.py
│       ├── config.py
│       ├── generation.py
│       ├── evaluation.py
│       ├── tokenizer/
│       │   ├── __init__.py
│       │   └── character.py
│       ├── data/
│       │   ├── __init__.py
│       │   ├── batching.py
│       │   ├── prepare.py
│       │   └── split.py
│       ├── model/
│       │   ├── __init__.py
│       │   ├── embeddings.py
│       │   ├── attention.py
│       │   ├── mlp.py
│       │   ├── transformer_block.py
│       │   └── gpt.py
│       └── training/
│           ├── __init__.py
│           ├── checkpoint.py
│           ├── config.py
│           ├── reproducibility.py
│           └── trainer.py
│
├── scripts/
│   ├── prepare_data.py
│   ├── train.py
│   ├── generate.py
│   └── evaluate.py
│
├── tests/
│   ├── test_tokenizer.py
│   ├── test_data.py
│   ├── test_attention.py
│   ├── test_model.py
│   ├── test_training.py
│   ├── test_generation.py
│   ├── test_evaluation.py
│   └── test_package.py
│
└── runs/
    └── .gitkeep
```

Planned locations such as subword-tokenizer modules, experiment records, and notebooks should be added when those milestones are implemented. Prefer a small number of cohesive modules over premature abstraction.

## Development principles

### Implementation first, abstraction second

- Keep the first working implementation small and inspectable.
- Prefer clear PyTorch code over clever abstractions.
- Avoid unnecessary frameworks and dependencies.
- Separate model logic, data handling, training, generation, and evaluation.
- Use type hints and meaningful names for public interfaces.
- Add comments to explain non-obvious reasoning, tensor shapes, and mathematical operations—not to narrate every line.

### Tensor-shape clarity

Document expected tensor shapes at important boundaries. For example, a batch of token IDs should have shape `(batch_size, sequence_length)`; model logits should expose the batch, sequence, and vocabulary dimensions.

Use assertions or validation for invalid dimensions, incompatible head/embedding sizes, out-of-vocabulary token IDs, and context-window violations.

### PyTorch usage

PyTorch is the tensor and automatic-differentiation framework. The core GPT architecture must be implemented in this repository rather than imported from a pretrained-model implementation.

Using standard PyTorch components such as `nn.Module`, `nn.Embedding`, `nn.Linear`, `nn.LayerNorm`, optimizers, and tensor operations is expected. Any higher-level library used for tokenization, logging, or data access must be justified and documented.

### Configuration

- Keep experiment hyperparameters in version-controlled configuration files.
- Avoid hardcoding model and training settings inside scripts.
- Validate configuration values before allocating large tensors or starting training.
- Record the resolved configuration for every run.
- Make defaults conservative enough for a small-device smoke test.

### Dependencies and environment

- Use `pyproject.toml` as the dependency and project configuration source.
- Use `uv` to manage the environment and lock dependencies in `uv.lock`.
- Do not manually edit the lockfile; regenerate it with the appropriate `uv` command after dependency changes.
- Keep runtime dependencies minimal. Put project development tools in the appropriate dependency group; CI-only tools may be provided by pinned GitHub Actions.
- Document supported Python and PyTorch versions. Do not claim compatibility with untested environments.

## Reproducibility contract

A documented experiment should be rerunnable by another developer from a clean checkout, subject to the availability and licensing of its dataset and the stated hardware requirements.

Every training run should record as much of the following as applicable:

| Item | Required information |
| --- | --- |
| Source | Git commit SHA and repository version. |
| Configuration | Full resolved configuration, not only a config filename. |
| Randomness | Python, NumPy, PyTorch CPU, and CUDA seeds where applicable. |
| Dataset | Source, version/revision, preprocessing procedure, split, and checksum where practical. |
| Tokenizer | Type, vocabulary size, configuration, and artifact/version identifier. |
| Model | Architecture parameters and parameter count. |
| Environment | Python, PyTorch, CUDA/runtime, device, and dependency versions. |
| Optimization | Optimizer, learning rate, scheduler, batch size, gradient accumulation, and precision. |
| Progress | Global step, epoch if applicable, elapsed time, and train/validation metrics. |
| Output | Checkpoint path and any generated evaluation artifacts. |

### Checkpoint requirements

A resumable training checkpoint should include, where applicable:

- Model state.
- Optimizer state.
- Learning-rate scheduler state.
- Gradient scaler state when mixed precision requires it.
- Training step/epoch.
- Resolved model and training configuration.
- Random-number-generator states.
- Tokenizer identity or an unambiguous reference to its saved artifact.

Saving only model weights is sufficient for inference, but it is **not** a fully resumable training checkpoint. Document the distinction.

### Determinism and limitations

Set and record random seeds. Use deterministic PyTorch settings when practical, but document their performance cost and any operations that remain nondeterministic.

Do not promise bit-for-bit identical training across different GPU models, drivers, CUDA versions, or PyTorch versions. State the tested environment and the level of reproducibility achieved.

### Data management

- Do not commit large datasets, generated token caches, or model checkpoints to Git.
- Keep download/preparation instructions and dataset attribution in `data/README.md` or `docs/dataset.md`.
- Respect dataset licenses and usage terms.
- Make dataset preparation repeatable and validate the resulting files.
- Record a dataset checksum or immutable revision whenever feasible.
- Never put credentials, API keys, private data, or local machine paths in tracked files.

## Testing and quality standards

Tests are part of the implementation, not a final cleanup step.

### Unit tests

At minimum, add tests for:

- Tokenizer encode/decode behavior and special-token handling.
- Causal masking: a token must not attend to future positions.
- Attention output dimensions and numerical stability.
- Model output dimensions and parameter counts.
- Loss computation against the expected shifted targets.
- Generation output length and context-window constraints.
- Configuration validation.
- Checkpoint save/load behavior.

### Integration and smoke tests

A small CPU-compatible smoke test should eventually verify the complete minimal path:

1. Load or prepare a tiny test dataset.
2. Build a tokenizer and a small model.
3. Run a forward pass and calculate loss.
4. Run a short training step and verify that parameters update.
5. Save and reload a checkpoint.
6. Generate a short continuation.

Smoke tests must use tiny data and settings; they should not download a large corpus or run a long training job in CI.

### Code quality

Use automated formatting, linting, and tests. The exact tools and commands should be defined in `pyproject.toml` and documented once the project bootstrap is implemented.

A change is not complete merely because it runs locally once. Include relevant automated tests and state exactly what was run.

## Experiment and result policy

This project values honest, inspectable results over impressive-looking claims.

- Never invent loss values, perplexity, training speed, parameter counts, or benchmark results.
- Clearly distinguish measured results from estimates and targets.
- Record the exact config, dataset, tokenizer, checkpoint, hardware, and code revision associated with reported metrics.
- Report validation metrics separately from training metrics.
- Explain the tokenization basis when reporting perplexity; values across different tokenizers are not directly comparable.
- Include failed or inconclusive experiments when they teach something useful.
- Do not describe a model as converged or well-trained based only on a short smoke test.
- Keep generated samples reproducible by recording the checkpoint, prompt, decoding settings, and random seed.

Use experiment notes in `docs/experiments/` or `experiments/results/`. Large binary artifacts should be stored outside Git, with stable links or instructions and checksums recorded where possible.

## Roadmap and acceptance criteria

The project progresses through the following milestones. Check an item only when its acceptance criteria are met and the evidence exists in the repository.

### Milestone 0 — Repository foundation

- [x] Add project metadata, supported Python version, and dependency management.
- [x] Add formatting, linting, and test configuration.
- [x] Establish source, test, config, docs, data, and artifact conventions.
- [x] Add a minimal CI workflow.
- [x] Document environment setup and verification commands.

**Exit criteria:** A fresh clone can install the development environment and run the automated checks successfully on every supported Python version. Do not mark this milestone verified until the GitHub Actions workflow passes.

### Milestone 1 — Data and tokenizer baseline

- [x] Select and document a small starter corpus with source attribution and explicit licensing caveats.
- [x] Implement checksum-verified dataset preparation and contiguous train/validation splitting.
- [x] Implement a deterministic character-level tokenizer with encode/decode and serialization tests.
- [x] Build reproducible next-token input/target batches using an explicit random-number generator.
- [x] Record dataset provenance, preprocessing settings, and artifact checksums.

**Exit criteria:** A fresh checkout can download and checksum-verify the default corpus, recreate all processed artifacts, and pass tokenizer, splitting, and batching tests. The full corpus preparation has been run locally and produced the expected train/validation splits, tokenizer, and manifest.

### Milestone 2 — GPT model

- [x] Implement token and position embeddings.
- [x] Implement causal self-attention and multi-head attention.
- [x] Implement the feed-forward network.
- [x] Implement the Transformer block and decoder-only GPT model.
- [x] Implement next-token logits and language-model loss.
- [x] Add shape, causal-mask, and forward-pass tests.
- [x] Document equations, tensor shapes, and architecture decisions.

**Exit criteria:** A small model passes unit tests and a forward/backward pass on a tiny batch.

### Milestone 3 — Training and checkpoints

- [x] Implement a configurable training loop driven by TOML configuration.
- [x] Add AdamW optimizer and warmup + cosine learning-rate scheduling.
- [x] Add sampled validation-loss measurement.
- [x] Add gradient clipping, gradient accumulation, and optional CUDA mixed precision.
- [x] Add atomic checkpoint saving and training resumption with optimizer, scheduler, scaler, and RNG states.
- [x] Log resolved configs, environment details, data fingerprints, and training metrics.

**Exit criteria:** A short training run completes, saves a checkpoint, resumes from it, and records enough metadata to interpret the run. CI and a local Windows smoke run must pass before this milestone is marked verified.

### Milestone 4 — Generation and evaluation

- [x] Implement autoregressive generation with context-window cropping.
- [x] Implement temperature and top-k sampling with deterministic seeded sampling.
- [x] Add checkpoint-based generation CLI with tokenizer fingerprint validation.
- [x] Add evaluation CLI and documented metrics.
- [x] Support saving sample outputs with prompts and decoding settings.

**Exit criteria:** Another developer can load a documented checkpoint, generate text, and reproduce the reported evaluation procedure.

### Milestone 5 — Subword tokenization and experiments

- [ ] Implement or integrate a documented BPE tokenizer.
- [ ] Version tokenizer artifacts and define checkpoint compatibility rules.
- [ ] Add at least one controlled experiment comparing configurations.
- [ ] Document methodology, results, limitations, and conclusions.
- [ ] Add a complete reproduction guide.

**Exit criteria:** At least one non-trivial experiment can be reproduced from a clean checkout using the documented procedure and available artifacts.

### Milestone 6 — Portfolio release

- [ ] Review the README against the actual implementation.
- [ ] Add architecture and training documentation.
- [ ] Add a model card and known limitations.
- [ ] Add a reproducible example with a real checkpoint or clearly documented artifact location.
- [ ] Tag a versioned release after all release claims are verified.

**Exit criteria:** A reviewer unfamiliar with the project can understand its scope, install it, run the supported workflow, inspect the implementation, and verify the documented results.

## Environment and resource considerations

The initial implementation should support CPU execution for correctness tests and small smoke runs. GPU acceleration should be optional and selected based on runtime availability.

Design experiments around available memory:

- Begin with a tiny model and short context length.
- Keep batch size configurable.
- Use gradient accumulation when a larger effective batch is needed.
- Consider mixed precision only when supported and tested.
- Avoid loading the entire dataset into GPU memory.
- Report peak memory and throughput only when actually measured.
- Fail with a clear, actionable error when a configuration exceeds supported resource limits.

Do not silently reduce model dimensions or batch sizes when memory is insufficient. Explain the adjustment and record the effective configuration.

## Documentation requirements

Documentation should explain both **what** the code does and **why** the implementation is structured that way.

As the project grows, maintain:

| Document | What it should explain |
| --- | --- |
| `docs/architecture.md` | GPT data flow, equations, modules, tensor shapes, and design decisions. |
| `docs/tokenizer.md` | Vocabulary, encoding/decoding, special tokens, and tokenizer artifacts. |
| `docs/dataset.md` | Data source, license, preparation, validation, split, and provenance. |
| `data/README.md` | Starter corpus source, licensing caveats, generated files, and data management. |
| `docs/training.md` | Objective, optimizer, schedule, precision, checkpointing, and logs. |
| `docs/generation.md` | Checkpoint loading, sampling, generation CLI, reproducibility, and limitations. |
| `docs/evaluation.md` | Metrics, evaluation protocol, sampling, and known limitations. |
| `docs/reproduction.md` | Exact environment setup and commands to reproduce a run. |
| `docs/decisions/` | Significant architecture and engineering decisions. |
| `docs/experiments/` | Experiment hypotheses, configurations, results, and conclusions. |

Keep the README focused on the project's purpose, current capabilities, setup entry point, and navigation. Put detailed mathematical explanations and procedures in the relevant documents.

## Instructions for AI coding agents

This section is an operating contract for AI agents and automated coding assistants contributing to this repository.

### 1. Understand before editing

At the beginning of every task:

1. Read this README completely.
2. Inspect the current repository tree and relevant source files.
3. Read the documentation and configuration related to the task.
4. Check the current Git status and recent changes when available.
5. Identify what is implemented, what is planned, and what is unverified.

Do not assume the target repository tree in this README already exists. The actual code and tests determine the current implementation state.

### 2. Preserve the project's purpose

- This is a from-scratch educational GPT implementation using PyTorch.
- Do not replace the core model with Hugging Face Transformers, a remote inference API, or a pretrained GPT checkpoint.
- Do not introduce unrelated product features, web applications, chat interfaces, or deployment infrastructure unless explicitly requested.
- Do not add a dependency when the Python standard library or existing PyTorch functionality is sufficient.
- Prefer transparent, teachable code over unnecessary abstraction or premature optimization.

### 3. Make changes in complete, reviewable units

For each task:

1. State the intended change and the files likely to be affected.
2. Implement the smallest coherent change.
3. Add or update tests for changed behavior.
4. Update documentation and configuration examples where relevant.
5. Run the narrowest relevant tests, then broader checks when practical.
6. Review the final diff for unrelated changes, accidental artifacts, and secrets.
7. Summarize what changed, what was tested, and what remains unverified.

Do not rewrite unrelated modules or reformat the entire repository without a clear reason.

### 4. Protect correctness

- Verify tensor dimensions and device placement.
- Verify causal masking prevents future-token leakage.
- Verify input/target shifting is correct for next-token prediction.
- Check numerical behavior for NaN or infinite loss where relevant.
- Verify gradients flow through trainable model parameters.
- Check checkpoint compatibility and resume behavior.
- Do not suppress failing tests or weaken assertions merely to make CI pass.
- Do not silently change public interfaces or configuration semantics.

### 5. Protect reproducibility

- Keep experiment settings in configuration files.
- Seed random-number generators where applicable.
- Record the resolved configuration and relevant environment metadata.
- Preserve dataset and tokenizer provenance.
- Do not fabricate outputs or report estimates as measurements.
- Do not claim bitwise determinism across different hardware/software environments without evidence.
- Do not commit datasets, model weights, checkpoints, caches, or local environment files unless explicitly requested.

### 6. Dependency and security discipline

- Update `pyproject.toml` and regenerate `uv.lock` together when dependencies change.
- Explain why each new dependency is needed.
- Never commit API keys, passwords, tokens, private datasets, or machine-specific secrets.
- Do not execute destructive commands or discard user changes without explicit authorization.
- Do not make a network download part of a unit test.
- Respect third-party dataset and code licenses.

### 7. Be honest in reports

Use precise status language:

- **Implemented:** code exists and relevant tests pass.
- **Partially implemented:** some functionality exists, with specific gaps listed.
- **Planned:** not implemented yet.
- **Unverified:** implementation exists but has not been adequately tested.
- **Measured:** supported by a recorded experiment and its configuration.

Never mark a roadmap item complete merely because a file or placeholder function exists. Never claim a training run, benchmark, or reproduction succeeded unless its output was actually observed.

### 8. Definition of done for an agent task

A task is complete only when all applicable conditions are met:

- [ ] The requested behavior is implemented.
- [ ] Relevant tests are added or updated.
- [ ] Relevant tests and checks have been run.
- [ ] Documentation and examples reflect the actual behavior.
- [ ] No unrelated changes or generated artifacts were introduced.
- [ ] No secrets or large unintended files were added.
- [ ] The final report states changed files, commands run, outcomes, and known limitations.

If a check cannot be run, say so explicitly and explain why. Do not imply that it passed.

## References

These references provide the conceptual foundation. They are not dependencies and do not imply that this repository reproduces any particular paper or released model.

- Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- Radford et al. (2018), [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf).
- Radford et al. (2019), [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).
- PyTorch documentation: [https://pytorch.org/docs/](https://pytorch.org/docs/).
- uv documentation: [https://docs.astral.sh/uv/](https://docs.astral.sh/uv/).

---

## Current status

- **Milestone 0 — Repository foundation:** Verified by the user's Windows PowerShell run and GitHub Actions on Python 3.11, 3.12, and 3.13.
- **Milestone 1 — Data and tokenizer:** Implemented and verified locally. Tiny Shakespeare was checksum-verified and processed into train/validation splits, a character tokenizer, and a provenance manifest.
- **Milestone 2 — GPT model:** Implemented and verified locally, including causal masking, forward/backward behavior, and architecture documentation.
- **Milestone 3 — Training and checkpoints:** Implemented and verified locally. The user completed a 10-step CPU smoke run with checkpoint and metrics artifacts; CI passed on Python 3.11, 3.12, and 3.13 at commit cd3de6f.
- **Milestone 4 — Generation and evaluation:** Implemented and verified locally. Autoregressive generation with temperature/top-k sampling and tokenizer fingerprint validation was merged through PR #1. The evaluation CLI measures held-out cross-entropy/perplexity over deterministic validation windows, generates from a fixed prompt set with recorded seeds, verifies checkpoint/dataset fingerprints, and compares multiple checkpoints in one JSON report. A local CPU smoke evaluation verified the workflow on the 10-step checkpoint; it is a mechanics check, not a quality benchmark. See [docs/evaluation.md](docs/evaluation.md).
- **GPT-2 124M work (feature branch):** GPT-2 byte-level BPE adapter and a separate GPT-2-style model architecture have been added on `feat/gpt2-architecture-tokenizer`. The branch includes an actual-model parameter-count acceptance test for the 124,439,808-parameter reference configuration. This work is not yet merged into `main`; CI and local Windows validation remain required. See [docs/gpt2-124m.md](docs/gpt2-124m.md) and [docs/gpt2-architecture.md](docs/gpt2-architecture.md).
- **Remaining GPT-2 work:** GPT-2-specific dataset preparation, training, checkpoint/resume, generation/evaluation integration, and measured optimization experiments.

See [docs/architecture.md](docs/architecture.md), [docs/training.md](docs/training.md), [docs/generation.md](docs/generation.md), and [docs/evaluation.md](docs/evaluation.md) for implementation details and limitations.
