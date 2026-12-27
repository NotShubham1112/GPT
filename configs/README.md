# Training configurations

TOML configurations are parsed by Python's standard-library tomllib. Generated data,
logs, and checkpoints belong under ignored `data/` and `runs/` directories, not Git.

- `tiny.toml`: laptop-friendly Tiny Shakespeare character-tokenizer baseline.
- `evaluation.toml`: fixed prompts and deterministic held-out evaluation protocol.
- `gpt2-124m-colab.toml`: conservative GPT-2 124M starting point (microbatch 1,
  context 256, gradient accumulation 16); profile memory before increasing settings.
- `gpt2-evaluation.toml`: fixed prompts and a deterministic GPT-2 held-out evaluation protocol.

The GPT-2 configuration keeps its vocabulary size explicit so a mismatch with the
prepared GPT-2 tokenizer metadata fails before model construction.
