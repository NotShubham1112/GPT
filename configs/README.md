# Training configurations

TOML configurations are parsed by Python's standard-library tomllib. Model vocabulary size is derived from the selected tokenizer artifact rather than duplicated in the configuration.

- tiny.toml: laptop-friendly Tiny Shakespeare starter experiment.
- evaluation.toml: fixed prompts and deterministic held-out evaluation protocol.

Keep experiment parameters in version control. Store generated data, logs, and checkpoints under ignored run/data directories, not in Git.
