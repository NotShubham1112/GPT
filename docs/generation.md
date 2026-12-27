# Autoregressive generation

## Load a trained checkpoint

Generation uses the full training checkpoint produced by scripts/train.py and the
exact tokenizer.json used for that run. The loader verifies the tokenizer file's
SHA-256 digest against the checkpoint and checks that its vocabulary size matches the
saved model configuration. A mismatched tokenizer is rejected.

Only load checkpoints from sources you trust. PyTorch training checkpoints contain
Python/NumPy random-number-generator state and are loaded with weights_only=False;
loading an untrusted checkpoint can execute arbitrary code.

## Generate a continuation

After preparing the dataset and completing a training run:

~~~powershell
uv run python scripts/generate.py --checkpoint runs/tiny-shakespeare/checkpoints/best.pt --tokenizer data/processed/tokenizer.json --prompt "ROMEO: " --max-new-tokens 300 --temperature 0.8 --top-k 20 --seed 1337
~~~

The default device is auto: CUDA is selected when available, otherwise CPU. Use
--device cpu or --device cuda to choose explicitly. The prompt must contain only
characters present in the saved character vocabulary.

## Sampling

At each step, the model processes at most its configured context_length most recent
token IDs and returns vocabulary logits for the final position. Sampling applies:

1. **Temperature:** divide logits by a positive temperature before softmax. Lower
   values concentrate probability on higher-scoring tokens; higher values flatten it.
2. **Top-k:** optionally retain only the k highest-logit tokens and mask all others
   before softmax. A value of 1 always selects the highest-logit token.

The next token is sampled from the filtered categorical distribution and appended to
the sequence. Generation repeats until max_new_tokens have been appended. There is no
EOS token in the current character tokenizer, so generation stops only after the
requested number of tokens.

Top-p sampling, repetition penalties, beam search, and a KV cache are not implemented.
The model recomputes attention over the available context at each step; this is
intentionally straightforward and is not optimized for high-throughput serving.

## Reproducible output records

Pass --output path/to/sample.json to save the prompt, complete generated text,
checkpoint and tokenizer SHA-256 digests, device, sampling parameters, and seed as JSON.
The CLI prints generated text to standard output. Checkpoints, tokenizer files, and
generated sample records remain local artifacts and should not be committed to Git.
