# Tokenizers

This repository supports two tokenization paths with different purposes:

- **CharacterTokenizer** is the dependency-light starter tokenizer used by the Tiny Shakespeare workflow.
- **GPT2Tokenizer** adapts the canonical GPT-2 byte-level BPE encoding for the GPT-2 124M architecture experiments.

They are intentionally separate. The character tokenizer and its existing dataset artifacts are not silently converted to GPT-2 token IDs.

## Character tokenizer

### Vocabulary construction

CharacterTokenizer.from_text(text) builds a vocabulary from the unique Unicode code points in the supplied text and sorts them lexicographically. Therefore, the same input text always produces the same character-to-ID mapping.

~~~python
from gpt.tokenizer import CharacterTokenizer

tokenizer = CharacterTokenizer.from_text("banana")
print(tokenizer.vocabulary)  # ('a', 'b', 'n')
print(tokenizer.encode("banana"))
print(tokenizer.decode(tokenizer.encode("banana")))
~~~

The implementation operates on Python Unicode code points, not user-perceived grapheme clusters. A composed character and a base character followed by a combining mark may be separate tokens.

### Encode/decode contract

- encode(text) returns a list of integer IDs.
- decode(ids) returns the original string when the IDs came from this tokenizer.
- Empty strings encode to an empty list.
- Unknown characters raise ValueError; they are not silently discarded or mapped to an implicit token.
- Invalid token IDs raise an error.
- The tokenizer does not lowercase, strip whitespace, normalize Unicode, or modify punctuation.

### Vocabulary scope for the starter dataset

The initial preparation pipeline builds the character vocabulary from the complete source corpus before splitting it into training and validation segments. This ensures that every character in the held-out validation tail has a known token ID. The validation text is not shuffled into the training stream, and the model is not trained on validation targets.

This is a vocabulary inventory, not a learned frequency-based tokenizer. The manifest records this choice.

### Serialization

Character tokenizer artifacts use a versioned JSON schema:

~~~json
{
  "schema_version": 1,
  "type": "character",
  "vocabulary": ["newline", "space", "!", "..."]
}
~~~

Use save(path) and load(path) rather than manually editing token IDs. A future incompatible schema must use a new schema version.

## GPT-2 byte-level BPE tokenizer

### Implementation and dependency

GPT2Tokenizer uses OpenAI's tiktoken package and its public gpt2 encoding. This preserves the canonical byte-to-token mapping and BPE merge ranks rather than retraining a new BPE vocabulary or approximating GPT-2 tokenization.

The optional dependency is deliberately separate from the base project lock so the character-level workflow remains unchanged:

~~~powershell
uv pip install --python .venv\Scripts\python.exe -r requirements-gpt2.txt
~~~

The requirements file pins tiktoken to 0.14.0. Its first call to GPT2Tokenizer() may download the official GPT-2 encoding data into tiktoken's cache. The unit test suite does not download this asset. The opt-in reference integration tests do, unless the data is already cached.

### Reference contract

| Property | Value |
| --- | ---: |
| Encoding | gpt2 |
| Vocabulary size | 50,257 |
| End-of-text spelling | <|endoftext|> |
| End-of-text token ID | 50,256 |
| Text normalization | None |
| Tokenization | UTF-8 bytes + GPT-2 BPE merge ranks |

The adapter validates the encoding name, vocabulary size, and end-of-text token ID when it is initialized.

~~~python
from gpt.tokenizer import GPT2Tokenizer

tokenizer = GPT2Tokenizer()
token_ids = tokenizer.encode("hello world")
text = tokenizer.decode(token_ids)
assert text == "hello world"
~~~

The tokenizer accepts arbitrary Unicode text. Byte-level BPE can represent text that is not present in the training corpus. Token boundaries may fall inside a UTF-8 sequence, so decoding a partial or arbitrary token sequence can require replacement characters. Use decode_bytes(ids) when exact token bytes are needed, or decode(ids, errors="strict") to reject invalid UTF-8.

### Special-token policy

The literal special-token spelling is rejected by default:

~~~python
tokenizer.encode("<|endoftext|>")  # raises ValueError
~~~

This avoids silently interpreting ordinary user-supplied text as a control token. To intentionally encode the end-of-text marker, make that choice explicit:

~~~python
tokenizer.encode("<|endoftext|>", allow_eot=True)  # [50256]
~~~

GPT-2's original vocabulary has one special token in this adapter: <|endoftext|>. The wrapper does not add padding, unknown, beginning-of-sequence, or chat-format tokens.

### Serialization and compatibility

GPT2Tokenizer.save(path) stores versioned identity metadata:

~~~json
{
  "schema_version": 1,
  "type": "gpt2",
  "encoding": "gpt2",
  "vocab_size": 50257,
  "eot_token": "<|endoftext|>",
  "eot_token_id": 50256
}
~~~

This JSON file identifies the encoding; it does not duplicate the large BPE merge table. The pinned tiktoken dependency and its checked encoding asset provide the actual token mapping. Model checkpoints must record the tokenizer metadata fingerprint and the tiktoken version used by the run. Do not treat character-tokenizer checkpoints as compatible with GPT-2 BPE checkpoints.

### Tests

The normal unit tests use an injected deterministic encoding double. They cover adapter validation, EOT policy, ID validation, UTF-8 byte handling, and serialization without downloading external assets.

To run the opt-in tests against the canonical GPT-2 merge table (requires the optional dependency and may download its cache):

~~~powershell
$env:RUN_GPT2_TOKENIZER_INTEGRATION = "1"
uv run python -m unittest discover -s tests -p "test_gpt2_tokenizer.py" -v
~~~

Known reference examples include:

- hello world -> [31373, 995]
- Hello world -> [15496, 995]
- <|endoftext|> with allow_eot=True -> [50256]

The encoding cache is an external artifact; preserve it across Colab sessions or allow tiktoken to fetch it again. The package validates the cached data against its expected hash.
