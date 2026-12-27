# Character tokenizer

## Purpose

The first tokenizer is deliberately character-level. It makes tokenization visible and easy to test before introducing a subword vocabulary such as byte-pair encoding (BPE).

## Vocabulary construction

CharacterTokenizer.from_text(text) builds a vocabulary from the unique Unicode code points in the supplied text and sorts them lexicographically. Therefore, the same input text always produces the same character-to-ID mapping.

~~~python
from gpt.tokenizer import CharacterTokenizer

tokenizer = CharacterTokenizer.from_text("banana")
print(tokenizer.vocabulary)  # ('a', 'b', 'n')
print(tokenizer.encode("banana"))
print(tokenizer.decode(tokenizer.encode("banana")))
~~~

The implementation operates on Python Unicode code points, not user-perceived grapheme clusters. A composed character and a base character followed by a combining mark may be separate tokens.

## Encode and decode contract

- encode(text) returns a list of integer IDs.
- decode(ids) returns the original string when the IDs came from this tokenizer.
- Empty strings encode to an empty list.
- Unknown characters raise ValueError; they are not silently discarded or mapped to an implicit token.
- Invalid token IDs raise an error.
- The tokenizer does not lowercase, strip whitespace, normalize Unicode, or modify punctuation.

## Vocabulary scope for the starter dataset

The initial preparation pipeline builds the character vocabulary from the complete source corpus before splitting it into training and validation segments. This ensures that every character in the held-out validation tail has a known token ID. The validation text is not shuffled into the training stream, and the model is not trained on validation targets.

This is a vocabulary inventory, not a learned frequency-based tokenizer. The manifest records this choice.

## Serialization

Tokenizer artifacts use a versioned JSON schema:

~~~json
{
  "schema_version": 1,
  "type": "character",
  "vocabulary": ["newline", "space", "!", "..."]
}
~~~

Use save(path) and load(path) rather than manually editing token IDs. A future incompatible schema must use a new schema version.
