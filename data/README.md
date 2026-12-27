# Dataset files

This directory is reserved for datasets and generated preprocessing artifacts. Data files are intentionally excluded from Git.

## Starter corpus: Tiny Shakespeare

The default preparation command downloads the Tiny Shakespeare text sample from Andrej Karpathy's char-rnn repository:

- Source repository: https://github.com/karpathy/char-rnn
- Raw file: https://raw.githubusercontent.com/karpathy/char-rnn/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt
- Source revision: 6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e
- Expected SHA-256: 86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed
- Dataset description: approximately 40,000 lines drawn from a variety of Shakespeare plays; about 1.1 MB.

The checksum is verified before the downloaded file is accepted. The URL is pinned to a Git commit, and the checksum provides an additional integrity check.

### Licensing and attribution

The upstream char-rnn repository is MIT-licensed as a software project. Its repository license should not automatically be interpreted as a separate license for every data file. The TensorFlow Datasets catalog describes the corpus and cites the upstream source, but its dataset metadata does not provide a separate dataset license.

The underlying Shakespeare works are in the public domain, but this repository does not make a legal claim about every transcription, editorial choice, or compilation in the downloaded file. We therefore download the corpus from its source, retain attribution and provenance, and do not redistribute a copy in this repository. Review source terms before redistributing dataset files.

References:

- https://github.com/karpathy/char-rnn
- https://www.tensorflow.org/datasets/catalog/tiny_shakespeare

## Generated files

Running the preparation command creates:

~~~text
data/
├── raw/
│   └── tinyshakespeare.txt
└── processed/
    ├── train.txt
    ├── validation.txt
    ├── tokenizer.json
    └── manifest.json
~~~

The manifest records the source URL or local filename, source checksum, split procedure, character counts, tokenizer vocabulary size, and checksums for generated artifacts.

For a different local UTF-8 corpus:

~~~powershell
uv run python scripts/prepare_data.py --input-file path/to/your_corpus.txt
~~~

The manifest records only the local filename, not the full machine-specific path.

Do not commit raw datasets, processed text, token caches, or checkpoints. Keep only documentation and small intentional test fixtures in Git.
