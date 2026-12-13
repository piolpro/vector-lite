# vector-lite

Small zero-dependency local vector index with cosine search, persistence and embedding metadata validation.

![CI](https://github.com/piolpro/vector-lite/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

`vector-lite` is a transparent embedded vector store for small local RAG experiments. It is not trying to replace FAISS or Qdrant; it provides a readable baseline with exact cosine search and portable JSON persistence.

## Features

- Exact cosine similarity search
- Dimension and metadata validation
- JSON save/load format
- Incremental upsert and delete
- Zero dependencies

## Install

```bash
pip install .
```

For development, clone the repository and run it directly:

```bash
python -m pip install -e .
```

## Quick start

```bash
vector-lite build embeddings.jsonl --index vectors.json
vector-lite search vectors.json --query embedding.json --limit 5
```

## Test

```bash
python -m unittest discover -s tests -v
```

The core library uses only the Python standard library unless explicitly documented otherwise.

## License

MIT. See [LICENSE](LICENSE).
