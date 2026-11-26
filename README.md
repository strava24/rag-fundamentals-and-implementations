# RAG Fundamentals and Implementations

A personal learning repository for understanding Retrieval-Augmented Generation (RAG) and building RAG implementations from scratch, using LangChain and friends.

## Roadmap

Topics to work through (check off as completed):

- [ ] Document loading (PDF via `pypdf` / `pymupdf`)
- [ ] Text splitting / chunking strategies
- [ ] Embeddings
- [ ] Vector stores and similarity search
- [ ] Retrievers
- [ ] Generation: prompting an LLM with retrieved context
- [ ] Evaluation and improvements (reranking, hybrid search, etc.)

## Project layout

| Path | Contents |
| --- | --- |
| `notebook/` | Jupyter notebooks for experiments and notes |
| `src/rag_fundamentals_and_implementations/` | Reusable implementation code |
| `data/` | Source documents to ingest (e.g. PDFs) |

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13 (see `.python-version`).

```bash
uv sync
uv run jupyter lab
```

To run the package's console entry point:

```bash
uv run rag-fundamentals-and-implementations
```

## Dependencies

`langchain`, `langchain-core`, `langchain-community`, `pypdf`, `pymupdf`, `ipykernel`. Managed in `pyproject.toml` and locked in `uv.lock`.
