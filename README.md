# RAG Fundamentals and Implementations

A personal learning repository for understanding Retrieval-Augmented Generation (RAG) and building RAG implementations from scratch, using LangChain and friends.

## Roadmap

- [x] Document loading (PDF, TXT, CSV, Excel, Word, JSON)
- [x] Text splitting / chunking (`RecursiveCharacterTextSplitter`, 1000 chars / 200 overlap)
- [x] Embeddings (local `all-MiniLM-L6-v2` via `sentence-transformers`, 384 dimensions)
- [x] Vector stores and similarity search (ChromaDB in the notebook, FAISS in the package)
- [x] Retrievers (embed the query, top-k search)
- [x] Generation: prompting an LLM (Gemini) with retrieved context
- [x] Evaluation and improvements
- [x] Move the notebook code into the `src` package

## Setup

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and a [Gemini API key](https://aistudio.google.com/apikey). The project uses Python 3.13 (see `.python-version`), which uv installs if you don't have it.

Run all commands from the repository root.

### 1. Create the environment

```bash
uv sync
```

This creates `.venv/` and installs the versions locked in `uv.lock`.

### 2. Add your API key

```bash
cp .env.example .env
```

Open `.env` and replace the dummy value with your key:

```
GEMINI_API_KEY=your-gemini-api-key-here
```

`.env` is git-ignored. Keep real keys out of `.env.example`, which is committed.

### 3. Add your documents

Put the files you want to query anywhere under `data/`, for example `data/pdf/` or `data/text_files/`. The folder is git-ignored, so create it after a fresh clone.

### Updating the environment

| Task | Command |
| --- | --- |
| Install changes after `git pull` | `uv sync` |
| Add a package | `uv add <package>` |
| Remove a package | `uv remove <package>` |
| Upgrade locked versions | `uv lock --upgrade && uv sync` |

`requirements.txt` is a hand-maintained, unpinned list that uv doesn't update. Edit it too when you add or remove a package.

## Running the app

```bash
uv run python app.py
```

Type your question at the `Ask a question:` prompt and press Enter. The app finds the 3 closest chunks in your documents and asks Gemini to summarize them for your question. It answers one question per run.

- The first run loads everything in `data/`, builds a FAISS index and saves it to `faiss_store/`. Later runs reuse it.
- After adding or changing documents, rebuild the index by deleting the folder: `rm -rf faiss_store`.
- The first run also downloads the embedding model from HuggingFace, so it needs internet access.
- Embeddings are computed locally. Your question and the retrieved chunks are sent to Google's Gemini API.
- The Gemini model is set by `llm_model` in `src/rag_fundamentals_and_implementations/search.py`.

## Notebooks

```bash
uv run jupyter lab
```

In VS Code, open a notebook and select the `.venv` kernel instead.

| Notebook | Covers |
| --- | --- |
| `notebook/document.ipynb` | LangChain `Document` basics and loaders |
| `notebook/pdf_loader.ipynb` | Ingestion, retrieval with ChromaDB, and answer generation with Gemini |

## Project layout

| Path | Contents |
| --- | --- |
| `app.py` | Command-line entry point for asking questions |
| `src/rag_fundamentals_and_implementations/data_loader.py` | Loads documents from a folder |
| `src/rag_fundamentals_and_implementations/embedding.py` | Chunks documents and embeds them |
| `src/rag_fundamentals_and_implementations/vectorstore.py` | Builds, saves, loads and searches the FAISS index |
| `src/rag_fundamentals_and_implementations/search.py` | Retrieves chunks and generates the answer |
| `notebook/` | Jupyter notebooks for experiments |
| `data/` | Source documents, and the notebook's ChromaDB store in `data/vector_store/` |
| `faiss_store/` | Generated FAISS index |

`data/` and `faiss_store/` are git-ignored.

## Dependencies

Declared in `pyproject.toml` and locked in `uv.lock`. The main ones are LangChain, `sentence-transformers`, `faiss-cpu`, `chromadb`, `langchain-google-genai` and `python-dotenv`.
