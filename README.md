# Lab 2: Local RAG App with Ollama & LangChain

A local Retrieval-Augmented Generation app that answers questions about a PDF
and cites its evidence (file, physical page, excerpt). Runs fully locally on CPU.

**Walkthrough PDF:** *Attention Is All You Need*, Vaswani et al. (2017):
https://arxiv.org/abs/1706.03762 (saved locally as `attention.pdf`, not committed).

## Architecture

```
Indexing:  PDF -> pages -> chunks (160 words, 32 overlap) -> qwen3-embedding -> Chroma (+ SQLite)
Query:     Streamlit -> FastAPI /retrieve -> dense search (top k) -> passages
                               /ask      -> same passages -> ChatOllama (qwen3.5:2b) -> answer with [id] citations
```

| File | Role |
|---|---|
| `ingest.py` | PDF text extraction (pypdf) and page-aware chunking |
| `embeddings.py` | Ollama embeddings and persistent Chroma collections |
| `app.py` | FastAPI backend: `/index`, `/retrieve`, `/ask`, `/status` |
| `ui_streamlit.py` | Streamlit UI: upload, questions, answers and evidence |
| `requirements.txt` | Python dependencies |

## Requirements

- Python 3.13.5 (the lab suggests 3.12; 3.13 works with these dependencies)
- Ollama installed and running
- No GPU needed (tested on CPU)

## Setup

```bash
# 1. Models
ollama pull qwen3-embedding:0.6b
ollama pull qwen3.5:2b

# 2. Virtual environment (Git Bash on Windows)
python -m venv .venv
source .venv/Scripts/activate
# macOS / Linux: source .venv/bin/activate

# 3. Dependencies
python -m pip install -r requirements.txt
```

## Run

```bash
# Terminal 1: backend
python -m uvicorn app:app --host 127.0.0.1 --port 8000

# Terminal 2: interface
python -m streamlit run ui_streamlit.py --server.address 127.0.0.1
```

- Interface: http://127.0.0.1:8501 → *Choose a local PDF* → **Index PDF** → ask a question.
- API docs: http://127.0.0.1:8000/docs

Example request body for `/retrieve` or `/ask`:

```json
{"question": "Why does the decoder mask future positions?", "mode": "dense", "k": 4}
```

## Parameters

| Parameter | Value |
|---|---|
| Chunk size / overlap | 160 words / 32 words (step 128), never crossing a page |
| Embedding model | `qwen3-embedding:0.6b` (env `EMBED_MODEL`) |
| Chat model | `qwen3.5:2b` (env `CHAT_MODEL`), temperature 0, thinking disabled |
| Retrieval | dense similarity search, k = 4 |

## Troubleshooting

- **503**: no index yet, or Ollama not running / model not pulled (`ollama list`).
- **409**: the embedding model changed. Re-index the PDF.
- **Reset**: stop the server and delete `chroma/`, `index.db` and `uploads/`.