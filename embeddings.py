"""Embeddings LangChain (Ollama) et collections Chroma persistantes."""
import hashlib
import os
import re
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

MODEL = os.getenv("EMBED_MODEL", "qwen3-embedding:0.6b")
CHROMA_DIR = Path("chroma")


def collection_name(filename):
    """Un nom de collection Chroma valide et unique par PDF."""
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "-", Path(filename).stem).strip("-_")[:40] or "doc"
    digest = hashlib.sha1(filename.encode()).hexdigest()[:8]
    return f"{stem}-{digest}"


def open_collection(collection):
    """Ouvre (ou crée) une collection Chroma sauvegardée sur le disque."""
    return Chroma(collection_name=collection,
                  persist_directory=str(CHROMA_DIR),
                  embedding_function=OllamaEmbeddings(model=MODEL))


def build_collection(collection, rows, batch_size=32):
    """Reconstruit la collection à partir des passages (filename, page, texte)."""
    store = open_collection(collection)
    store.delete_collection()              # on repart de zéro
    store = open_collection(collection)
    for start in range(0, len(rows), batch_size):
        group = rows[start:start + batch_size]
        docs, ids = [], []
        for offset, (filename, page, text) in enumerate(group):
            pid = start + offset + 1       # ID du passage : 1, 2, 3...
            docs.append(Document(page_content=text,
                                 metadata={"filename": filename, "page": page, "pid": pid}))
            ids.append(str(pid))
        store.add_documents(docs, ids=ids)  # Chroma appelle le modèle d'embedding ici
    return store