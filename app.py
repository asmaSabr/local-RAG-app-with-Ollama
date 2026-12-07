"""Backend FastAPI : indexation, recherche et génération."""
import math
import os
import re
import sqlite3
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

import embeddings
from ingest import extract

CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3.5:2b")
DB_PATH = Path("index.db")
UPLOAD_DIR = Path("uploads")
MAX_BYTES, MAX_PAGES, MAX_PASSAGES = 25 * 1024 * 1024, 500, 3000
ABSTAIN = "I cannot answer this from the document."

app = FastAPI(title="RAG Lab 2 - Ollama & LangChain")


# ------------------------------------------------------------ SQLite ---
def db():
    """Ouvre la petite base SQLite (et crée les tables si besoin)."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
    conn.execute("""CREATE VIRTUAL TABLE IF NOT EXISTS passages USING fts5(
        collection UNINDEXED, pid UNINDEXED, filename UNINDEXED, page UNINDEXED,
        text, tokenize='porter unicode61')""")
    return conn


def set_meta(conn, **values):
    conn.executemany("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                     [(k, str(v)) for k, v in values.items()])


def get_meta(conn):
    return dict(conn.execute("SELECT key, value FROM meta").fetchall())


def active_source():
    """Renvoie la collection active, ou une erreur 503 / 409."""
    conn = db()
    meta = get_meta(conn)
    conn.close()
    collection = meta.get("active_collection")
    if not collection:
        raise HTTPException(503, "Pas encore d'index : envoie un PDF avec POST /index.")
    built_with = meta.get(f"embed_model:{collection}")
    if built_with != embeddings.MODEL:
        raise HTTPException(409, f"Index construit avec {built_with}, modèle actuel "
                                 f"{embeddings.MODEL}. Réindexe le PDF.")
    return collection, meta.get("active_filename", "")


# ------------------------------------------------------------ /index ---
@app.post("/index")
async def index_pdf(file: UploadFile = File(...)):
    filename = Path(file.filename or "").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Envoie un fichier .pdf.")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Fichier de plus de 25 Mio. Découpe-le.")
    UPLOAD_DIR.mkdir(exist_ok=True)
    path = UPLOAD_DIR / filename
    path.write_bytes(data)

    # 1. Extraction + découpage (ingest.py)
    try:
        rows = extract(path, max_pages=MAX_PAGES)
    except ValueError as exc:
        raise HTTPException(413, str(exc))
    except Exception as exc:
        raise HTTPException(400, f"PDF illisible : {exc}")
    if not rows:
        raise HTTPException(422, "Aucun texte sélectionnable (un PDF scanné nécessite l'OCR).")
    if len(rows) > MAX_PASSAGES:
        raise HTTPException(413, f"{len(rows)} passages (limite {MAX_PASSAGES}).")

    # 2. Embeddings + Chroma (embeddings.py)
    collection = embeddings.collection_name(filename)
    try:
        embeddings.build_collection(collection, rows)
    except Exception as exc:
        raise HTTPException(503, f"Échec de l'embedding. Ollama tourne-t-il ? ({exc})")

    # 3. Copie des passages dans SQLite + collection active
    conn = db()
    conn.execute("DELETE FROM passages WHERE collection = ?", (collection,))
    conn.executemany(
        "INSERT INTO passages(collection, pid, filename, page, text) VALUES (?, ?, ?, ?, ?)",
        [(collection, i + 1, f, p, t) for i, (f, p, t) in enumerate(rows)])
    set_meta(conn, active_collection=collection, active_filename=filename,
             **{f"embed_model:{collection}": embeddings.MODEL})
    conn.commit()
    conn.close()
    return {"filename": filename, "collection": collection, "passages": len(rows),
            "pages": max(p for _, p, _ in rows), "embedding_model": embeddings.MODEL}


@app.get("/status")
def status():
    conn = db()
    meta = get_meta(conn)
    conn.close()
    return {"active_filename": meta.get("active_filename"),
            "active_collection": meta.get("active_collection"),
            "embedding_model": embeddings.MODEL, "chat_model": CHAT_MODEL}

# --------------------------------------------------------- /retrieve ---
class Query(BaseModel):
    """Corps JSON d'une requête /retrieve ou /ask."""
    question: str = Field(min_length=1, max_length=2000)
    mode: Literal["dense", "hybrid"] = "dense"
    k: int = Field(4, ge=1, le=10)


def dense_ranking(store, question, n):
    """Recherche par sens : les n passages dont le vecteur est le plus proche de la question."""
    docs = store.similarity_search(question, k=n)
    return [int(d.metadata["pid"]) for d in docs]


def passages_by_id(conn, collection, pids):
    """Récupère fichier, page et texte de chaque passage depuis SQLite."""
    if not pids:
        return {}
    marks = ",".join("?" * len(pids))
    rows = conn.execute(
        f"SELECT pid, filename, page, text FROM passages "
        f"WHERE collection = ? AND pid IN ({marks})",
        (collection, *pids)).fetchall()
    return {int(pid): (f, int(p), t) for pid, f, p, t in rows}


def select_passages(q):
    """Sélectionne les passages pour une question (utilisé par /retrieve ET /ask)."""
    collection, filename = active_source()
    store = embeddings.open_collection(collection)
    try:
        chosen = dense_ranking(store, q.question, q.k)
    except Exception as exc:
        raise HTTPException(503, f"Recherche impossible. Ollama tourne-t-il ? ({exc})")

    conn = db()
    info = passages_by_id(conn, collection, chosen)
    conn.close()

    passages = [{"id": pid, "filename": info[pid][0], "page": info[pid][1],
                 "excerpt": info[pid][2], "rank": i + 1}
                for i, pid in enumerate(chosen)]
    run = {"filename": filename, "collection": collection, "mode": q.mode,
           "k": q.k, "embedding_model": embeddings.MODEL}
    return passages, run


@app.post("/retrieve")
def retrieve(q: Query):
    passages, run = select_passages(q)
    return {"question": q.question, "passages": passages, "run": run}

# -------------------------------------------------------------- /ask ---
SYSTEM_PROMPT = f"""You answer questions using ONLY the numbered excerpts from a PDF.
Rules:
- End every factual sentence with the bracketed ID of its supporting excerpt, e.g. [12] or [3][7].
- Use only IDs that appear in the excerpts. Do not use outside knowledge.
- If the excerpts do not contain the answer, reply exactly: "{ABSTAIN}"
- Be concise: at most 5 sentences."""


def generate(messages):
    """Appelle le modèle de chat local via LangChain."""
    try:   # on désactive le mode "thinking" : beaucoup plus rapide sur CPU
        reply = ChatOllama(model=CHAT_MODEL, temperature=0, num_predict=512,
                           reasoning=False).invoke(messages)
    except Exception as exc:
        if "think" not in str(exc).lower():
            raise
        # modèle sans mode thinking : on réessaie sans l'option
        reply = ChatOllama(model=CHAT_MODEL, temperature=0, num_predict=512).invoke(messages)
    return re.sub(r"<think>.*?</think>", "", reply.content, flags=re.S).strip()


@app.post("/ask")
def ask(q: Query):
    passages, run = select_passages(q)          # même sélection que /retrieve

    # On construit le contexte : chaque extrait précédé de son ID et de sa page
    context = "\n\n".join(
        f"[{p['id']}] ({p['filename']}, page {p['page']})\n{p['excerpt']}"
        for p in passages)
    messages = [SystemMessage(SYSTEM_PROMPT),
                HumanMessage(f"Excerpts:\n{context}\n\nQuestion: {q.question}")]

    try:
        answer = generate(messages)
    except Exception as exc:
        raise HTTPException(503, f"Le modèle de chat a échoué. {CHAT_MODEL} est-il téléchargé ? ({exc})")

    # Vérification des citations
    cited = sorted({int(x) for x in re.findall(r"\[(\d+)\]", answer)})
    shown = {p["id"] for p in passages}
    status = "abstained" if ABSTAIN.lower().rstrip(".") in answer.lower() else "answered"
    return {"question": q.question, "answer": answer, "status": status,
            "cited_ids": cited,
            "invalid_ids": [i for i in cited if i not in shown],
            "passages": passages,
            "run": {**run, "chat_model": CHAT_MODEL}}