import os

import requests
import streamlit as st

API = os.getenv("RAG_API", "http://127.0.0.1:8000")
TIMEOUT = 1800   # 30 min : l'indexation et la génération sont lentes sur CPU

st.set_page_config(page_title="RAG Lab 2", layout="wide")
st.title("RAG Lab : Ollama & LangChain")


def call(method, route, **kwargs):
    """Appelle l'API FastAPI et affiche une erreur lisible si ça échoue."""
    try:
        r = requests.request(method, f"{API}{route}", timeout=TIMEOUT, **kwargs)
    except requests.ConnectionError:
        st.error(f"API injoignable sur {API}. Lance : python -m uvicorn app:app --port 8000")
        return None
    if not r.ok:
        try:
            detail = r.json().get("detail")
        except ValueError:
            detail = r.text
        st.error(f"{r.status_code} : {detail}")
        return None
    return r.json()


# ------------------------------------------------- Barre latérale : source ---
with st.sidebar:
    st.header("1. Source")
    upload = st.file_uploader("Choose a local PDF", type=["pdf"])
    if st.button("Index PDF", disabled=upload is None, use_container_width=True):
        with st.spinner("Extraction, découpage et embeddings (lent sur CPU)..."):
            res = call("POST", "/index",
                       files={"file": (upload.name, upload.getvalue(), "application/pdf")})
        if res:
            st.success(f"**{res['filename']}** indexé : {res['passages']} passages, "
                       f"{res['pages']} pages")
            st.session_state.pop("result", None)

    info = call("GET", "/status")
    if info:
        st.caption(f"Source active : **{info['active_filename'] or 'aucune'}**")
        st.caption(f"Embedding : `{info['embedding_model']}` | Chat : `{info['chat_model']}`")

# ------------------------------------------------------ Zone principale ---
st.header("2. Question")
question = st.text_area("Question", "Why does the Transformer decoder mask future positions?")
c1, c2 = st.columns(2)
k = c1.slider("Passages", 1, 10, 4)
output = c2.radio("Output", ["Passages only", "Answer with sources"], horizontal=True)

if st.button("Run", type="primary", disabled=not question.strip()):
    route = "/retrieve" if output == "Passages only" else "/ask"
    body = {"question": question, "mode": "dense", "k": k}
    with st.spinner("Recherche..." if route == "/retrieve" else "Génération (lent sur CPU)..."):
        st.session_state["result"] = call("POST", route, json=body)

# ------------------------------------------------------------ Résultats ---
res = st.session_state.get("result")
if res:
    if "answer" in res:
        st.header("3. Answer")
        st.markdown(res["answer"])
        st.caption(f"Statut : **{res['status']}** | IDs cités : {res['cited_ids']}"
                   + (f" | IDs invalides : {res['invalid_ids']}" if res["invalid_ids"] else ""))
    st.header("Evidence")
    for p in res["passages"]:
        with st.expander(f"[{p['id']}] {p['filename']}, page {p['page']} (rang {p['rank']})",
                         expanded=True):
            st.write(p["excerpt"])
    with st.expander("Run metadata"):
        st.json(res["run"])