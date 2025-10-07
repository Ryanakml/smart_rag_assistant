import streamlit as st
from pathlib import Path
import requests
import sys
from pathlib import Path as _P
import subprocess
import time
import logging

# Ensure project root is on sys.path when executed via `streamlit run src/app/ui.py`
PROJECT_ROOT = _P(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config_loader import load_config  # type: ignore
from src.embedding.retriever import ChromaRetriever  # type: ignore

cfg = load_config()
API_URL = f"http://localhost:{cfg['api']['port']}/ask"

st.set_page_config(page_title="Smart Personal Knowledge Assistant")
st.title("Smart Personal Knowledge Assistant")

st.sidebar.header("Document Management")
raw_dir = Path(cfg['paths']['raw_dir'])
raw_dir.mkdir(parents=True, exist_ok=True)

def run_indexing_flow():
    """Trigger Prefect deployment to update embeddings."""
    # Using subprocess to run prefect deployment; capture incremental output
    cmd = ["prefect", "deployment", "run", "rag_update_flow/rag_update_flow", "--param", "poll=false", "--param", "iterations=1"]
    start_time = time.time()
    with st.spinner("Indexing documents (Prefect flow running)..."):
        try:
            proc = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=600)
            if proc.returncode != 0:
                st.error(f"Indexing failed (exit {proc.returncode}).\nSTDERR:\n{proc.stderr.splitlines()[-10:]}")
                logging.error(proc.stderr)
                return False
            else:
                # Show last few lines of stdout for transparency
                tail_out = '\n'.join(proc.stdout.splitlines()[-10:])
                st.success("Indexing completed.")
                st.caption(f"Flow runtime: {time.time() - start_time:.1f}s")
                with st.expander("Flow output (last lines)"):
                    st.code(tail_out or '(no output)')
                return True
        except subprocess.TimeoutExpired:
            st.error("Indexing timed out.")
            return False
        except FileNotFoundError:
            st.error("Prefect CLI not found. Ensure Prefect is installed in this environment.")
            return False

uploaded_files = st.sidebar.file_uploader("Upload documents", type=["pdf", "docx", "txt"], accept_multiple_files=True)
auto_index = st.sidebar.checkbox("Auto index after upload", value=True)
manual_index = st.sidebar.button("Run Indexing Now")

upload_triggered = False
if uploaded_files:
    for uf in uploaded_files:
        out_path = raw_dir / uf.name
        with open(out_path, 'wb') as f:
            f.write(uf.read())
    st.sidebar.success("Files uploaded to raw directory.")
    upload_triggered = True
    if auto_index:
        run_indexing_flow()

if manual_index and not (uploaded_files and auto_index):
    run_indexing_flow()

st.sidebar.subheader("Indexed Stats")
retriever = ChromaRetriever(
    persist_dir=cfg['paths']['chroma_persist_dir'],
    collection_name=cfg['embedding']['persist_collection'],
    model_name=cfg['embedding']['model_name'],
    top_k=cfg['retrieval']['top_k']
)

def chroma_stats():
    try:
        coll = retriever.collection
        total_chunks = coll.count()
        doc_ids = set()
        # Attempt to derive distinct doc ids if not too large
        if total_chunks and total_chunks <= 5000:
            data = coll.get(include=["metadatas"], limit=total_chunks)
            for cid in data.get('ids', []):
                # chunk_id pattern: <doc_id>_<i>
                parts = cid.rsplit('_', 1)
                doc_ids.add(parts[0])
        return total_chunks, len(doc_ids) if doc_ids else None
    except Exception:
        return 0, None

chunks, distinct_docs = chroma_stats()
st.sidebar.metric("Chunks", chunks)
if distinct_docs is not None:
    st.sidebar.metric("Documents", distinct_docs)
else:
    st.sidebar.caption("Docs: (calc skipped)")

st.header("Ask a Question")
question = st.text_input("Your question")
top_k = st.number_input("Top K (override)", min_value=1, max_value=20, value=cfg['retrieval']['top_k'])
if st.button("Ask"):
    if not question.strip():
        st.warning("Enter a question")
    else:
        with st.spinner("Querying RAG pipeline..."):
            payload = {"question": question, "top_k": int(top_k)}
            try:
                resp = requests.post(API_URL, json=payload, timeout=120)
            except Exception as e:
                st.error(f"Request failed: {e}")
            else:
                if resp.status_code == 200:
                    data = resp.json()
                    st.subheader("Answer")
                    st.write(data['answer'])
                    st.caption(f"Retrieved {len(data['retrieved'])} chunks")
                    with st.expander("Retrieved Context"):
                        for r in data['retrieved']:
                            st.markdown(f"**{r['id']}**: {r['text']}")
                else:
                    st.error(f"Error: {resp.status_code} | {resp.text}")
