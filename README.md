# Smart Personal Knowledge Assistant

Local end-to-end Retrieval Augmented Generation (RAG) system with Prefect orchestration, MLflow tracking, DVC versioning, ChromaDB vector store, FastAPI backend, Streamlit UI, and Ollama for local LLM inference.

## Features
- Drop PDFs/DOCX/TXT in `data/raw/` or upload via Streamlit.
- Prefect flow detects new files, extracts, cleans, token-chunks, creates embeddings (SentenceTransformers `all-MiniLM-L6-v2`).
- Stores vectors in persistent local ChromaDB.
- MLflow logs parameters, metrics, artifacts to local SQLite backend.
- DVC versions processed text and embeddings.
- FastAPI `/ask` endpoint performs retrieval + RAG prompt build + calls local Ollama model (Mistral / Phi-3 / Llama-3).
- Streamlit UI for upload, stats, and Q&A.

## Directory Layout
```
smart_rag_assistant/
  data/
    raw/
    processed/
    embeddings/
  src/
    ingestion/
    embedding/
    llm/
    flows/
    utils/
    app/
  configs/
  tests/
```

## Configuration
See `configs/config.yaml`.

## Installation (Local)
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install Ollama and pull models:
```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull mistral
```

## Run MLflow Tracking UI
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns -p 5000
```

## Run Prefect
```bash
prefect server start &  # UI at 4200
prefect work-pool create local-pool || true
prefect deployment build src/flows/rag_update_flow.py:rag_update_flow -n rag_update_flow
prefect deployment apply rag_update_flow-deployment.yaml
prefect agent start -p local-pool
```

Or run once manually:
```bash
python src/flows/rag_update_flow.py
```

## FastAPI
```bash
python -m src.app.api
# test
curl -X POST http://localhost:8000/ask -H 'Content-Type: application/json' -d '{"question": "What is in the docs?"}'
```

## Streamlit UI
```bash
streamlit run src/app/ui.py --server.port 8501
```

## DVC
```bash
dvc init
dvc repro
```

## Tests
```bash
pytest -q
```

## Docker Compose
Build and start the full stack (MLflow, Prefect, API, Streamlit, Ollama, Prometheus, Grafana):
```bash
docker compose up --build
```
Services:
- FastAPI API: http://localhost:8000
- Streamlit UI: http://localhost:8501
- MLflow: http://localhost:5000
- Prefect (2.x): http://localhost:4200
- Ollama: http://localhost:11434
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000 (default creds: admin / admin)

Add Grafana Prometheus datasource URL: http://prometheus:9090 and import a dashboard for FastAPI latency.

Metrics endpoint exposed at `/metrics` when `monitoring.enable_prometheus=true` in config.

## Monitoring (Optional)
You can instrument FastAPI with Prometheus middleware and export metrics to Grafana.

## RAG Prompt Strategy
See `src/llm/prompt_template.py`.

## Notes
- All local; no external network calls except model download.
- Ensure adequate disk space for embeddings.

## TODO / Enhancements
- Add Prometheus + Grafana docker services.
- Add FAISS alternative store.
- Add incremental chunk hashing to skip unchanged content.
- Add unit tests for chunking & retrieval ranking.
