from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from ..utils.config_loader import load_config
from ..embedding.retriever import ChromaRetriever
from ..llm.rag_chain import OllamaRAGChain
import uvicorn
import logging

cfg = load_config()
app = FastAPI(title="Smart Personal Knowledge Assistant")

# Optional Prometheus metrics
if cfg.get('monitoring', {}).get('enable_prometheus', False):
    from .metrics_middleware import MetricsMiddleware, router as metrics_router
    app.add_middleware(MetricsMiddleware)
    app.include_router(metrics_router)

retriever = ChromaRetriever(
    persist_dir=cfg['paths']['chroma_persist_dir'],
    collection_name=cfg['embedding']['persist_collection'],
    model_name=cfg['embedding']['model_name'],
    top_k=cfg['retrieval']['top_k']
)
rag_chain = OllamaRAGChain(
    retriever=retriever,
    model=cfg['llm']['model'],
    system_prompt=cfg['llm']['system_prompt'],
    temperature=cfg['llm']['temperature'],
    max_tokens=cfg['llm']['max_tokens']
)

# --- Optional bootstrap ingestion if collection empty ---
def _bootstrap_if_empty():
    if retriever.count() > 0:
        return
    logging.info("Embedding store empty; performing one-time bootstrap ingestion.")
    try:
        from ..ingestion.loader import load_documents
        from ..ingestion.cleaner import process_documents
        from ..embedding.generate import generate_embeddings, save_processed
        docs = load_documents(cfg['paths']['raw_dir'])
        if not docs:
            logging.warning("No raw documents found to bootstrap.")
            return
        processed = process_documents(
            docs,
            max_tokens=cfg['chunking']['max_tokens'],
            overlap=cfg['chunking']['overlap'],
            tokenizer=cfg['chunking']['tokenizer']
        )
        if not processed:
            logging.warning("No chunks produced during bootstrap.")
            return
        save_processed(processed, cfg['paths']['processed_dir'])
        generate_embeddings(
            processed,
            cfg['paths']['chroma_persist_dir'],
            cfg['embedding']['persist_collection'],
            cfg['embedding']['model_name']
        )
        logging.info(f"Bootstrap ingestion complete. Chunks now: {retriever.count()}")
    except Exception as e:
        logging.error(f"Bootstrap ingestion failed: {e}")

_bootstrap_if_empty()

class AskRequest(BaseModel):
    question: str
    top_k: int | None = None

class AskResponse(BaseModel):
    answer: str
    retrieved: list

@app.post('/ask', response_model=AskResponse)
def ask(req: AskRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail='Question is empty')
    result = rag_chain.run(req.question, top_k=req.top_k)
    logging.info(f"Question received; retrieved {len(result['retrieved'])} chunks.")
    return AskResponse(answer=result['answer'], retrieved=result['retrieved'])

@app.get('/debug/retrieval')
def debug_retrieval(q: str, k: int | None = None):
    if not q.strip():
        raise HTTPException(status_code=400, detail='Query is empty')
    res = retriever.retrieve(q, k=k or cfg['retrieval']['top_k'])
    return {
        'query': q,
        'returned': len(res),
        'store_count': retriever.count(),
        'results': res
    }

if __name__ == '__main__':
    uvicorn.run(app, host=cfg['api']['host'], port=cfg['api']['port'])
