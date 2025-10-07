from src.embedding.retriever import ChromaRetriever
from src.utils.config_loader import load_config

def test_retriever_init():
    cfg = load_config()
    r = ChromaRetriever(
        persist_dir=cfg['paths']['chroma_persist_dir'],
        collection_name=cfg['embedding']['persist_collection'],
        model_name=cfg['embedding']['model_name'],
        top_k=cfg['retrieval']['top_k']
    )
    assert r.top_k == cfg['retrieval']['top_k']
