from pathlib import Path
from typing import List, Dict
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions
import json


def ensure_dir(p: str | Path):
    Path(p).mkdir(parents=True, exist_ok=True)


def save_processed(processed: List[Dict], processed_dir: str):
    ensure_dir(processed_dir)
    out_path = Path(processed_dir) / 'processed_chunks.jsonl'
    with open(out_path, 'w', encoding='utf-8') as f:
        for rec in processed:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    return out_path


def generate_embeddings(processed: List[Dict], persist_dir: str, collection_name: str, model_name: str):
    ensure_dir(persist_dir)
    client = chromadb.PersistentClient(path=persist_dir)
    sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=model_name)
    collection = client.get_or_create_collection(name=collection_name, embedding_function=sentence_transformer_ef)

    ids = [p['chunk_id'] for p in processed]
    texts = [p['text'] for p in processed]
    metadatas = [{k: v for k, v in p.items() if k not in ('text', 'chunk_id')} for p in processed]

    # Avoid duplicates: filter ids not already present
    existing = set(collection.get(ids=ids)['ids']) if ids else set()
    new_records = [(i, t, m) for i, t, m in zip(ids, texts, metadatas) if i not in existing]
    if new_records:
        collection.add(ids=[r[0] for r in new_records], documents=[r[1] for r in new_records], metadatas=[r[2] for r in new_records])
    return collection, len(new_records)
