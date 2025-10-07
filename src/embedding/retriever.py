from typing import List, Dict
import os

# Suppress Chroma/Posthog telemetry noise (network attempts causing errors in offline mode)
os.environ.setdefault("CHROMA_TELEMETRY_DISABLED", "TRUE")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")

import chromadb
from chromadb.utils import embedding_functions
try:
    from chromadb.config import Settings
except ImportError:  # older chromadb versions
    Settings = None  # type: ignore

class ChromaRetriever:
    def __init__(self, persist_dir: str, collection_name: str, model_name: str, top_k: int = 4):
        if Settings is not None:
            self.client = chromadb.PersistentClient(path=persist_dir, settings=Settings(anonymized_telemetry=False))
        else:
            # Fallback for older versions
            self.client = chromadb.PersistentClient(path=persist_dir)
        self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=model_name)
        self.collection = self.client.get_or_create_collection(name=collection_name, embedding_function=self.ef)
        self.top_k = top_k

    def retrieve(self, query: str, k: int | None = None) -> List[Dict]:
        k = k or self.top_k
        res = self.collection.query(query_texts=[query], n_results=k)
        out = []
        for i in range(len(res['ids'][0])):
            out.append({
                'id': res['ids'][0][i],
                'text': res['documents'][0][i],
                'metadata': res['metadatas'][0][i]
            })
        return out

    def count(self) -> int:
        """Return number of stored chunks in the collection."""
        try:
            return self.collection.count()  # chromadb collection count
        except Exception:
            return 0
