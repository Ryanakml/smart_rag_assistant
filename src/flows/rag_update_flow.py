from prefect import flow, task, get_run_logger
from pathlib import Path
import time
import fitz  # PyMuPDF
from typing import List
from ..utils.config_loader import load_config
from ..ingestion.loader import load_documents
from ..ingestion.cleaner import process_documents
from ..embedding.generate import generate_embeddings, save_processed
from ..utils import mlflow_logger
from ..utils.dvc_helper import dvc_add, dvc_commit, ensure_dvc_initialized

@task
def detect_new_files(raw_dir: str, processed_dir: str) -> List[str]:
    processed_marker = Path(processed_dir) / 'processed_chunks.jsonl'
    processed_docs = set()
    if processed_marker.exists():
        # naive approach: parse existing file lines to collect doc_ids
        with open(processed_marker, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    import json
                    rec = json.loads(line)
                    processed_docs.add(rec['doc_id'])
                except Exception:
                    continue
    new_files = []
    for fp in Path(raw_dir).glob('*'):
        if fp.is_file() and fp.stem not in processed_docs:
            new_files.append(str(fp))
    return new_files

@task
def extract_and_clean(file_paths: List[str], cfg: dict):
    docs = []
    if file_paths:
        all_docs = load_documents(cfg['paths']['raw_dir'])
        target_names = {Path(p).stem for p in file_paths}
        docs = [d for d in all_docs if d['id'] in target_names]
    processed = process_documents(docs, max_tokens=cfg['chunking']['max_tokens'], overlap=cfg['chunking']['overlap'], tokenizer=cfg['chunking']['tokenizer'])
    out_path = save_processed(processed, cfg['paths']['processed_dir'])
    return processed, out_path

@task
def embed_and_store(processed, cfg: dict):
    collection, new_count = generate_embeddings(processed, cfg['paths']['chroma_persist_dir'], cfg['embedding']['persist_collection'], cfg['embedding']['model_name'])
    return new_count

@task
def log_and_version(processed_path: str, new_count: int, cfg: dict):
    mlflow_logger.setup_mlflow(cfg['paths']['mlflow_tracking_uri'])
    exp_id = mlflow_logger.get_or_create_experiment('RAG_Embeddings', artifact_location=cfg['paths']['mlflow_artifact_uri'])
    with mlflow_logger.mlflow_run('RAG_Embeddings', run_name='embedding_update', tags={'component': 'embedding'}):
        mlflow_logger.log_params({'model': cfg['embedding']['model_name'], 'chunks_added': new_count})
        if Path(processed_path).exists():
            mlflow_logger.log_artifact(processed_path)
    # DVC
    ensure_dvc_initialized()
    dvc_add([processed_path, cfg['paths']['chroma_persist_dir']])
    dvc_commit("Update embeddings and processed docs")

@flow(name="rag_update_flow")
def rag_update_flow(poll: bool = False, iterations: int = 1):
    logger = get_run_logger()
    cfg = load_config()
    for i in range(iterations):
        new_files = detect_new_files(cfg['paths']['raw_dir'], cfg['paths']['processed_dir'])
        if not new_files:
            logger.info("No new files detected.")
        else:
            logger.info(f"Detected new files: {new_files}")
            processed, processed_path = extract_and_clean(new_files, cfg)
            if processed:
                new_count = embed_and_store(processed, cfg)
                log_and_version(processed_path, new_count, cfg)
                logger.info(f"Added {new_count} new chunks")
        if not poll:
            break
        time.sleep(cfg['prefect']['schedule_interval_seconds'])

if __name__ == '__main__':
    rag_update_flow(poll=False, iterations=1)
