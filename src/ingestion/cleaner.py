import re
from typing import List, Dict
import tiktoken

def basic_clean(text: str) -> str:
    text = text.replace('\r', ' ').replace('\n', ' ').strip()
    text = re.sub(r'\s+', ' ', text)
    return text


def chunk_text(text: str, max_tokens: int = 512, overlap: int = 50, tokenizer_name: str = 'cl100k_base') -> List[str]:
    enc = tiktoken.get_encoding(tokenizer_name)
    tokens = enc.encode(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text = enc.decode(chunk_tokens)
        chunks.append(chunk_text)
        if end == len(tokens):
            break
        start = end - overlap  # overlap
        if start < 0:
            start = 0
    return chunks


def process_documents(docs: List[Dict], max_tokens: int, overlap: int, tokenizer: str) -> List[Dict]:
    processed = []
    for d in docs:
        cleaned = basic_clean(d['text'])
        if not cleaned:
            continue
        chunks = chunk_text(cleaned, max_tokens=max_tokens, overlap=overlap, tokenizer_name=tokenizer)
        for i, ch in enumerate(chunks):
            processed.append({
                'doc_id': d['id'],
                'chunk_id': f"{d['id']}_{i}",
                'text': ch,
                'source_path': d['path']
            })
    return processed
