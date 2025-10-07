import requests
from typing import List, Dict
from .prompt_template import build_prompt

class OllamaRAGChain:
    def __init__(self, retriever, model: str, system_prompt: str, temperature: float = 0.2, max_tokens: int = 512, ollama_host: str = 'http://localhost:11434'):
        self.retriever = retriever
        self.model = model
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.ollama_host = ollama_host.rstrip('/')

    def run(self, question: str, top_k: int | None = None) -> Dict:
        retrieved = self.retriever.retrieve(question, k=top_k)
        context_chunks = [r['text'] for r in retrieved]
        prompt = build_prompt(self.system_prompt, context_chunks, question)
        payload = {
            "model": self.model,
            "prompt": prompt,
            "options": {
                "temperature": self.temperature
            },
            "stream": False
        }
        resp = requests.post(f"{self.ollama_host}/api/generate", json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        return {
            'answer': data.get('response', ''),
            'retrieved': retrieved,
            'prompt': prompt
        }
