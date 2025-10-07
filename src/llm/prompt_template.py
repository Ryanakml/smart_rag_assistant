BASE_RAG_PROMPT = """System: {system_prompt}\n\nContext:\n{context}\n\nUser Question: {question}\n\nAnswer concisely, citing sources if possible.""".strip()

def build_prompt(system_prompt: str, context_chunks: list[str], question: str) -> str:
    context = "\n---\n".join(context_chunks)
    return BASE_RAG_PROMPT.format(system_prompt=system_prompt, context=context, question=question)
