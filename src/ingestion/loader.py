from pathlib import Path
from typing import List, Dict
from docx import Document
from pypdf import PdfReader

SUPPORTED_EXT = {'.pdf', '.docx', '.txt'}

def read_txt(path: Path) -> str:
    return path.read_text(encoding='utf-8', errors='ignore')


def read_docx(path: Path) -> str:
    doc = Document(str(path))
    return '\n'.join(p.text for p in doc.paragraphs)


def read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    texts = []
    for page in reader.pages:
        try:
            texts.append(page.extract_text() or '')
        except Exception:
            continue
    return '\n'.join(texts)


READERS = {'.txt': read_txt, '.docx': read_docx, '.pdf': read_pdf}


def load_documents(raw_dir: str) -> List[Dict]:
    docs: List[Dict] = []
    for fp in Path(raw_dir).glob('*'):
        if not fp.is_file():
            continue
        ext = fp.suffix.lower()
        if ext not in SUPPORTED_EXT:
            continue
        text = READERS[ext](fp)
        docs.append({
            'id': fp.stem,
            'path': str(fp),
            'ext': ext,
            'text': text
        })
    return docs

if __name__ == '__main__':
    import sys
    directory = sys.argv[1] if len(sys.argv) > 1 else 'data/raw'
    print(f"Loaded {len(load_documents(directory))} documents")
