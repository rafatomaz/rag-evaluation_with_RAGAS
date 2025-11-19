# src/build_index.py
import os
import pickle
from pathlib import Path
from typing import List

import faiss
from sentence_transformers import SentenceTransformer

import pdfplumber

DOCS_PATH = Path("data/docs")
INDEX_PATH = Path("data/index.faiss")
META_PATH = Path("data/index_meta.pkl")

EMBED_MODEL_NAME = os.getenv(
    "EMBED_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")


def load_documents() -> List[str]:
    texts = []
    for file in DOCS_PATH.glob("**/*"):
        ext = file.suffix.lower()

        # TXT e MD
        if ext in [".txt", ".md"]:
            texts.append(file.read_text(encoding="utf-8"))

        # PDF
        elif ext == ".pdf":
            print(f"Lendo PDF: {file}")
            texts.append(extract_text_from_pdf(file))

    return texts


def extract_text_from_pdf(path: Path) -> str:
    txt = ""
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            txt += page.extract_text() or ""
            txt += "\n"
    return txt


def chunk_text(text: str, max_chars: int = 800, overlap: int = 100) -> List[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
    return chunks


def main():
    print("Carregando documentos...")
    raw_docs = load_documents()
    texts = []
    for doc in raw_docs:
        texts.extend(chunk_text(doc))

    print(f"Total de chunks: {len(texts)}")

    print("Carregando modelo de embeddings...")
    model = SentenceTransformer(EMBED_MODEL_NAME)
    embeddings = model.encode(texts, show_progress_bar=True)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings.astype("float32"))

    print("Salvando índice FAISS e metadados...")
    faiss.write_index(index, str(INDEX_PATH))
    with META_PATH.open("wb") as f:
        pickle.dump({"texts": texts, "embed_model": EMBED_MODEL_NAME}, f)

    print("Index criado com sucesso.")


if __name__ == "__main__":
    main()
