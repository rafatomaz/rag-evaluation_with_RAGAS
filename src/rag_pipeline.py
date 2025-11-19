# src/rag_pipeline.py
import os
import pickle
from pathlib import Path
from typing import List, Dict

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from openai import OpenAI

INDEX_PATH = Path("data/index.faiss")
META_PATH = Path("data/index_meta.pkl")

EMBED_MODEL_NAME = os.getenv(
    "EMBED_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


class SimpleRAG:
    def __init__(self, k: int = 4):
        self.k = k
        self.index = faiss.read_index(str(INDEX_PATH))
        with META_PATH.open("rb") as f:
            meta = pickle.load(f)
        self.texts = meta["texts"]
        self.embed_model_name = meta["embed_model"]
        self.embed_model = SentenceTransformer(self.embed_model_name)
        self.client = OpenAI(api_key=OPENAI_API_KEY)

    def retrieve(self, query: str) -> List[str]:
        q_emb = self.embed_model.encode([query]).astype("float32")
        distances, indices = self.index.search(q_emb, self.k)
        idxs = indices[0]
        return [self.texts[i] for i in idxs]

    def _build_prompt(self, question: str, contexts: List[str]) -> str:
        context_str = "\n\n----\n\n".join(contexts)
        return f"""Você é um assistente que responde perguntas com base estritamente no contexto fornecido.

Contexto:
{context_str}

Pergunta: {question}

Responda de forma clara e objetiva. Se não encontrar a resposta no contexto, diga que não encontrou informação suficiente.
"""

    def answer(self, question: str) -> Dict:
        contexts = self.retrieve(question)
        prompt = self._build_prompt(question, contexts)

        response = self.client.chat.completions.create(
            model="gpt-4o-mini",  # ou outro modelo
            messages=[
                {"role": "system", "content": "Você é um assistente útil para perguntas sobre os documentos."},
                {"role": "user", "content": prompt},
            ],
        )
        answer = response.choices[0].message.content

        return {
            "question": question,
            "answer": answer,
            "contexts": contexts,
        }


if __name__ == "__main__":
    rag = SimpleRAG()
    q = "O que significa quando a luz da unidade IDE do notebook está acesa ou intermitente?"
    out = rag.answer(q)
    print("Resposta:", out["answer"])
