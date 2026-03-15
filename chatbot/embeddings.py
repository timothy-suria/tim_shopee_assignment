

from __future__ import annotations
import os, json
from typing import List

from vector_store import VectorStore


def get_embedding(text: str) -> List[float]:
    """Call Gemini embeddings API. Returns a list of floats."""
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set")
    from google import genai
    client = genai.Client(api_key=api_key)
    resp = client.models.embed_content(
        model="gemini-embedding-exp-03-07",
        contents=text,
    )
    return list(resp.embeddings[0].values)


def index_receipt(receipt_id: int, text: str, metadata: dict):
    """Embed a receipt's text and upsert into the vector store."""
    try:
        emb = get_embedding(text)
    except Exception:
        return  # silently skip if no API key
    vs = VectorStore(db_path="vectors.db")
    vs.upsert(id=str(receipt_id), embedding=emb, metadata=metadata)
