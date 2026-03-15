
from __future__ import annotations
import math, json, sqlite3, threading
from typing import List, Tuple, Optional


# pure-python cosine similarity 
def _dot(a: List[float], b: List[float]) -> float:
    s = 0.0
    for i in range(len(a)):
        s += a[i] * b[i]
    return s


def _norm(v: List[float]) -> float:
    s = 0.0
    for x in v:
        s += x * x
    return math.sqrt(s)


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Return cosine similarity in [-1, 1].  Pure Python, no libraries."""
    if len(a) != len(b):
        raise ValueError(f"dimension mismatch: {len(a)} vs {len(b)}")
    na = _norm(a)
    nb = _norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return _dot(a, b) / (na * nb)


# VectorStore clas
class VectorStore:

    def __init__(self, db_path: str = "vectors.db"):
        self._db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS vectors (
                id         TEXT PRIMARY KEY,
                embedding  TEXT NOT NULL,
                metadata   TEXT
            )
            """
        )
        self._conn.commit()

    # write 
    def upsert(self, id: str, embedding: List[float], metadata: Optional[dict] = None):
        emb_json = json.dumps(embedding)
        meta_json = json.dumps(metadata) if metadata else None
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO vectors (id, embedding, metadata)
                VALUES (?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET embedding=excluded.embedding,
                                              metadata=excluded.metadata
                """,
                (id, emb_json, meta_json),
            )
            self._conn.commit()

    # read / search
    def search(self, query_emb: List[float], top_k: int = 5) -> List[Tuple[str, float, dict]]:
        """Return list of (id, similarity, metadata) sorted desc by cosine."""
        rows = self._conn.execute("SELECT id, embedding, metadata FROM vectors").fetchall()
        scored: list[Tuple[str, float, dict]] = []
        for rid, emb_json, meta_json in rows:
            emb = json.loads(emb_json)
            sim = cosine_similarity(query_emb, emb)
            meta = json.loads(meta_json) if meta_json else {}
            scored.append((rid, sim, meta))
        scored.sort(key=lambda t: t[1], reverse=True)
        return scored[:top_k]

    def get(self, id: str) -> Optional[Tuple[List[float], dict]]:
        row = self._conn.execute(
            "SELECT embedding, metadata FROM vectors WHERE id=?", (id,)
        ).fetchone()
        if row is None:
            return None
        return json.loads(row[0]), json.loads(row[1]) if row[1] else {}

    def delete(self, id: str):
        with self._lock:
            self._conn.execute("DELETE FROM vectors WHERE id=?", (id,))
            self._conn.commit()

    def count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]
