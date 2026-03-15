
import sys, os, math, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from vector_store import cosine_similarity, VectorStore


def test_cosine_identical():
    a = [1.0, 2.0, 3.0]
    assert abs(cosine_similarity(a, a) - 1.0) < 1e-9


def test_cosine_orthogonal():
    a = [1.0, 0.0]
    b = [0.0, 1.0]
    assert abs(cosine_similarity(a, b)) < 1e-9


def test_cosine_opposite():
    a = [1.0, 0.0]
    b = [-1.0, 0.0]
    assert abs(cosine_similarity(a, b) - (-1.0)) < 1e-9


def test_cosine_known():
    a = [1.0, 2.0, 3.0]
    b = [4.0, 5.0, 6.0]
    dot = 1*4 + 2*5 + 3*6
    na = math.sqrt(1+4+9)
    nb = math.sqrt(16+25+36)
    expected = dot / (na * nb)
    assert abs(cosine_similarity(a, b) - expected) < 1e-9


def test_vectorstore_crud():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    vs = VectorStore(db_path=db_path)
    vs.upsert("doc1", [1.0, 0.0, 0.0], {"label": "x-axis"})
    vs.upsert("doc2", [0.0, 1.0, 0.0], {"label": "y-axis"})
    assert vs.count() == 2

    results = vs.search([1.0, 0.1, 0.0], top_k=2)
    assert results[0][0] == "doc1"  # closest to x-axis

    vs.delete("doc1")
    assert vs.count() == 1
    vs._conn.close()
    os.unlink(db_path)
