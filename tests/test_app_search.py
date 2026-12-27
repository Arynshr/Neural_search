from fastapi.testclient import TestClient

from neural_search.api.app_main import app
from neural_search.collections.app_index import ActiveIndex, search_snapshot


class Retriever:
    def __init__(self, ids):
        self.ids = ids

    def search(self, query, k=50):
        return [{"chunk_id": chunk, "rank": rank} for rank, chunk in enumerate(self.ids, 1)]


def snapshot():
    chunks = {
        "a1": {"document_id": "a", "text": "First alpha passage", "location_kind": "page", "location_number": 1},
        "a2": {"document_id": "a", "text": "Second alpha passage", "location_kind": "page", "location_number": 2},
        "b1": {"document_id": "b", "text": "Beta evidence", "location_kind": "section", "location_number": 1},
    }
    docs = {"a": {"name": "a.pdf"}, "b": {"name": "b.docx"}}
    return ActiveIndex("v1", Retriever(["a1", "a2", "b1"]), Retriever(["b1", "a1", "a2"]), docs, chunks)


def test_comparison_collapses_documents_and_uses_indexed_evidence():
    result = search_snapshot(snapshot(), "alpha")
    assert result["index_version"] == "v1"
    assert [x["document_id"] for x in result["bm25"]] == ["a", "b"]
    assert [x["document_id"] for x in result["hybrid"]] == ["a", "b"]
    assert result["hybrid"][0]["passage"] in {"First alpha passage", "Second alpha passage"}
    assert result["hybrid"][1]["source_url"] == "/app/documents/b/source"
    assert "score" not in result["hybrid"][0]


def test_blank_search_rejected_without_groq_key():
    with TestClient(app) as client:
        assert client.post("/app/search", json={"query": "  "}).status_code == 422
