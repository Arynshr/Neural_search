"""Frozen local comparison over one active library snapshot."""
from dataclasses import dataclass
from fastapi import Request


@dataclass(frozen=True)
class ActiveIndex:
    version_id: str
    sparse: object
    dense: object
    documents: dict
    chunks: dict


def get_active_index(request: Request) -> ActiveIndex | None:
    return request.app.state.library.active()


def _ranked_documents(hits, chunks):
    ranks = {}
    passage_ranks = {}
    for rank, hit in enumerate(hits, 1):
        chunk_id = hit["chunk_id"]
        if chunk_id not in chunks:
            raise ValueError("Retriever returned a chunk outside the active snapshot")
        doc_id = chunks[chunk_id]["document_id"]
        ranks.setdefault(doc_id, len(ranks) + 1)
        passage_ranks.setdefault(doc_id, {})[chunk_id] = rank
    return ranks, passage_ranks


def search_snapshot(snapshot: ActiveIndex | None, query: str, config: str = "bm25_dense_rrf") -> dict:
    if not query.strip():
        raise ValueError("Query must not be blank")
    if snapshot is None:
        return {"index_version": None, "hybrid": [], "bm25": []}
    if config != "bm25_dense_rrf":
        raise ValueError("Unknown search configuration")
    sparse_hits = snapshot.sparse.search(query, k=50)
    dense_hits = snapshot.dense.search(query, k=50)
    sr, sp = _ranked_documents(sparse_hits, snapshot.chunks)
    dr, dp = _ranked_documents(dense_hits, snapshot.chunks)

    def result(doc_id, rank, chunk_id):
        document = snapshot.documents[doc_id]
        chunk = snapshot.chunks[chunk_id]
        return {"document_id": doc_id, "display_name": document["name"], "rank": rank,
                "passage": chunk["text"], "location_kind": chunk["location_kind"],
                "location_number": chunk["location_number"],
                "source_url": f"/app/documents/{doc_id}/source"}

    bm25 = []
    for doc_id in list(sr)[:5]:
        chunk_id = min(sp[doc_id], key=lambda cid: (sp[doc_id][cid], cid))
        bm25.append(result(doc_id, len(bm25) + 1, chunk_id))

    fused = sorted(set(sr) | set(dr), key=lambda d: (
        -(1 / (60 + sr[d]) if d in sr else 0) - (1 / (60 + dr[d]) if d in dr else 0), d))
    hybrid = []
    for doc_id in fused[:5]:
        candidates = set(sp.get(doc_id, {})) | set(dp.get(doc_id, {}))
        chunk_id = min(candidates, key=lambda cid: (
            -(1 / (60 + sp[doc_id][cid]) if cid in sp.get(doc_id, {}) else 0)
            - (1 / (60 + dp[doc_id][cid]) if cid in dp.get(doc_id, {}) else 0), cid))
        hybrid.append(result(doc_id, len(hybrid) + 1, chunk_id))
    return {"index_version": snapshot.version_id, "hybrid": hybrid, "bm25": bm25}
