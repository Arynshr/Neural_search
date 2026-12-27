"""Native BM25s index for the local app; never loads legacy pickle files."""
from pathlib import Path
import bm25s


class AppBM25:
    def __init__(self, index, ids):
        self.index = index
        self.ids = ids

    @classmethod
    def build(cls, chunks: dict, path: Path):
        ids = sorted(chunks)
        index = bm25s.BM25()
        index.index(bm25s.tokenize([chunks[c]["text"] for c in ids], stopwords="en", show_progress=False))
        path.mkdir(parents=True, exist_ok=True)
        index.save(path, allow_pickle=False, show_progress=False)
        return cls(index, ids)

    @classmethod
    def load(cls, path: Path, ids: list[str]):
        return cls(bm25s.BM25.load(path, allow_pickle=False), ids)

    def search(self, query: str, k: int = 50):
        if not self.ids:
            return []
        tokens = bm25s.tokenize([query], stopwords="en", show_progress=False)
        rows, scores = self.index.retrieve(tokens, k=min(k, len(self.ids)), show_progress=False)
        return [{"chunk_id": self.ids[int(i)], "rank": rank}
                for rank, (i, score) in enumerate(zip(rows[0], scores[0]), 1)
                if score > 0]
