"""Single-user versioned document library."""
import hashlib
import json
import os
import threading
import uuid
import zipfile
from pathlib import Path

import fitz
from docx import Document
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from neural_search.collections.app_index import ActiveIndex
from neural_search.config import settings
from neural_search.retrieval.app_bm25 import AppBM25

MAX_FILE = 25 * 1024 * 1024
MAX_LIBRARY = 250 * 1024 * 1024
MAX_ZIP = 100 * 1024 * 1024


class AppDense:
    def __init__(self, client, model, collection):
        self.client, self.model, self.collection = client, model, collection

    def search(self, query, k=50):
        vector = self.model.encode(query, normalize_embeddings=True).tolist()
        points = self.client.query_points(collection_name=self.collection, query=vector, limit=k, with_payload=True).points
        return [{"chunk_id": point.payload["chunk_id"], "rank": i} for i, point in enumerate(points, 1)]


class AppLibrary:
    def __init__(self, root: Path, model=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "sources").mkdir(exist_ok=True)
        (self.root / "versions").mkdir(exist_ok=True)
        for staged in self.root.glob("stage_*"):
            staged.unlink(missing_ok=True)
        self._lock = threading.Lock()
        self.jobs = {}
        self._model = model
        self._client = None
        self._active = None
        self._load_active()

    def model(self):
        if self._model is None:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            self._model = SentenceTransformer(settings.embedding_model, local_files_only=True)
        return self._model

    def client(self):
        if self._client is None:
            self._client = QdrantClient(path=str(self.root / "qdrant"))
        return self._client

    def active(self):
        with self._lock:
            return self._active

    def _load_active(self):
        pointer = self.root / "active.json"
        if not pointer.exists():
            return
        version = json.loads(pointer.read_text())["version"]
        manifest = json.loads((self.root / "versions" / version / "manifest.json").read_text())
        chunks = manifest["chunks"]
        if manifest["model"] != settings.embedding_model or manifest["tokenizer"] != "bm25s:en":
            raise RuntimeError("Active index configuration differs from the configured model or tokenizer")
        if manifest["bm25_count"] != len(chunks) or manifest["dense_count"] != len(chunks):
            raise RuntimeError("Active index manifest has inconsistent counts")
        for document in manifest["documents"].values():
            source = self.root / "sources" / document["source"]
            if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != document["sha256"]:
                raise RuntimeError("An active source file is missing or changed")
        if chunks:
            sparse = AppBM25.load(self.root / "versions" / version / "bm25", sorted(chunks))
            if self.client().get_collection(version).points_count != len(chunks):
                raise RuntimeError("Active dense index count differs from snapshot")
            dense = AppDense(self.client(), self.model(), version)
        else:
            sparse = dense = EmptyRetriever()
        self._active = ActiveIndex(version, sparse, dense, manifest["documents"], chunks)

    def state(self):
        snapshot = self.active()
        try:
            self.model()
            model_status = "ready"
        except Exception:
            model_status = "missing"
        return {"index_version": snapshot.version_id if snapshot else None,
                "model_status": model_status,
                "files": [{"id": id, "name": doc["name"], "type": doc["type"]}
                          for id, doc in (snapshot.documents if snapshot else {}).items()]}

    def _validate(self, path, name):
        ext = Path(name).suffix.lower()
        if ext not in (".pdf", ".docx"):
            raise ValueError("Choose a PDF or DOCX file")
        size = path.stat().st_size
        if not size or size > MAX_FILE:
            raise ValueError("File must be between 1 byte and 25 MiB")
        if ext == ".pdf":
            with fitz.open(path) as pdf:
                if pdf.is_encrypted:
                    raise ValueError("Remove the PDF password and try again")
                pages = [("page", i, page.get_text().strip()) for i, page in enumerate(pdf, 1)]
        else:
            if not zipfile.is_zipfile(path):
                raise ValueError("DOCX structure is invalid")
            with zipfile.ZipFile(path) as archive:
                if sum(item.file_size for item in archive.infolist()) > MAX_ZIP:
                    raise ValueError("DOCX contents exceed 100 MiB")
            doc = Document(path)
            pages, lines, section = [], [], 1
            for para in doc.paragraphs:
                value = para.text.strip()
                if value and para.style.name.startswith("Heading") and lines:
                    pages.append(("section", section, "\n".join(lines)))
                    section += 1
                    lines = []
                if value:
                    lines.append(value)
            if lines:
                pages.append(("section", section, "\n".join(lines)))
        if not any(text for _, _, text in pages):
            raise ValueError("The document has no extractable text")
        return ext, pages

    def submit(self, operation, path=None, name=None, doc_id=None):
        with self._lock:
            if any(job["status"] in ("queued", "indexing") for job in self.jobs.values()):
                raise RuntimeError("job_in_progress")
            documents = dict(self._active.documents) if self._active else {}
            if operation == "add" and any(d["name"].casefold() == name.casefold() for d in documents.values()):
                raise FileExistsError("duplicate_name")
            if operation != "add" and doc_id not in documents:
                raise KeyError(doc_id)
            if path:
                size = path.stat().st_size
                total = sum(d["size"] for d in documents.values())
                if operation == "replace":
                    total -= documents[doc_id]["size"]
                if total + size > MAX_LIBRARY:
                    raise ValueError("Library exceeds 250 MiB")
            job_id = uuid.uuid4().hex
            self.jobs[job_id] = {"id": job_id, "status": "queued", "message": "Waiting to index"}
        thread = threading.Thread(target=self._run_job, args=(job_id, operation, path, name, doc_id), daemon=True)
        thread.start()
        return job_id

    def _run_job(self, job_id, operation, path, name, doc_id):
        job = self.jobs[job_id]
        job.update(status="indexing", message="Building a new library version")
        try:
            old = self.active()
            documents = dict(old.documents) if old else {}
            if operation == "remove":
                documents.pop(doc_id)
            else:
                ext, _ = self._validate(path, name)
                doc_id = doc_id or uuid.uuid4().hex
                source = self.root / "sources" / f"{doc_id}_{uuid.uuid4().hex}{ext}"
                source.write_bytes(path.read_bytes())
                documents[doc_id] = {"name": name, "type": ext[1:], "size": source.stat().st_size,
                                     "source": source.name, "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
            version = "v_" + uuid.uuid4().hex
            version_dir = self.root / "versions" / version
            version_dir.mkdir()
            chunks = {}
            for id, document in sorted(documents.items()):
                source = self.root / "sources" / document["source"]
                _, pages = self._validate(source, document["name"])
                for kind, number, text in pages:
                    # Split long sections while retaining short, meaningful passages.
                    for ordinal, start in enumerate(range(0, len(text), 512)):
                        passage = text[start:start + 512].strip()
                        if not passage:
                            continue
                        digest = hashlib.sha256(passage.encode()).hexdigest()
                        chunk_id = hashlib.sha256(f"{id}:{kind}:{number}:{ordinal}:{digest}".encode()).hexdigest()[:32]
                        chunks[chunk_id] = {"document_id": id, "text": passage, "location_kind": kind,
                                            "location_number": number, "sha256": digest}
            if chunks:
                sparse = AppBM25.build(chunks, version_dir / "bm25")
                model = self.model()
                client = self.client()
                client.create_collection(collection_name=version, vectors_config=models.VectorParams(
                    size=model.get_sentence_embedding_dimension(), distance=models.Distance.COSINE))
                ids = sorted(chunks)
                for offset in range(0, len(ids), 64):
                    batch = ids[offset:offset + 64]
                    vectors = model.encode([chunks[id]["text"] for id in batch], normalize_embeddings=True)
                    client.upsert(collection_name=version, points=[models.PointStruct(
                        id=int(hashlib.sha256(id.encode()).hexdigest()[:15], 16),
                        vector=vector.tolist(), payload={"chunk_id": id}) for id, vector in zip(batch, vectors)])
                if client.get_collection(version).points_count != len(chunks):
                    raise RuntimeError("Dense index count differs from snapshot")
                dense = AppDense(client, model, version)
            else:
                sparse = dense = EmptyRetriever()
            manifest = {"documents": documents, "chunks": chunks, "model": settings.embedding_model,
                        "tokenizer": "bm25s:en", "bm25_count": len(chunks), "dense_count": len(chunks)}
            (version_dir / "manifest.json").write_text(json.dumps(manifest))
            pointer_tmp = self.root / "active.json.tmp"
            pointer_tmp.write_text(json.dumps({"version": version}))
            os.replace(pointer_tmp, self.root / "active.json")
            with self._lock:
                self._active = ActiveIndex(version, sparse, dense, documents, chunks)
            job.update(status="ready", message="Library ready")
        except Exception as exc:
            job.update(status="failed", message=str(exc))
        finally:
            if path:
                path.unlink(missing_ok=True)


class EmptyRetriever:
    def search(self, query, k=50):
        return []
