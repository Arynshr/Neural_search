"""Run directly with the project interpreter when pytest is unavailable."""
import tempfile
import time
from pathlib import Path

import fitz
import numpy as np
from docx import Document

from neural_search.collections.app_library import AppLibrary
from neural_search.collections.app_index import search_snapshot


class TinyModel:
    def get_sentence_embedding_dimension(self):
        return 2

    def encode(self, texts, normalize_embeddings=True):
        if isinstance(texts, str):
            texts = [texts]
            return self.encode(texts)[0]
        return np.asarray([[1.0, 0.0] if "alpha" in text.lower() else [0.0, 1.0] for text in texts])


def wait(library, job):
    for _ in range(100):
        status = library.jobs[job]["status"]
        if status in ("ready", "failed"):
            return status
        time.sleep(.05)
    raise AssertionError("job did not finish")


def test_versioned_library_replaces_without_stale_chunks_and_recovers():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        pdf_path = root / "one.pdf"
        with fitz.open() as pdf:
            page = pdf.new_page()
            page.insert_text((72, 72), "alpha first passage")
            page.insert_text((72, 100), "alpha second passage")
            pdf.save(pdf_path)
        docx_path = root / "two.docx"
        doc = Document(); doc.add_paragraph("beta document evidence"); doc.save(docx_path)
        library = AppLibrary(root / "library", model=TinyModel())
        assert wait(library, library.submit("add", pdf_path, "one.pdf")) == "ready"
        first = library.active()
        assert search_snapshot(first, "alpha")["hybrid"]
        assert wait(library, library.submit("add", docx_path, "two.docx")) == "ready"
        assert any(r["display_name"] == "two.docx" for r in search_snapshot(library.active(), "beta")["hybrid"])
        doc_id = next(id for id, d in library.active().documents.items() if d["name"] == "one.pdf")
        invalid = root / "bad.pdf"; invalid.write_bytes(b"not a pdf")
        assert wait(library, library.submit("replace", invalid, "bad.pdf", doc_id)) == "failed"
        assert library.active().version_id != first.version_id
        assert doc_id in library.active().documents
        replacement = root / "replacement.pdf"
        with fitz.open() as pdf:
            page = pdf.new_page(); page.insert_text((72, 72), "gamma replacement")
            pdf.save(replacement)
        assert wait(library, library.submit("replace", replacement, "one.pdf", doc_id)) == "ready"
        assert all("alpha" not in c["text"] for c in library.active().chunks.values())
        library.client().close()
        restarted = AppLibrary(root / "library", model=TinyModel())
        assert restarted.active().version_id == library.active().version_id
        assert all("alpha" not in c["text"] for c in restarted.active().chunks.values())
        removed_id = next(id for id, d in restarted.active().documents.items() if d["name"] == "two.docx")
        assert wait(restarted, restarted.submit("remove", doc_id=removed_id)) == "ready"
        assert removed_id not in restarted.active().documents
        assert all(c["document_id"] != removed_id for c in restarted.active().chunks.values())
