# Local Search Application Implementation Plan

> **For agentic workers:** Implement one task at a time with tests and a review gate. Do not commit, deploy, or download a dataset unless separately requested and approved.

**Goal:** Replace Streamlit's main workflow with a usable local Astro application for PDF/DOCX upload, source-grounded search, and BM25/hybrid rank comparison.

**Architecture:** A separate FastAPI entry point serves built Astro pages and only dedicated `/app/*` routes on one loopback origin; the existing developer API remains on its current entry point. An upload job builds a complete candidate BM25/Qdrant index version and activates it after parity checks; searches continue on the previous version while indexing. The UI uses one local library and shows source passages and original documents.

**Tech Stack:** Existing Python 3.11+, FastAPI, BM25s 0.3.9, Qdrant local, sentence-transformers, Astro 4, Tailwind 3. Use versions from `uv.lock` and `frontend/package-lock.json`.

**Spec:** `docs/superpowers/specs/2026-12-15-local-search-app.md`.

## Global constraints

- Local single user, PDF/DOCX upload and search. No dataset acquisition in this phase.
- Keep existing developer API contracts unchanged in their current entry point; use a separate app entry point with only `/app/*` routes for the application.
- App search is local BM25+dense document-level RRF and BM25 comparison on the same active index. It never calls Groq or Tavily. Advanced retrievers remain offline candidates until independently judged ablations justify a configuration change.
- Do not show old benchmark scores or claims. Do not present BM25 and RRF raw scores as comparable.
- Preserve user changes and existing `base` documents; first-run onboarding cannot depend on them.

## Review focus

- PDF/DOCX with no extractable text → safe failure and no index activation; Task 2.
- Same filename replacement with fewer chunks → no stale BM25/Qdrant hits; Task 2.
- Index build fails after staging bytes → previous search version still works; Task 2.
- Browser opens a document ID outside the active library or containing traversal → `404`; Task 3.
- App restart during indexing → last active version remains readable; Task 2.
- One document has many matching passages → it occupies one document rank per arm and does not crowd out other documents; Task 1.

## Tasks

### 1. Lock the app search contract without a Groq startup dependency

**Files:** new `src/neural_search/api/app_main.py`, new `src/neural_search/api/app_schemas.py`, new `src/neural_search/api/app_routes.py`, new `src/neural_search/collections/app_index.py`, new `tests/test_app_search.py`.

**Interfaces:** `POST /app/search` accepts `{query}` and returns `{index_version, hybrid: Result[], bm25: Result[]}`. Each result contains `document_id`, `display_name`, `rank`, `passage`, `location_kind`, `location_number`, and `source_url`. Define `ActiveIndex` in `app_index.py` with immutable `version_id`, `sparse`, `dense`, and document metadata, plus `get_active_index(request) -> ActiveIndex | None` as an overridable FastAPI dependency. Task 2 supplies the real library behind that dependency.

- [ ] Write API tests for the separate app entry point starting without a Groq key; one query producing both ranked lists from the same index version; distinct documents despite multiple top passages from one file; a real indexed evidence passage for each document; blank query rejection; retriever failure returning an error rather than one-sided comparison.
- [ ] Run them to confirm the expected failures.
- [ ] Implement the dedicated local-only comparison path with `candidate_k=50` passages per arm, per-arm document collapse, document-level RRF (`k=60`, equal weights), passage-level RRF within a fused document for evidence selection, and five distinct document results per method. Use stable chunk-ID tie breaks. Keep the retrieval core callable by the later offline evaluator with the same active snapshot and named configuration. Do not call web/expansion/reranker/synthesis or import the developer API's Groq synthesizer in `app_main.py`.
- [ ] Run targeted tests and the existing search API tests; preserve the old request/response schema and entry point.

### 2. Implement reliable upload and index activation

**Files:** new `src/neural_search/collections/app_library.py`, new `src/neural_search/collections/index_versions.py`, new `src/neural_search/retrieval/app_bm25.py`, `src/neural_search/ingestion/parser.py`, `src/neural_search/ingestion/chunker.py`, `src/neural_search/retrieval/dense.py`, `src/neural_search/api/app_routes.py`, new `tests/test_app_library.py`.

**Interfaces:** `AppLibrary.active() -> ActiveIndex | None` returns the one version used for an entire search request and satisfies Task 1's `get_active_index` dependency. `POST /app/documents` returns `202 {job_id}`; `GET /app/jobs/{id}` returns job state; `PUT` and `DELETE /app/documents/{id}` create replacement/removal jobs; `GET /app/state` lists active files and readiness. New documents have server IDs and display names; no user filename is used as a path.

- [ ] Write tests for bounded upload, format validation, duplicate-name rejection, explicit replace, removal, empty/encrypted file failure, and interrupted job recovery.
- [ ] Run failing tests; implement streamed staging and one in-process indexing worker that reports queued/indexing/ready/failed without logging user content.
- [ ] Write parity and rollback tests: same source set and chunk IDs in both indexes; shorter replacement leaves no stale hit; failure before pointer switch preserves old search; restart reopens the last active version.
- [ ] Implement versioned candidate builds: deduplicated snapshot, BM25s native `save`/`load` with `allow_pickle=False`, Qdrant version collection, hash manifest, atomic active pointer. Tokenize index and query with BM25s English stopwords; do not import the legacy sparse module or deserialize its pickle files in this path.
- [ ] Run ingestion and integration tests with tiny generated files. Record measured upload time for the fixture and existing local corpus; use no external dataset.

### 3. Add same-origin service and source delivery

**Files:** `src/neural_search/api/app_main.py`, `src/neural_search/api/app_routes.py`, `run.sh`, new `tests/test_app_security.py`.

**Interfaces:** FastAPI serves `frontend/dist/` at `/` and `/search`; `GET /app/session` establishes a local session; `GET /app/documents/{id}/source` streams an active document. App POST/PUT/DELETE require session cookie plus CSRF header. Bind launcher to `127.0.0.1`.

- [ ] Write tests for accepted/rejected Host, no CORS, missing/invalid CSRF, source ID containment, no-store and security headers, and no model/dataset auto-download at app startup.
- [ ] Run expected failures; implement the single-origin static server, session/CSRF checks, and safe file streaming by server ID. Assert the app route table contains no legacy mutation, debug, or web-search routes.
- [ ] Update `./run.sh app` to build the frontend then start `neural_search.api.app_main:app`; make `start` and `ui` open the same app. Enforce offline model loading at app startup and return a clear setup error if weights are unavailable. Run shell syntax check and API tests.

### 4. Migrate the user workflow into Astro

**Files:** `frontend/src/pages/index.astro`, new `frontend/src/pages/search.astro`, focused `frontend/src/components/` and `frontend/src/styles/global.css`, `frontend/README.md`, root `README.md`.

**Interfaces:** one search page with empty-library upload, file list/status, query form, result/source detail, and optional rank-only comparison. All network calls use relative `/app/*` paths and session/CSRF setup.

- [ ] Define the page's palette, type scale, desktop/mobile layout, and empty/loading/failure states from the spec; review copy against the actual user task.
- [ ] Build the upload/search/source flow with accessible controls and text-only rendering of document content. Give indexing jobs visible progress and a retry path after interruption.
- [ ] Rewrite landing copy and CTA around finding passages; remove the unsupported metrics table and fabricated terminal timings.
- [ ] Run `npm run build`; manually verify keyboard flow, mobile width, source opening, failure and empty states, and reduced motion in a browser. Replace Streamlit in run instructions; remove `src/ui` and the Streamlit dependency only after the Astro workflow passes.

### 5. End-to-end release gate

**Files:** tests and docs touched above; no benchmark result files.

- [ ] On a clean temporary library, upload a generated PDF and DOCX, wait for ready, search each, compare ranks, open source, replace one with shorter content, remove one, and restart.
- [ ] Inject parse and index failures and confirm the previous active version remains searchable; verify no stale chunk remains after replacement.
- [ ] Run relevant unit/integration tests, frontend build, and final diff review. Record PASS/FAIL/NOT RUN for each gate and measured local upload/search latency without turning it into a performance claim.
- [ ] Keep the external dataset benchmark and paper reconciliation as the next phase. Rebase the deferred benchmark proposal on the completed app retrieval path after this application gate; dataset download still requires separate explicit approval.

## Gates and assumptions

**Planning gate: GO** for a local single-user upload/search app with a frozen BM25s and two-arm hybrid comparison, based on user-confirmed scope and source inspection. **Retrieval-upgrade gate: REVISE** for reranking, model replacement, learned sparse, or late interaction until judged queries and an explicit local latency/resource budget support an ablation. **Build gate: pending tests and end-to-end use. Performance-claim gate: STOP** until the separate benchmark is valid. The highest unresolved implementation risk is versioned-index rebuild latency [C, unmeasured]; the background job and previous-version serving preserve usability while it is measured. This plan does not authorize a dataset download or public deployment.
