# Hybrid Search Service Implementation Plan

> **Status: deferred proposal.** Build the local user-facing application in `docs/superpowers/plans/2026-12-15-local-search-app.md` first. Rebase this benchmark plan on the implemented app retrieval path before execution; its service and UI tasks duplicate work now owned by the application plan. No dataset download is authorized by either plan.

> **For agentic workers:** Implement one task at a time with tests and a review gate. Do not commit, download datasets, or deploy unless the user separately requests those actions.

**Goal:** Deliver a reproducible BM25 versus hybrid document-search comparison and a secure local search interface whose claims match the evidence.

**Architecture:** One retrieval core serves both FastAPI and an offline evaluation runner. Frozen corpus manifests tie source text, indexes, labels, configuration, and results together. Built Astro pages are served by FastAPI on the same local origin.

**Tech Stack:** Python 3.11+, FastAPI, BM25s, sentence-transformers, Qdrant local, Astro 4/Tailwind 3; use the versions resolved by `uv.lock` and `frontend/package-lock.json`.

**Spec:** `docs/superpowers/specs/2026-12-15-hybrid-search-validation.md`.

## Global constraints

- Primary test: BM25 versus BM25+dense RRF, document find-at-3, paired; dense and rerank exploratory.
- No dataset download without separate explicit user approval and acceptance. Offline fixtures must cover development and tests.
- No synthesis, web, expansion, reranking, or live corpus mutation in the primary comparison.
- No claim beyond the measured benchmark; no paper citation before the paper is supplied and reconciled.
- Preserve unrelated user changes, including the existing untracked root package files and modified `.gitignore`.

## Review focus

- Missing or changed labeled IDs: fail before scoring; Task 1 test.
- Duplicate IDs with different text or divergent BM25/Qdrant IDs: reject activation; Task 3 test.
- Retrieval exception on one arm: abort paired run, never change denominator; Task 2 test.
- Dataset adapter import/setup: must perform no download; Task 2 test.
- Host spoofing or missing UI token: reject API request; Task 4 test.

## Tasks

### 1. Repair metrics and audit old results

**Files:** `src/neural_search/evaluation/metrics.py`, `tests/test_metrics.py`, `scripts/run_eval.py`, new `src/neural_search/evaluation/provenance.py`, new `tests/test_provenance.py`.

**Interfaces:** `validate_snapshot(snapshot_path, relevance_path) -> SnapshotAudit` returns counts and missing IDs or raises a typed validation error; the runner records its audit and aborts on invalid labels.

- [ ] Add a multi-relevant nDCG test: one relevant hit at rank 1 when two relevant IDs exist must score below 1; an empty relevant set scores 0.
- [ ] Run the targeted test and confirm the current implementation fails the first assertion.
- [ ] Correct ideal DCG using all known relevant IDs up to `k`; add graded qrel scoring only if required by a secondary metric.
- [ ] Add fixture tests for missing label IDs and conflicting duplicate chunk IDs; implement the snapshot audit and hard-fail runner guard.
- [ ] Run targeted tests; write a read-only phase 3–5 audit listing ID overlap, collection/snapshot mismatch, and remaining uncertainty. Keep historical results unchanged.

### 2. Build an offline, pre-registered paired benchmark

**Files:** new `src/neural_search/evaluation/benchmark.py`, new `src/neural_search/evaluation/nfcorpus_adapter.py`, new `tests/test_benchmark.py`, new `tests/test_nfcorpus_adapter.py`, new `scripts/run_paired_benchmark.py`.

**Interfaces:** the adapter reads an explicit local BEIR directory and returns documents, queries, and qrels; it never fetches data. The benchmark accepts two callables `(query, candidate_k) -> ranked document IDs` and emits per-query binary results plus paired effect and interval.

- [ ] Write fixture tests for qrel grades 2/3 as relevant, three distinct returned documents, identical query denominators, exception-aborts, and an adapter that fails clearly when files are absent without network access.
- [ ] Run the tests to confirm failure; implement the smallest adapter and paired scorer using the spec's 20,000-resample bootstrap and fixed seed.
- [ ] Add deterministic statistic tests for all-tie, hybrid-win, and hybrid-loss pairs, including the decision rule: observed effect at least 0.10 and lower 95% bound above zero.
- [ ] Record a preregistration JSON with the spec's exact arms, metric, corpus split, parameters, threshold, and kill condition before any real test data is obtained. Use fixtures to test its schema and immutable hash.
- [ ] Run targeted tests. Document the dataset's size, label origin, and licensing check; stop before any download command and request separate approval for acquisition.

### 3. Make indexing and serving reproducible

**Files:** `src/neural_search/ingestion/pipeline.py`, `src/neural_search/retrieval/hybrid.py`, `src/neural_search/api/routes.py`, new `src/neural_search/collections/manifest.py`, relevant ingestion/integration tests.

**Interfaces:** a full rebuild creates a candidate manifest with source/document/chunk hashes and exact index ID sets; activation succeeds only when both retrievers match that manifest. `/search` uses the active manifest and returns document identity, top evidence passage, and source location. Persist BM25 through the installed BM25s native `save`/`load` API with `allow_pickle=False`.

- [ ] Add tests for one shared corpus across BM25 and dense, same filename with changed content, repeated ingestion, index mismatch rejecting activation, and refusal to load legacy pickle files.
- [ ] Run failing tests; implement candidate-build verification and a single active version pointer. Write the BM25 native index to a versioned directory and Qdrant vectors to a versioned collection; activate together only after verification. Freeze writes during benchmark execution.
- [ ] Separate `candidate_k=50` from returned document count, RRF `k=60`; collapse duplicate passages to distinct documents after fusion. Keep BM25 and hybrid output contracts comparable.
- [ ] Run retrieval and API integration tests, then an offline fixture benchmark. Do not tune using the NFCorpus test split.

### 4. Secure and rewrite the local interface

**Files:** `src/neural_search/api/main.py`, `src/neural_search/api/routes.py`, `frontend/src/pages/index.astro`, new `frontend/src/pages/search.astro`, new frontend search component(s), `run.sh`, API/UI tests.

**Interfaces:** FastAPI serves the built Astro site and same-origin `/search` API. The browser includes the per-run UI token in an API header; a Host allowlist rejects other hosts. Default local mode exposes read-only search, and synthesis does not require Groq configuration at startup.

- [ ] Add API tests for accepted loopback Hosts, rejected Host, missing/wrong token, no CORS headers, safe errors, and no Groq key needed for read-only search.
- [ ] Run failing tests; add Host/token checks and static serving. Keep token out of URLs, logs, source maps, and repository files; set no-store for HTML/API and restrictive CSP/security headers. Expose collection mutation through the operator CLI, not the default local HTTP app; document the compatibility change before enabling it.
- [ ] Build the Astro search page using the landing visual language: descriptive query, evidence passage and source, loading/error/empty states, and rank-only BM25 comparison. Remove benchmark marketing claims until a valid report exists.
- [ ] Run API tests and `npm run build` in `frontend`; manually check keyboard use, source links, narrow viewport, and unavailable API. Update `run.sh` and README for one local origin.

### 5. Approved benchmark run and evidence report

**Files:** new versioned artifact under `evaluation/results/`, frontend metrics copy only if the claim gate passes.

- [ ] After explicit user acceptance, acquire only the approved dataset artifact and verify its published checksum and license conditions before parsing.
- [ ] Build and freeze indexes; verify every qrel document ID and both index ID sets against the manifest. Abort on any mismatch or skipped query.
- [ ] Run the preregistered two-arm test once; save the manifest, per-query results, paired confidence interval, discordant counts, and cold/warm p50/p95 latency with fixed hardware details.
- [ ] Run dense-only and reranker variants as separately labeled exploratory analyses; report reranker cost independently.
- [ ] Apply the preregistered gate without changing it. Publish a narrow NFCorpus result or an explicit null/harm finding; leave intended-user and paper claims blocked pending their evidence.

## Gates and assumptions

**Execution gate: deferred** until the application is built and this proposal is revised against its retrieval path. **Benchmark acquisition gate: STOP** before explicit approval. **Claim gate: STOP** until a valid paired result meets a preregistered rule. The user-supplied paper and recruitable representative users remain unavailable; neither is assumed. Confidence is high that current results cannot support the claim (source inspection and ID audit), medium that the proposed architecture is viable (not yet built or benchmarked).
