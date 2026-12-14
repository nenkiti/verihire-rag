# 01 — Software Requirements Specification (SRS) & Product Requirements

> **Navigation:** [Docs Index](README.md) · Next: [02 — System Architecture & Data Flow](02-system-architecture.md)

---

## 1. Purpose & Problem Statement

### 1.1 Product Vision
**VeriHire RAG** (`v1.0.0`) is an AI-powered Resume & Job Description (JD) Gap-Analysis and Retrieval Evaluation platform designed to run sustainably on **$0/month free-tier cloud infrastructure**. It replaces opaque, hallucination-prone "chat with your PDF" workflows with a verifiable, evidence-backed RAG pipeline where every claim is auditable down to the exact source chunk and retrieval score.

### 1.2 Why Naive RAG Fails on Recruiting Documents
Standard fixed-window dense-only RAG pipelines exhibit three systematic failure modes on resumes and job descriptions:

1. **Semantic Boundary Fragmentation:** Fixed character windows (e.g., 500 characters) split `Experience` bullet lists mid-entry and separate `Skills` headings from their framework lists. In addition, naive header splitting can isolate a 2-line candidate name/contact header into its own chunk (`R-01`), allowing candidate-name queries to dominate lexical scoring and push real `Skills` chunks out of `top_k` (empirically dropping Context Recall to `0.64` prior to preamble merging).
2. **Exact-Term Blindness on Technical Stacks:** Dense semantic embeddings frequently compress or blur short, high-signal technical tokens (`pgvector`, `BM25`, `dbt`, `C++`, `Next.js`, `CI/CD`, `LCP 1.6s`), causing missed recall on targeted recruiter screening questions.
3. **Unverifiable Claims & Skill Hallucination:** Without strict inline citation enforcement and deterministic verification, LLMs infer adjacent skills a candidate *might* possess (for example, assuming a frontend developer using Vercel also operates Kubernetes clusters) rather than explicitly abstaining.

### 1.3 Engineering Solution Summary
VeriHire RAG addresses all three failure modes through four integrated capabilities:
- **Hybrid Section-Aware Chunking** (`backend/app/services/ingestion/chunker.py`) with canonical heading detection, short header-preamble merging, recursive boundary splitting, and canonical skill extraction.
- **Hybrid Search with Reciprocal Rank Fusion** (`backend/app/services/rag/retriever.py`) fusing PostgreSQL `pgvector` HNSW cosine similarity, PostgreSQL Full-Text Search (`ts_rank_cd`), `BM25Okapi`, and metadata-aware section-intent boosting.
- **Deterministic Inline `[Chunk ID]` Citation Verification** (`backend/app/services/rag/analyzer.py`) paired with clickable citation badges and a verbatim source drawer (`frontend/src/components/CitationDrawer.tsx`).
- **Automated 15-Case Evaluation Harness** (`backend/app/evals/`) with 4 adversarial missing-skill hallucination traps persisted to Neon Postgres (`rag_eval_runs`) and enforced in GitHub Actions CI.

---

## 2. Target Personas & Business Value

| Persona | Primary Goals | Key Workflows in VeriHire RAG | Primary UI Surface |
| :--- | :--- | :--- | :--- |
| **Technical Recruiter** | Rapidly screen candidate fit, verify hard-skill claims without manually re-reading multi-page resumes, and avoid false positives | Launch 1-Click Demo Scenarios or upload PDF/TXT/MD resumes & JDs; review overall Match Score, Verified Matches, Identified Gaps, and click `[R-xx]`/`[JD-xx]` badges to audit verbatim source text | Tab 1: **Analyzer Workspace** (`AnalyzerWorkspace.tsx` + `CitationDrawer.tsx`) |
| **Hiring Manager** | Prepare targeted technical interview probes grounded in real resume gaps and verify candidate metrics (`LCP 1.6s`, `P95 85ms`, `60M daily rows`) | Run **Gap Analysis** and **Custom Q&A** prompts; inspect LLM-generated *Recommended Interview Probe Questions*; test whether the candidate truly lists niche technologies | Tab 1: **Analyzer Workspace** |
| **AI / ML Engineer** | Compare chunking and retrieval strategies empirically, debug vector/BM25 rank disagreements, and gate retriever/prompt regressions in CI | Inspect raw chunks, 768-d embedding previews, L2 norms, and BM25 keywords; test live `hybrid_rrf` vs. `dense_only` vs. `bm25_only` queries; trigger 15-case benchmarks (`deterministic` or `llm_judge`) and track historical charts | Tab 2: **Chunk & Vector Inspector** (`ChunkInspector.tsx`) & Tab 3: **Evaluation Lab** (`EvalDashboard.tsx`) |

---

## 3. Functional Requirements

Every requirement below maps directly to verified modules and endpoints in the repository.

| ID | Requirement | Specification & Acceptance Criteria | Verified Implementation |
| :--- | :--- | :--- | :--- |
| **FR-01** | **Multi-Format Document Ingestion** | Accept resumes (`doc_type="resume"`) and job descriptions (`doc_type="job_description"`) via file upload (`.pdf`, `.txt`, `.md`, `.markdown`, max `5 MB`, minimum `20` extracted characters) or direct text/Markdown paste (`title` 2–255 chars, `content` ≥ `30` chars). Strip null bytes (`\x00`), normalize line endings, and extract PDF text page-by-page via `pypdf`. | `backend/app/api/documents.py` (`POST /api/documents/upload`, `POST /api/documents/text`), `backend/app/services/ingestion/parser.py` |
| **FR-02** | **Dual-Strategy Indexing** | On every ingestion (`index_both_strategies=True`), persist chunks for **both** `hybrid_section_aware` and `fixed_500` strategies into `document_chunks` using a single batched embedding call, enabling instant A/B strategy comparison without re-uploading. | `backend/app/services/ingestion/pipeline.py` (`ingest_document`) |
| **FR-03** | **Section-Aware & Baseline Chunking** | Detect 8 canonical headings (`Summary`, `Skills`, `Experience`, `Projects`, `Education`, `Responsibilities`, `Requirements`, `Preferred`; fallback `General`). Merge short contact preambles (`< 240` chars) into opening `Summary`. Recursively split long sections (`max_chars=800`, `overlap=100`) by paragraphs → lines → sentences → hard window. Assign deterministic codes (`R-01..`, `JD-01..`). Extract lexical keywords (top 12) and canonical skills (80-skill dictionary). Provide naive `fixed_500` baseline (`window_size=500`, `overlap=50`, `section="Unsegmented"`, codes `RF-01..`, `JDF-01..`). | `backend/app/services/ingestion/chunker.py` |
| **FR-04** | **Hybrid Retrieval Engine (`pgvector` + BM25/FTS + RRF)** | Support `hybrid_rrf`, `dense_only`, and `bm25_only` retrieval modes over `768`-d `pgvector` embeddings (`1 - cosine_distance`) combined with PostgreSQL `ts_rank_cd` (`25%`) and in-memory `BM25Okapi` with exact-term overlap boost (`75%`), fused via Reciprocal Rank Fusion (`k=60`) plus section-intent metadata boosting (`+0.0045`). Expose standalone search endpoint (`top_k` 1–20, default 6). | `backend/app/services/rag/retriever.py`, `POST /api/documents/search` |
| **FR-05** | **Grounded Resume-vs-JD Gap Analysis** | Retrieve balanced evidence from both documents (`per_doc_k = max(2, top_k // 2)`, default `top_k=8` → 4 resume + 4 JD chunks), enrich `gap_analysis` retrieval queries with JD role and top 10 JD skills, compute deterministic `matched_skills`, `missing_skills`, and bounded `match_score` (`12.0`–`98.0`), synthesize structured Markdown via LLM (`temperature=0.1`), and persist to `analysis_sessions`. | `backend/app/services/rag/analyzer.py`, `POST /api/analysis/run` |
| **FR-06** | **Custom Recruiter / Candidate Q&A** | Support `mode="custom_qa"` where the user's raw question is used directly as the hybrid search query against both documents, enforcing strict abstention when queried skills are absent from the candidate's resume. | `backend/app/services/rag/analyzer.py`, `frontend/src/components/AnalyzerWorkspace.tsx` |
| **FR-07** | **Deterministic `[Chunk ID]` Citation Verification & Interactive Drawer** | Parse all bracketed tags matching `(R|JD|RF|JDF)-\d{2,3}` (including comma-grouped citations) from LLM output, compute `citation_accuracy = valid_hits / total_citations`, flag `invalid_citation_codes`, and render clickable color-coded inline badges in the UI (indigo for verified resume chunks, emerald for verified JD chunks, rose for unverified IDs) that open `CitationDrawer` displaying verbatim text and Dense/BM25/RRF scores & ranks. | `backend/app/services/rag/analyzer.py` (`compute_citation_accuracy`), `frontend/src/components/AnalyzerWorkspace.tsx`, `frontend/src/components/CitationDrawer.tsx` |
| **FR-08** | **Idempotent Demo Seeding** | Automatically seed 3 sample resumes (Maya Lin, David Okafor, Elena Rostova), 2 sample JDs (FinTech AI Labs, CloudPulse Analytics), and 2 initial evaluation benchmark runs (`fixed_500` dense baseline vs. `hybrid_section_aware` RRF) on FastAPI startup when `AUTO_SEED_DEMO=true` (deduplicated via unique `demo_key`), plus manual trigger via `POST /api/documents/seed-demo`. | `backend/app/services/demo_seeder.py`, `backend/app/main.py`, `POST /api/documents/seed-demo` |
| **FR-09** | **Recruiter 1-Click Live Demo Scenarios** | Provide 4 zero-upload interactive scenario cards in the Analyzer Workspace: (1) Strong Fit: Elena → Senior AI/RAG JD, (2) Partial Fit: David → Full-Stack & Data JD, (3) Junior Fit: Maya → Full-Stack & Data JD, and (4) Adversarial Hallucination Test: Maya → Kubernetes/Airflow (`custom_qa`). | `frontend/src/components/AnalyzerWorkspace.tsx` (`DEMO_PRESETS`) |
| **FR-10** | **Chunk & Vector Inspector + Document Management** | Allow inspecting any indexed document under either `hybrid_section_aware` or `fixed_500` strategies, viewing token counts, character offsets, BM25 lexical keywords, 768-d embedding previews (first 10 returned by API, first 6 rendered in UI) & L2 norms, running live Hybrid Search sandbox queries (`top_k=5`), and deleting non-demo user uploads (`DELETE /api/documents/{document_id}` with cascade). | `frontend/src/components/ChunkInspector.tsx`, `GET /api/documents/{document_id}`, `DELETE /api/documents/{document_id}` |
| **FR-11** | **Automated 15-Case Evaluation Lab & Dashboard** | Execute the 15-case curated golden dataset (including 4 adversarial missing-skill cases) across selectable `strategy`, `retrieval_mode`, `judge_mode` (`deterministic` or `llm_judge`), and `max_cases` (`1`–`15`; UI exposes `15` or `6`). Persist runs to `rag_eval_runs` and render Recharts Grouped Bar comparisons (`Fixed 500-char` vs. `Hybrid Section-Aware`), Historical Progression Line charts (last 10 runs), KPI cards, and per-case drilldown tables. | `backend/app/evals/evaluator.py`, `backend/app/api/evals.py`, `frontend/src/components/EvalDashboard.tsx` |
| **FR-12** | **Historical Session & Benchmark APIs + Offline CLI** | Provide read endpoints for saved analysis sessions (`GET /api/analysis/sessions`, `GET /api/analysis/sessions/{session_id}`), golden dataset (`GET /api/evals/dataset`), and evaluation runs (`GET /api/evals/runs`, `GET /api/evals/runs/{run_id}`), alongside a standalone CLI (`python -m app.evals.run_eval`) supporting both `--offline` CI mode and live Neon DB evaluation. | `backend/app/api/analysis.py`, `backend/app/api/evals.py`, `backend/app/evals/run_eval.py` |

---

## 4. Non-Functional Requirements (NFRs)

| ID | Category | Requirement & Engineering Implementation |
| :--- | :--- | :--- |
| **NFR-01** | **$0/Month Infrastructure Budget** | Entire production deployment operates with zero credit card / $0 monthly spend across **Vercel Hobby** (Next.js frontend), **Render Free Web Service** (Dockerized FastAPI backend), **Neon Serverless Postgres Free Tier** (`1 GB` storage, `100 CU-hrs/month`, `pgvector`), **Google AI Studio Gemini Free Tier** (`GEMINI_API_KEY`), and **GitHub Actions** (standard public/free runner minutes). Dual-strategy chunking stays lightweight (~50 KB per document) to stay well within Neon's 1 GB ceiling. |
| **NFR-02** | **Cold-Start Wake-Up UX Resilience** | Render Free Web Services spin down after 15 minutes of inactivity (15–35s cold start). On page load, `WakeUpBanner.tsx` immediately calls `GET /api/health` with a **45-second `AbortController` timeout** (`api.ts`), renders a live 1-second elapsed timer, auto-refreshes documents via `onReady` upon wake-up, and surfaces a manual **Retry Wake-Up** control on timeout/error. FastAPI's `lifespan` catches DB startup exceptions so `/api/health` remains bootable and reports `status="degraded"` rather than crashing the container. |
| **NFR-03** | **Gemini Free-Tier Latency & Quota Resilience** | Minimize external API calls via: (a) single-batch chunk embedding during ingestion (`embed_texts`), (b) bounded in-memory query embedding cache (`_query_embed_cache`, max 256 entries per factory instance), (c) automatic 404/deprecated model fallback chains for both chat and embeddings, (d) graceful fallback to `deterministic_embed()` if all remote embedding calls fail, (e) optional `OPENAI_API_KEY` fallback, and (f) extended frontend timeouts (`60s` default, `90s` RAG analysis, `180s` evaluation suite). |
| **NFR-04** | **Determinism & CI Repeatability** | Evaluation regression gates must run in `< 2s` at `$0` with zero network/DB flakiness. Achieved via `LLM_PROVIDER=mock`, `deterministic_embed()` (SHA-256 unigram+bigram 768-d hashing), regex-based `compute_citation_accuracy()`, deterministic lexical faithfulness/relevancy formulas, and `run_offline_evaluation()`. |
| **NFR-05** | **Neon Serverless & PgBouncer Compatibility** | Pooled Neon endpoints (`-pooler`) run PgBouncer in transaction mode, which breaks `asyncpg` prepared statements and DDL statements. `Settings.normalize_asyncpg_url()` converts `postgres://`/`postgresql://` to `postgresql+asyncpg://`, strips `sslmode`/`channel_binding`, sets `ssl="require"` for Neon hosts, and sets `statement_cache_size=0` for `-pooler` hosts. `init_db()` routes `CREATE EXTENSION` and `CREATE INDEX` over `DATABASE_URL_UNPOOLED` with `NullPool`. |
| **NFR-06** | **Security & CORS Isolation** | All secret keys (`GEMINI_API_KEY`, `OPENAI_API_KEY`, `DATABASE_URL`, `DATABASE_URL_UNPOOLED`) remain strictly server-side; the frontend bundle only consumes `NEXT_PUBLIC_API_URL`. `CORSMiddleware` restricts browser origins to `CORS_ORIGINS` plus `https://.*\.vercel\.app`. Uploads enforce a `5 MB` cap and strict extension allowlist; Docker runtime runs as non-root `appuser`. See [05 — API & Security Spec](05-api-and-security-spec.md) for full details and hardening checklist. |
| **NFR-07** | **Observability & Telemetry** | Every RAG analysis records and returns `retrieval_latency_ms`, `generation_latency_ms`, `total_tokens`, `provider`, `model`, `citation_accuracy`, `cited_chunk_codes`, and `invalid_citation_codes`. Every evaluation run records aggregate and per-case latency, token usage, and `estimated_cost_usd` (`$0.00` for Gemini/mock). |

---

## 5. Explicit Scope Boundaries & System Constraints

To keep the platform focused, deterministic, and within $0 free-tier limits, the following boundaries apply in `v1.0.0`:

1. **No User Authentication or Multi-Tenancy:** Neon Auth is explicitly disabled (`auth: false` in `neon.ts`). All uploaded documents, analysis sessions, and evaluation runs share a single workspace database.
2. **Text-Selectable PDFs Only (No OCR):** `pypdf` extracts embedded text streams only. Scanned image-only PDFs producing fewer than `20` characters are rejected with HTTP `422`.
3. **Upload Size & Format Limits:** Files are capped at `5 MB` (`MAX_UPLOAD_BYTES = 5 * 1024 * 1024`) and restricted to `.pdf`, `.txt`, `.md`, and `.markdown` (`.docx` and binary formats are rejected with HTTP `400`).
4. **Canonical Skill Matrix Dictionary Scope:** Deterministic matched/missing skill chips are extracted against an explicit `80`-skill dictionary (`CANONICAL_SKILLS` in `chunker.py`); domain skills outside this list are still analyzed in the LLM prose via hybrid retrieval, though not enumerated in the deterministic chip matrix.
5. **Single-Shot Candidate Pool Bound:** `hybrid_search()` fetches `max(top_k * 8, 60)` top cosine-similarity rows from Postgres before computing in-memory BM25Okapi scores—optimized for small-to-medium document corpora and Neon egress budgets rather than multi-million-row enterprise search.
6. **Non-Streaming Responses:** Analysis (`POST /api/analysis/run`) and evaluation (`POST /api/evals/run`) return complete JSON payloads rather than Server-Sent Events (SSE) streams so that deterministic citation verification runs before rendering.
7. **No Server-Side Keep-Alive Cron:** Render cold starts are handled client-side via `WakeUpBanner.tsx` rather than external pinging daemons.
