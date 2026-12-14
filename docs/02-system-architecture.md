# 02 — System Architecture & Data Flow

> **Navigation:** [Docs Index](README.md) · Prev: [01 — Requirements & PRD](01-requirements-and-prd.md) · Next: [03 — Tech Stack & Tooling](03-tech-stack-and-tooling.md)

---

## 1. High-Level System Architecture

VeriHire RAG uses a decoupled, stateless-API full-stack architecture hosted across four $0/month free-tier cloud platforms (**Vercel Hobby**, **Render Free Web Service**, **Neon Serverless Postgres**, and **Google AI Studio Gemini**) gated by **GitHub Actions CI**.

```mermaid
flowchart LR
    subgraph Client["Vercel Hobby Tier - Next.js 15 App Router"]
        Wake["WakeUpBanner\nGET /api/health - 45s timeout"]
        Tab1["Tab 1: AnalyzerWorkspace\n1-Click Demo, Upload, Q&A"]
        Drawer["CitationDrawer\nVerbatim Source & RRF Telemetry"]
        Tab2["Tab 2: ChunkInspector\nDual-Strategy & Search Sandbox"]
        Tab3["Tab 3: EvalDashboard\nRecharts Benchmarks & Trigger"]
        ApiClient["Typed Fetch Client\nfrontend/src/lib/api.ts"]
        Tab1 --> Drawer
        Wake --> ApiClient
        Tab1 --> ApiClient
        Tab2 --> ApiClient
        Tab3 --> ApiClient
    end

    subgraph Backend["Render Free Web Service - Python 3.12 + FastAPI"]
        Main["app/main.py\nCORS + Lifespan init_db & Seeder"]
        Routers["FastAPI Routers\nhealth, documents, analysis, evals"]
        Ingest["Ingestion Pipeline\nparser -> section/fixed chunkers"]
        Retriever["Hybrid Retriever\npgvector Cosine + FTS + BM25 RRF"]
        Analyzer["Grounded RAG Analyzer\nSkill Matrix + Citation Auditor"]
        Eval["Evaluation Harness\n15-Case Golden Dataset + Metrics"]
        Factory["AIProviderFactory\nLangChain Native + 256-Key Cache"]
        Main --> Routers
        Routers --> Ingest
        Routers --> Retriever
        Routers --> Analyzer
        Routers --> Eval
        Ingest --> Factory
        Retriever --> Factory
        Analyzer --> Retriever
        Analyzer --> Factory
        Eval --> Retriever
        Eval --> Factory
    end

    subgraph AI["AI Model Providers"]
        Gemini["Google Gemini Free Tier\nChat: gemini-3.5-flash-lite*\nEmbed: gemini-embedding-001 768-d"]
        OpenAI["Optional OpenAI Fallback\ngpt-4o-mini + text-embedding-3-small"]
        Mock["Offline Deterministic Mock\nSHA-256 Hash Embed + Synthesis"]
        Factory --> Gemini
        Factory -. "Fallback when OPENAI_API_KEY set" .-> OpenAI
        Factory -. "CI / LLM_PROVIDER=mock" .-> Mock
    end

    subgraph Data["Neon Serverless Postgres 16 + pgvector"]
        Pooler["PgBouncer Pooled Endpoint\nstatement_cache_size=0"]
        Direct["Unpooled Direct Endpoint\nNullPool DDL Migrations"]
        PG[("Neon Postgres DB\nHNSW Vector + GIN FTS\ndocuments\ndocument_chunks\nanalysis_sessions\nrag_eval_runs")]
        Pooler --> PG
        Direct --> PG
    end

    subgraph CI["GitHub Actions CI - ci-eval.yml"]
        Pytest["Backend Pytest\nLLM_PROVIDER=mock"]
        EvalGate["Offline 15-Case Eval Gate\nCite >= 0.95, Recall >= 0.80"]
        NextBuild["Next.js 15 Lint & Build\nNode 22"]
    end

    ApiClient -- "HTTPS JSON / Multipart" --> Routers
    Main -- "Startup DDL" --> Direct
    Routers -- "Async Queries" --> Pooler
    Ingest --> Pooler
    Retriever <--> Pooler
    Analyzer --> Pooler
    Eval --> Pooler
    Pytest --> EvalGate
```

> **Note on Gemini Model Resolution (`*`):** `render.yaml` and `.env.example` configure `GEMINI_MODEL=gemini-3.5-flash-lite` and `GEMINI_EMBEDDING_MODEL=models/gemini-embedding-001`. In `backend/app/core/config.py`, code-level defaults are `gemini-2.5-flash` and `text-embedding-004`, while `backend/app/core/llm.py` dynamically resolves across a fallback chain on 404/deprecated model responses.

---

## 2. Component & Layer Decomposition

| Layer | Module Path | Responsibilities |
| :--- | :--- | :--- |
| **App Shell & Routing** | `frontend/src/app/layout.tsx`, `frontend/src/app/page.tsx` | Dark-theme root layout, top navigation header, 3-tab workspace switcher (`analyzer`, `inspector`, `evals`), and document list state synced via `WakeUpBanner.onReady` |
| **Frontend API Layer** | `frontend/src/lib/api.ts`, `frontend/src/lib/types.ts` | Centralized `requestJSON<T>` wrapper with `AbortController` timeouts (`45s` health, `60s` default, `90s` analysis, `180s` evals) and strict TypeScript DTOs mirroring Pydantic v2 schemas |
| **Frontend UI Components** | `frontend/src/components/*.tsx` | `WakeUpBanner` (cold-start monitor), `AnalyzerWorkspace` (1-click presets, upload drawer, RAG controls, interactive `[Chunk ID]` renderer), `CitationDrawer` (verbatim source + RRF panel), `ChunkInspector` (dual-strategy chunk cards + live search sandbox), `EvalDashboard` (Recharts charts + run trigger + per-case table) |
| **API Gateway & Lifecycle** | `backend/app/main.py`, `backend/app/api/*.py` | FastAPI app initialization, `CORSMiddleware`, `lifespan` startup (`init_db()` + conditional `seed_demo_data()`), and 4 domain routers (`health`, `documents`, `analysis`, `evals`) |
| **Core Infrastructure** | `backend/app/core/config.py`, `database.py`, `llm.py` | Pydantic Settings v2, Neon `asyncpg` URL normalizer, pooled (`engine`) + unpooled (`NullPool`) SQLAlchemy engines, and `AIProviderFactory` (Gemini / OpenAI / Mock) |
| **Data & Contract Models** | `backend/app/models/db_models.py`, `schemas.py` | SQLAlchemy 2.0 async ORM models (`Vector(768)`, `JSONB`, `UUID`) and Pydantic v2 validation schemas |
| **Ingestion & Seeding** | `backend/app/services/ingestion/*.py`, `demo_seeder.py` | `pypdf`/UTF-8 text extraction, `hybrid_section_aware` & `fixed_500` chunkers, batched embedding persistence, and idempotent demo seeding |
| **Hybrid RAG Engine** | `backend/app/services/rag/retriever.py`, `analyzer.py` | `pgvector` cosine + Postgres FTS + `BM25Okapi` RRF (`k=60`) + section-intent boosting, deterministic skill matrix, strict `[Chunk ID]` prompt synthesis, and regex citation verification |
| **Evaluation Harness** | `backend/app/evals/golden_dataset.json`, `metrics.py`, `evaluator.py`, `run_eval.py` | 15-case benchmark suite (4 adversarial), Context P/R, Faithfulness, Relevancy, Citation Accuracy, Hallucination Resistance, LLM-as-a-Judge, DB & Offline runners, and CI regression gates |

---

## 3. End-to-End Sequence Diagrams

### 3.1 (a) Cold-Start Health Check & Wake-Up Flow

Render Free Web Services spin down after 15 minutes of inactivity. `WakeUpBanner.tsx` fires a single `GET /api/health` request on mount with a `45s` `AbortController` timeout and displays a live 1-second elapsed timer until the container boots and initializes Neon.

```mermaid
sequenceDiagram
    autonumber
    actor User as Browser / Recruiter
    participant Page as HomePage (page.tsx)
    participant Banner as WakeUpBanner.tsx
    participant API as FastAPI (Render Free)
    participant Direct as Neon Unpooled (Direct)
    participant Pooler as Neon Pooled (PgBouncer)

    User->>Page: Open VeriHire RAG Web App
    par Initial Mount Requests
        Page->>API: GET /api/documents (swallows cold-start errors)
    and Wake-Up Probe
        Page->>Banner: Mount WakeUpBanner(onReady=refreshDocuments)
        Banner->>Banner: setStatus("waking"), start 1s elapsed timer
        Banner->>API: GET /api/health (AbortController timeout = 45,000ms)
    end

    Note over API: If Render service is asleep (15-35s cold start)
    API->>Direct: lifespan init_db() - CREATE EXTENSION vector, create_all, GIN + HNSW indexes
    Direct-->>API: DDL Ready
    opt AUTO_SEED_DEMO == "true"
        API->>Pooler: seed_demo_data() - idempotent check on demo_key & rag_eval_runs
        Pooler-->>API: 3 Resumes, 2 JDs, 2 Eval Runs verified
    end

    API->>Pooler: check_db_health() - SELECT EXISTS pg_extension vector
    API->>Pooler: COUNT resumes, job_descriptions, rag_eval_runs
    Pooler-->>API: Health metrics

    alt Response within 45s
        API-->>Banner: 200 OK HealthResponse (status: "ok" or "degraded")
        Banner->>Banner: Stop timer, render API Online / Degraded telemetry strip
        Banner->>Page: Invoke onReady(health)
        Page->>API: GET /api/documents
        API->>Pooler: SELECT * FROM documents ORDER BY is_demo DESC, created_at DESC
        Pooler-->>API: Document rows
        API-->>Page: 200 OK list[DocumentSummary]
    else Timeout (>45s) or Network Error
        Banner->>Banner: setStatus("error"), display Retry Wake-Up button
        User->>Banner: Click "Retry Wake-Up"
        Banner->>API: Re-issue GET /api/health (45,000ms timeout)
    end
```

---

### 3.2 (b) Document Upload → Dual Chunking → Embedding → Neon Persistence

Every uploaded file (`POST /api/documents/upload`) or pasted text (`POST /api/documents/text`) is indexed under **both** `hybrid_section_aware` and `fixed_500` strategies in a single batched embedding call.

```mermaid
sequenceDiagram
    autonumber
    actor User as Recruiter / Engineer
    participant UI as AnalyzerWorkspace.tsx
    participant Router as documents.py
    participant Parser as parser.py
    participant Pipeline as pipeline.py & chunker.py
    participant Factory as AIProviderFactory (llm.py)
    participant Gemini as Google Gemini Embeddings
    participant Neon as Neon Pooled Postgres

    User->>UI: Submit PDF/TXT/MD file or pasted text
    alt File Upload
        UI->>Router: POST /api/documents/upload (multipart/form-data)
        Router->>Router: Validate size <= 5 MB (else HTTP 413)
        Router->>Parser: extract_text_from_bytes(filename, raw_bytes)
        Parser->>Parser: Validate ext (.pdf/.txt/.md/.markdown, else HTTP 400)
        Parser->>Parser: Extract via pypdf or UTF-8/latin-1 + normalize_extracted_text()
        Parser-->>Router: (extracted_text, file_format)
        Router->>Router: Verify len(text.strip()) >= 20 (else HTTP 422)
    else Pasted Text
        UI->>Router: POST /api/documents/text (JSON, content >= 30 chars)
    end

    Router->>Pipeline: ingest_document(..., index_both_strategies=True)
    Pipeline->>Pipeline: chunk_hybrid_section_aware() -> R-xx / JD-xx chunks
    Pipeline->>Pipeline: chunk_fixed_500() -> RF-xx / JDF-xx chunks
    Pipeline->>Pipeline: extract_skills() (80 canonical skills) + extract_lexical_keywords()

    Pipeline->>Factory: embed_texts(all_chunk_contents) [single batch]
    Factory->>Gemini: aembed_documents(texts, output_dimensionality=768)
    alt Gemini succeeds
        Gemini-->>Factory: Raw embedding vectors
        Factory->>Factory: _fit_dimensions(768) + L2 normalize
    else All Gemini models fail
        Factory->>Factory: Fallback to deterministic_embed(text, 768)
    end
    Factory-->>Pipeline: list[list[float]] (768-d unit vectors)

    Pipeline->>Neon: INSERT INTO documents (...) + flush()
    Pipeline->>Neon: Bulk INSERT INTO document_chunks (...) with Vector(768)
    Pipeline->>Neon: COMMIT + refresh(doc)
    Neon-->>Pipeline: Persisted Document ORM object
    Pipeline-->>Router: Document
    Router-->>UI: 201 Created DocumentSummary
    UI->>UI: Refresh document list & auto-select uploaded doc
```

---

### 3.3 (c) Hybrid RAG Query → RRF Fusion → LLM Generation → Deterministic Citation Verification

```mermaid
sequenceDiagram
    autonumber
    actor User as Recruiter / Hiring Manager
    participant UI as AnalyzerWorkspace.tsx
    participant Router as analysis.py
    participant Analyzer as analyzer.py
    participant Retriever as retriever.py
    participant Neon as Neon Pooled Postgres
    participant Factory as AIProviderFactory (llm.py)
    participant Gemini as Google Gemini Chat

    User->>UI: Click 1-Click Preset or "Run Grounded RAG"
    UI->>Router: POST /api/analysis/run (90s timeout)
    Router->>Analyzer: run_rag_analysis(resume_id, jd_id, query, mode, strategy, retrieval_mode, top_k=8)
    Analyzer->>Neon: Fetch resume_doc and jd_doc (404 if missing or wrong doc_type)

    Note over Analyzer: Balanced retrieval: per_doc_k = max(2, top_k // 2) = 4 each
    Note over Analyzer: If mode=="gap_analysis", enrich search_query with JD role + top 10 JD skills

    loop Twice: Resume document_id, then JD document_id
        Analyzer->>Retriever: hybrid_search(search_query, [doc_id], strategy, retrieval_mode, per_doc_k)
        Retriever->>Factory: embed_query(search_query) [256-entry in-memory cache]
        Factory-->>Retriever: 768-d query_embedding
        Retriever->>Neon: SELECT chunks, (1 - cosine_distance) AS dense_score, ts_rank_cd(...) AS pg_fts_score ORDER BY dense_score DESC LIMIT max(top_k*8, 60)
        Neon-->>Retriever: Candidate chunk rows
        Retriever->>Retriever: Compute BM25Okapi + exact-term overlap -> blend 0.75*BM25 + 0.25*FTS
        Retriever->>Retriever: Apply RRF (k=60, w_d=1, w_s=1) + section_intent_boost (+0.0045)
        Retriever-->>Analyzer: Top per_doc_k RetrievedChunkDTO + latency_ms
    end

    Analyzer->>Analyzer: compute_grounded_skill_matrix() -> match_score, matched_skills, missing_skills
    Analyzer->>Analyzer: format_context_block(combined_chunks) with [R-xx] / [JD-xx] headers
    Analyzer->>Factory: generate(SYSTEM_PROMPT, user_prompt, temperature=0.1)
    Factory->>Gemini: ainvoke([SystemMessage, HumanMessage]) (with 404 model fallback chain)
    Gemini-->>Factory: LLM markdown answer + usage_metadata tokens
    Factory-->>Analyzer: LLMGenerationResult

    Analyzer->>Analyzer: compute_citation_accuracy(answer_markdown, valid_codes)
    Note over Analyzer: Regex audit extracts all [R-xx]/[JD-xx] tags -> flags any hallucinated IDs
    Analyzer->>Neon: INSERT INTO analysis_sessions (...) + COMMIT
    Neon-->>Analyzer: Saved AnalysisSession
    Analyzer-->>Router: AnalysisResponse
    Router-->>UI: 200 OK AnalysisResponse
    UI->>UI: Render telemetry strip, skill chips, and clickable [Chunk ID] badges
    User->>UI: Click [R-03] badge
    UI->>UI: Open CitationDrawer with verbatim text & Dense/BM25/RRF scores
```

---

### 3.4 (d) 15-Case Golden Evaluation Run Execution

VeriHire RAG supports both **DB-backed live evaluation** (triggered via UI `EvalDashboard.tsx` or CLI) and **Zero-Dependency Offline CI evaluation** (`run_eval.py --offline --compare`).

```mermaid
sequenceDiagram
    autonumber
    actor Trigger as Engineer (UI / CLI) or GitHub Actions
    participant Entry as evals.py API or run_eval.py CLI
    participant Runner as evaluator.py
    participant Retriever as retriever.py (or Offline Index)
    participant Metrics as metrics.py
    participant Gemini as Gemini LLM (if llm_judge)
    participant Neon as Neon Postgres (rag_eval_runs)

    Trigger->>Entry: Trigger eval (strategy, retrieval_mode, judge_mode, max_cases=15)
    Entry->>Runner: load_golden_dataset(max_cases) [11 standard + 4 adversarial cases]

    alt Online DB-Backed Mode (API POST /api/evals/run or CLI default)
        Runner->>Neon: SELECT documents WHERE demo_key IS NOT NULL
        loop For each golden case (up to 15)
            Runner->>Retriever: hybrid_search(resume, top_k=3) + hybrid_search(jd, top_k=2)
            alt judge_mode == "llm_judge" and provider != "mock"
                Runner->>Gemini: generate(SYSTEM_PROMPT, case_prompt, temperature=0.0)
                Gemini-->>Runner: Candidate answer
            else deterministic mode
                Runner->>Runner: _synthesize_deterministic_eval_answer()
            end
            Runner->>Metrics: compute_context_precision_and_recall()
            Runner->>Metrics: compute_citation_accuracy() & check_hallucination_resistance()
            alt judge_mode == "llm_judge" and provider != "mock"
                Runner->>Gemini: score_with_llm_judge(temperature=0.0, JSON output)
                Gemini-->>Metrics: faithfulness, answer_relevancy (fallback to deterministic on parse err)
            else deterministic mode
                Runner->>Metrics: compute_deterministic_faithfulness() & compute_deterministic_relevancy()
            end
        end
        Runner->>Neon: INSERT INTO rag_eval_runs (aggregates + results_json) + COMMIT
        Runner-->>Entry: EvalRunResponse (201 Created)
    else Offline CI Mode (CLI --offline --compare)
        Runner->>Runner: Chunk 5 DEMO_DOCUMENTS in memory + deterministic_embed(768)
        loop For each golden case (Fixed-500 dense_only, then Hybrid hybrid_rrf)
            Runner->>Runner: In-memory cosine + BM25Okapi + RRF + deterministic synthesis & metrics
        end
        Runner-->>Entry: EvalRunResponse (in-memory, $0, <2s)
        Entry->>Entry: Enforce CI gates (cite >= 0.95, recall >= 0.80, anti-halluc >= 0.75)
        Entry-->>Trigger: Exit 0 (PASS) or Exit 1 (FAIL)
    end
```

---

## 4. Architectural Decision Records (ADRs)

### ADR-001: Neon Serverless Postgres + `pgvector` over Dedicated Vector Databases
- **Context:** The platform needs relational metadata (`documents`, `analysis_sessions`, `rag_eval_runs`), vector similarity search (`768`-d embeddings), and full-text lexical indexing under a strict **$0/month** budget.
- **Decision:** Consolidate relational storage, dense vectors (`pgvector` HNSW), and PostgreSQL full-text search (`GIN` `tsvector`) inside a single **Neon Serverless Postgres 16** database.
- **Alternatives Considered:** Pinecone, Qdrant Cloud, or Weaviate paired with a separate Postgres instance.
- **Trade-Offs:** Eliminates cross-database consistency drift, dual-service auth/networking overhead, and second free-tier pause policies. Trade-off is lower raw billion-scale throughput than dedicated HNSW clusters—irrelevant for VeriHire's recruiting workspace scale (well under Neon's 1 GB free tier).

### ADR-002: Dual-Engine Neon Connectivity (Pooled Runtime + Unpooled DDL)
- **Context:** Neon's recommended `-pooler` endpoint runs PgBouncer in **transaction pooling mode**, which breaks `asyncpg`'s prepared-statement cache and blocks session-level DDL (`CREATE EXTENSION`, index creation). In addition, Neon connection strings include `sslmode=require&channel_binding=require`, which `asyncpg` rejects as invalid keyword arguments.
- **Decision:** Implement `Settings.normalize_asyncpg_url()` (`backend/app/core/config.py`) to rewrite schemes to `postgresql+asyncpg://`, strip `sslmode` and `channel_binding`, inject `ssl="require"`, and set `statement_cache_size=0` whenever `"-pooler"` appears in the hostname. Maintain a pooled runtime engine (`pool_size=5`, `max_overflow=5`, `pool_recycle=300`, `pool_pre_ping=True`) alongside a transient `NullPool` DDL engine routed to `DATABASE_URL_UNPOOLED` in `init_db()`.
- **Trade-Offs:** Slightly disables client-side prepared statement reuse on pooled connections, in exchange for 100% reliability on Neon serverless cold resumes and zero manual migration scripts on fresh deployments.

### ADR-003: Dual-Strategy Indexing (`hybrid_section_aware` + `fixed_500`) at Ingestion Time
- **Context:** AI engineers and recruiters need live, side-by-side visibility into *why* section-aware chunking outperforms naive fixed-window chunking in both the **Chunk & Vector Inspector** and **Evaluation Lab**.
- **Decision:** `ingest_document()` defaults to `index_both_strategies=True`, chunking every uploaded/demo document under both strategies and batch-embedding all chunks in a single provider request.
- **Trade-Offs:** Roughly doubles `document_chunks` row count (~50 KB total per document, negligible against Neon's 1 GB free tier) in exchange for instantaneous zero-latency A/B toggles and reproducible baseline benchmarks.

### ADR-004: Native `langchain-google-genai` Provider Factory over OpenAI-Compatible Shims
- **Context:** Google AI Studio free-tier API keys (particularly newer `AQ.` keys) frequently fail when routed through OpenAI-compatible `/v1beta/openai` proxy endpoints. Furthermore, Gemini model aliases evolve across regions/tiers, and CI requires zero-cost offline execution.
- **Decision:** Build `AIProviderFactory` (`backend/app/core/llm.py`) around native `langchain-google-genai` (`ChatGoogleGenerativeAI`, `GoogleGenerativeAIEmbeddings`) with automatic 404/deprecated model fallback chains, optional `OPENAI_API_KEY` fallback (`langchain-openai`), and a deterministic `mock` provider (`LLM_PROVIDER=mock`) for CI.
- **Trade-Offs:** Adds LangChain core/provider packages to `requirements.txt`, but delivers reliable Google AI Studio compatibility, normalized token telemetry (`usage_metadata`), and clean multi-provider portability.

### ADR-005: Hybrid RRF (`k=60`) Fusing `pgvector` Cosine + Postgres FTS + `BM25Okapi` + Section-Intent Boosting
- **Context:** Pure dense search blurs rare technical terms (`pgvector`, `dbt`, `C++`, `LCP 1.6s`), while pure Postgres FTS (`to_tsvector('english', ...)`) strips punctuation/symbols in tokens like `C++` and `Next.js`.
- **Decision:** Retrieve a bounded dense candidate pool (`LIMIT max(top_k * 8, 60)`) alongside PostgreSQL `ts_rank_cd`, score candidates in-memory with `BM25Okapi` using a tech-preserving regex tokenizer plus an exact-token overlap bonus (`+0.75 * overlap`), blend lexical scores (`0.75 * BM25 + 0.25 * FTS`), and fuse dense & sparse rankings via Reciprocal Rank Fusion (`k=60`) plus a `+0.0045` metadata section-intent boost for non-Unsegmented chunks.
- **Trade-Offs:** Bounding the initial SQL pool by cosine similarity (`max(top_k * 8, 60)`) keeps Neon egress low and latency fast, though on very large corpora (>60 chunks per query filter) a purely lexical match outside the top-60 dense candidates could be excluded. For per-document resume/JD retrieval (typically 5–20 chunks per document), the 60-row pool covers 100% of chunks.

### ADR-006: Deterministic Regex Citation Auditing + Dual-Mode Evaluation
- **Context:** LLM-as-a-Judge is valuable for nuanced semantic scoring, but is non-deterministic, slower, and consumes Gemini free-tier quota if run on every commit.
- **Decision:** Run a fast, zero-cost deterministic regex citation auditor (`compute_citation_accuracy()`) on every single user query and evaluation case, and provide both a `deterministic` judge mode (for CI regression gates and instant demo seeding) and an `llm_judge` mode (`temperature=0.0` JSON judge with automatic fallback to deterministic scoring on parse error).
- **Trade-Offs:** Deterministic lexical faithfulness is an approximation of semantic entailment, so users can trigger live `llm_judge` runs on demand in the Evaluation Lab or CLI when deeper semantic verification is needed.

### ADR-007: Vercel Hobby + Render Free Docker Split with Client-Side `WakeUpBanner`
- **Context:** Next.js 15 deploys natively on Vercel Hobby with global edge CDN, while Python 3.12 + FastAPI + `numpy`/`rank-bm25`/`pypdf` fits naturally into a multi-stage Docker container on Render Free Web Service.
- **Decision:** Split frontend (`frontend/vercel.json`) and backend (`render.yaml`, `backend/Dockerfile`) across Vercel and Render, and mitigate Render's 15-minute idle spin-down via `WakeUpBanner.tsx` rather than violating free-tier compute hours with background keep-alive pings.
- **Trade-Offs:** First visitor after 15 minutes of inactivity sees a 15–35s wake-up banner, but the platform remains 100% within Render's free 750 hours/month and Neon's 100 CU-hrs/month budgets.
