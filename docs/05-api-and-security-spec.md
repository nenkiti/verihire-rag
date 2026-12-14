# 05 — API Contract, Security & Secrets Management

> **Navigation:** [Docs Index](README.md) · Prev: [04 — Database & Hybrid RAG](04-database-and-hybrid-rag.md) · Next: [06 — Evaluation & DevOps](06-evaluation-and-devops.md)

---

## 1. REST API Conventions

- **Framework:** FastAPI `0.115.12` with Pydantic v2 (`2.11.3`) validation.
- **Interactive OpenAPI Docs:** Exposed at `/docs` (Swagger UI) and `/redoc` (ReDoc).
- **Content Types:** `application/json` for all endpoints except `POST /api/documents/upload` (`multipart/form-data`).
- **Frontend Client Timeouts (`frontend/src/lib/api.ts`):**
  - `GET /api/health`: `45,000 ms` (Render free-tier cold start budget)
  - Standard document/list/search calls: `60,000 ms`
  - `POST /api/analysis/run`: `90,000 ms`
  - `POST /api/evals/run`: `180,000 ms` (15-case `llm_judge` budget)
- **Standard Error Payload:** FastAPI returns `{"detail": "<message>"}` (or Pydantic's structured field validation array on HTTP `422`).

---

## 2. Complete REST API Endpoint Reference (All 16 Endpoints)

### 2.1 Root & Health Routers (`app/main.py`, `app/api/health.py`)

| Method | Path | Success Code | Purpose |
| :--- | :--- | :---: | :--- |
| `GET` | `/` | `200 OK` | Static service metadata (`service`, `version`, `docs`, `health`) |
| `GET` | `/api/health` | `200 OK` | Cold-start wake-up probe and live DB/`pgvector`/LLM diagnostics |

#### `GET /` Response
```json
{
  "service": "VeriHire RAG API",
  "version": "1.0.0",
  "docs": "/docs",
  "health": "/api/health"
}
```

#### `GET /api/health` Response (`HealthResponse`)
| Field | Type | Description |
| :--- | :--- | :--- |
| `status` | `"ok" \| "degraded"` | `"ok"` only when `db_connected && pgvector_enabled`; otherwise `"degraded"` |
| `service` | `string` | `"VeriHire RAG API"` |
| `version` | `string` | `"1.0.0"` |
| `environment` | `string` | `ENVIRONMENT` value (`"development"` / `"production"`) |
| `db_connected` | `boolean` | Result of live Postgres query via `check_db_health()` |
| `pgvector_enabled` | `boolean` | `SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')` |
| `ai_provider` | `string` | Active resolved provider (`"gemini"`, `"openai"`, or `"mock"`) |
| `chat_model` | `string` | Active/resolved chat model identifier |
| `embedding_model` | `string` | Active/resolved embedding model identifier |
| `demo_resumes` | `integer` | Count of `documents` where `doc_type = 'resume'` |
| `demo_jds` | `integer` | Count of `documents` where `doc_type = 'job_description'` |
| `eval_runs` | `integer` | Total rows in `rag_eval_runs` |
| `timestamp` | `datetime` (UTC) | Server UTC timestamp |

---

### 2.2 Documents & Vector Inspector Router (`app/api/documents.py`, prefix `/api/documents`)

| Method | Path | Success Code | Error Codes | Purpose |
| :--- | :--- | :---: | :--- | :--- |
| `GET` | `/api/documents` | `200 OK` | `422` | List documents (`is_demo DESC, created_at DESC`), optional `?doc_type=resume\|job_description` |
| `POST` | `/api/documents/upload` | `201 Created` | `400`, `413`, `422` | Multipart upload of PDF/TXT/MD file (`<= 5 MB`) with dual-strategy indexing |
| `POST` | `/api/documents/text` | `201 Created` | `422` | JSON ingestion of pasted Markdown/plain text with dual-strategy indexing |
| `GET` | `/api/documents/{document_id}` | `200 OK` | `404`, `422` | Fetch raw text + inspected chunks (`?strategy=hybrid_section_aware\|fixed_500`) |
| `DELETE` | `/api/documents/{document_id}` | `204 No Content` | `404`, `422` | Delete document (cascades to `document_chunks` & `analysis_sessions`) |
| `POST` | `/api/documents/search` | `200 OK` | `422` | Interactive Hybrid Search sandbox returning scored `RetrievedChunkDTO` list |
| `POST` | `/api/documents/seed-demo` | `200 OK` | `500` | Idempotently seed 3 demo resumes, 2 JDs, and 2 baseline eval runs |

#### Request & Response Schemas
- **`POST /api/documents/upload` (`multipart/form-data`)**:
  - `file` (`UploadFile`, required): `.pdf`, `.txt`, `.md`, `.markdown`; `> 5 MB` → `413`; unsupported extension → `400`; parse failure or `< 20` extracted chars → `422`.
  - `doc_type` (`Form`, required): `"resume" | "job_description"`.
  - `title` (`Form`, default `""`): Defaults to title-cased filename stem if omitted.
  - `candidate_or_role` (`Form`, default `""`): Defaults to `doc_title`.
  - `chunking_strategy` (`Form`, default `"hybrid_section_aware"`): `"hybrid_section_aware" | "fixed_500"` (always indexes both strategies in DB).
  - Returns `DocumentSummary`.
- **`POST /api/documents/text` (`DocumentTextUploadRequest`)**:
  - `title` (`str`, `min_length=2`, `max_length=255`), `doc_type` (`"resume" | "job_description"`), `content` (`str`, `min_length=30`), `candidate_or_role` (`str`, default `""`, `max_length=160`), `chunking_strategy` (`"hybrid_section_aware" | "fixed_500"`, default `"hybrid_section_aware"`).
  - Returns `DocumentSummary`.
- **`DocumentSummary`**: `id` (UUID), `title`, `filename`, `doc_type`, `demo_key` (`str | null`), `candidate_or_role`, `chunking_strategy`, `char_count`, `chunk_count`, `metadata_json`, `is_demo`, `created_at`.
- **`GET /api/documents/{document_id}` (`DocumentDetailResponse`)**:
  - `document` (`DocumentSummary`), `raw_text` (`str`), `chunks` (`list[ChunkInspectorItem]`).
  - `ChunkInspectorItem`: `id`, `document_id`, `chunk_code`, `chunk_index`, `section`, `chunking_strategy`, `content`, `token_count`, `char_start`, `char_end`, `lexical_keywords` (`list[str]`), `metadata_json`, `embedding_preview` (first `10` floats rounded to 5 decimals), `embedding_dims` (`768`), `embedding_norm` (L2 norm rounded to 4 decimals).
- **`POST /api/documents/search` (`HybridSearchRequest` → `HybridSearchResponse`)**:
  - Request: `query` (`2`–`1000` chars), `document_ids` (`list[UUID] | null`), `chunking_strategy` (`"hybrid_section_aware" | "fixed_500"`), `retrieval_mode` (`"hybrid_rrf" | "dense_only" | "bm25_only"`), `top_k` (`1`–`20`, default `6`).
  - Response: `query`, `retrieval_mode`, `chunking_strategy`, `latency_ms`, `results` (`list[RetrievedChunkDTO]`).
  - `RetrievedChunkDTO`: `chunk_id`, `document_id`, `document_title`, `doc_type`, `chunk_code`, `section`, `content`, `token_count`, `dense_score`, `bm25_score`, `rrf_score`, `dense_rank`, `bm25_rank`, `metadata_json`.
- **`POST /api/documents/seed-demo` Response**:
  ```json
  {
    "seeded_docs": 0,
    "seeded_evals": 0,
    "total_resumes": 3,
    "total_jds": 2,
    "total_evals": 2
  }
  ```

---

### 2.3 RAG Analyzer Router (`app/api/analysis.py`, prefix `/api/analysis`)

| Method | Path | Success Code | Error Codes | Purpose |
| :--- | :--- | :---: | :--- | :--- |
| `POST` | `/api/analysis/run` | `200 OK` | `404`, `422`, `502` | Execute hybrid retrieval, grounded LLM synthesis, citation audit, and persist session |
| `GET` | `/api/analysis/sessions` | `200 OK` | `422` | List recent saved sessions (`?limit=20`, range `1`–`50`, newest first) |
| `GET` | `/api/analysis/sessions/{session_id}` | `200 OK` | `404`, `422` | Hydrate a saved analysis session with its citations and recomputed cited/invalid code lists |

#### Schemas
- **`AnalysisRequest`**:
  - `resume_id` (`UUID`, required), `jd_id` (`UUID`, required).
  - `query` (`str`, `min_length=5`, `max_length=1500`; defaults to comprehensive fit/gap prompt).
  - `mode`: `"gap_analysis" | "custom_qa"` (default `"gap_analysis"`).
  - `chunking_strategy`: `"hybrid_section_aware" | "fixed_500"` (default `"hybrid_section_aware"`).
  - `retrieval_mode`: `"hybrid_rrf" | "dense_only" | "bm25_only"` (default `"hybrid_rrf"`).
  - `top_k`: `int` (`ge=2`, `le=16`, default `8`).
- **`AnalysisResponse`**:
  - Identity: `session_id`, `resume_id`, `jd_id`, `resume_title`, `jd_title`, `query`, `mode`, `chunking_strategy`, `retrieval_mode`, `created_at`.
  - Grounded Output: `answer_markdown`, `match_score`, `matched_skills` (`list[CitedSkillItem]`), `missing_skills` (`list[CitedSkillItem]`).
  - Citation Audit: `citations` (`list[RetrievedChunkDTO]`), `cited_chunk_codes`, `invalid_citation_codes`, `citation_accuracy`.
  - Telemetry: `retrieval_latency_ms`, `generation_latency_ms`, `total_tokens`, `provider`, `model`.
  - Error Handling: Missing resume/JD or wrong `doc_type` raises `ValueError` → HTTP `404`; upstream LLM/runtime failure → HTTP `502 Bad Gateway`.
- **`AnalysisSessionListItem`**: `id`, `resume_id`, `jd_id`, `query`, `mode`, `match_score`, `citation_accuracy`, `retrieval_latency_ms`, `generation_latency_ms`, `total_tokens`, `provider`, `model`, `created_at`.

---

### 2.4 Evaluation Lab Router (`app/api/evals.py`, prefix `/api/evals`)

| Method | Path | Success Code | Error Codes | Purpose |
| :--- | :--- | :---: | :--- | :--- |
| `GET` | `/api/evals/dataset` | `200 OK` | — | Return all 15 curated cases from `golden_dataset.json` |
| `GET` | `/api/evals/runs` | `200 OK` | `422` | List persisted runs from `rag_eval_runs` (`?limit=20`, range `1`–`50`, newest first) |
| `GET` | `/api/evals/runs/{run_id}` | `200 OK` | `404`, `422` | Return aggregate and per-case results for one evaluation run |
| `POST` | `/api/evals/run` | `201 Created` | `422`, `500` | Execute evaluation suite against Neon `pgvector` and persist to `rag_eval_runs` |

#### Schemas
- **`EvalRunRequest`**:
  - `run_name` (`str`, default `""`, `max_length=160`)
  - `strategy`: `"hybrid_section_aware" | "fixed_500"` (default `"hybrid_section_aware"`)
  - `retrieval_mode`: `"hybrid_rrf" | "dense_only" | "bm25_only"` (default `"hybrid_rrf"`)
  - `judge_mode`: `"llm_judge" | "deterministic"` (default `"deterministic"`)
  - `max_cases`: `int` (`ge=1`, `le=15`, default `15`)
- **`EvalRunResponse`**:
  - `id`, `run_name`, `strategy`, `retrieval_mode`, `judge_mode`, `dataset_size`, `avg_faithfulness`, `avg_answer_relevancy`, `avg_context_precision`, `avg_context_recall`, `avg_citation_accuracy`, `hallucination_resistance`, `avg_retrieval_latency_ms`, `avg_generation_latency_ms`, `total_tokens`, `estimated_cost_usd`, `results` (`list[EvalCaseResultDTO]`), `created_at`.
- **`EvalCaseResultDTO`**:
  - `case_id`, `category`, `is_adversarial`, `query`, `resume_key`, `jd_key`, `faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`, `citation_accuracy`, `hallucination_passed`, `retrieval_latency_ms`, `generation_latency_ms`, `tokens`, `retrieved_sections`, `cited_codes`, `answer_preview` (first `280` chars).

---

## 3. Security Architecture

### 3.1 Server-Side Secret Isolation
- **Strict Frontend/Backend Boundary:** Next.js only exposes `NEXT_PUBLIC_API_URL` to browser JavaScript (`frontend/src/lib/api.ts`). `GEMINI_API_KEY`, `OPENAI_API_KEY`, `DATABASE_URL`, and `DATABASE_URL_UNPOOLED` exist strictly in Render / local backend environment variables and are never serialized in API responses or client bundles.
- **Git Hygiene:** `.env`, `.env.local`, and `backend/.env` are excluded from version control; only template `.env.example` files are committed.
- **Database Transport Security:** `Settings.normalize_asyncpg_url()` automatically forces `ssl="require"` for any `neon.tech` hostname or SSL-flagged connection URL.

### 3.2 CORS Configuration (`backend/app/main.py` & `config.py`)
```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```
- `CORS_ORIGINS` is parsed as a comma-separated allowlist (`default="http://localhost:3000,http://127.0.0.1:3000"`).
- **Important Code Nuances:**
  1. `allow_origin_regex=r"https://.*\.vercel\.app"` permits **any** `*.vercel.app` subdomain (helpful for Vercel preview deployments, but broader than a single production origin).
  2. If `CORS_ORIGINS` is explicitly set to whitespace/empty, `cors_origin_list` falls back to `["*"]`.

### 3.3 Input Validation & Container Hardening
- **Upload Guardrails:** `MAX_UPLOAD_BYTES = 5 * 1024 * 1024` (`5 MB`, HTTP `413`), strict extension allowlist `{".pdf", ".txt", ".md", ".markdown"}` (HTTP `400`), minimum `20` extracted characters (`30` for text paste, HTTP `422`), and null-byte removal (`\x00`).
- **SQL Injection Prevention:** All database operations use parameterized SQLAlchemy 2.0 ORM queries and typed bound parameters (UUID validation via FastAPI path/body schemas).
- **Prompt Injection / Hallucination Mitigation:** `SYSTEM_PROMPT` restricts claims strictly to verbatim retrieved chunks, and `compute_citation_accuracy()` deterministically audits every emitted `[Chunk ID]` post-generation.
- **Container Least Privilege:** Both `backend/Dockerfile` and `infrastructure/Dockerfile` create a dedicated unprivileged `appuser` and execute `uvicorn` under `USER appuser`.

---

## 4. Production Security Hardening Checklist

Because `v1.0.0` is optimized as a public, frictionless portfolio & recruiter demo (`auth: false`), apply the following hardening items before using VeriHire RAG with confidential candidate PII or high-traffic production workloads:

- [ ] **Restrict `allow_origin_regex` & Remove `["*"]` Fallback:** Replace the broad `r"https://.*\.vercel\.app"` regex in `backend/app/main.py` with either exact production origins in `CORS_ORIGINS` or a project-scoped regex (e.g., `r"https://verihire-rag(?:-[a-z0-9-]+)?\.vercel\.app"`), disable `allow_credentials=True` unless cookie auth is introduced, and raise a startup error if `CORS_ORIGINS` is empty in `ENVIRONMENT=production`.
- [ ] **Protect `POST /api/documents/seed-demo` & Administrative/Costly Routes:** Currently `POST /api/documents/seed-demo`, `DELETE /api/documents/{document_id}`, `POST /api/documents/upload`, and `POST /api/evals/run` (`llm_judge` mode) are publicly callable without authentication. Gate `seed-demo` (and `evals/run` / `DELETE`) behind an `X-Admin-Token` header checked against a server-side secret, or disable `seed-demo` in production once startup seeding completes.
- [ ] **Add Per-IP Rate Limiting:** Add `slowapi` or an upstream WAF/Cloudflare rate limiter on `/api/analysis/run`, `/api/documents/upload`, and `/api/evals/run` to prevent Gemini free-tier quota exhaustion (`429`) and Neon storage abuse.
- [ ] **Enforce Routine API Key & DB Credential Rotation:** Follow the zero-downtime runbook in Section 5 below on a 90-day cadence or immediately upon suspected exposure.
- [ ] **Enable Tenant Authentication for Real Candidate PII:** Enable authentication (e.g., Neon Auth or OAuth2/JWT) and add `owner_id` row-level filtering before uploading real personal resumes containing contact details.

---

## 5. Secrets Inventory & Rotation Runbook

### 5.1 Environment Variables Inventory

| Variable | Location | Sensitivity | Default / Blueprint Value | Purpose |
| :--- | :--- | :---: | :--- | :--- |
| `DATABASE_URL` | Render / `backend/.env` | **Secret** | `sync: false` in `render.yaml` | Neon pooled connection string (`-pooler`) for runtime queries |
| `DATABASE_URL_UNPOOLED` | Render / `backend/.env` | **Secret** | `sync: false` in `render.yaml` | Neon direct connection string for `init_db()` DDL |
| `GEMINI_API_KEY` | Render / `backend/.env` | **Secret** | `sync: false` in `render.yaml` | Google AI Studio API key (`AQ.` supported natively) |
| `OPENAI_API_KEY` | Render / `backend/.env` | **Secret** | Blank (`sync: false`) | Optional OpenAI fallback key |
| `LLM_PROVIDER` | Backend env / CI | Public | `"auto"` (`"mock"` in CI) | Forces `"auto"`, `"gemini"`, `"openai"`, or `"mock"` |
| `GEMINI_MODEL` | Render / `backend/.env` | Public | Code: `gemini-2.5-flash`; Render: `gemini-3.5-flash-lite` | Primary Gemini chat model |
| `GEMINI_EMBEDDING_MODEL` | Render / `backend/.env` | Public | Code: `text-embedding-004`; Render: `models/gemini-embedding-001` | Primary Gemini embedding model |
| `OPENAI_MODEL` / `OPENAI_EMBEDDING_MODEL` | Backend env | Public | `gpt-4o-mini` / `text-embedding-3-small` | Fallback OpenAI models |
| `EMBEDDING_DIMENSIONS` | Backend env | Public | `768` | Vector dimension (must match `Vector(768)` column) |
| `CORS_ORIGINS` | Render / `backend/.env` | Config | `http://localhost:3000` (set Vercel prod URL in Render) | Comma-separated allowed browser origins |
| `AUTO_SEED_DEMO` | Render / `backend/.env` | Config | `"true"` (`"false"` in CI pytest) | Controls idempotent demo seeding during lifespan startup |
| `ENVIRONMENT` | Render / `backend/.env` | Config | `"development"` (`"production"` on Render) | Runtime environment tag reported by `/api/health` |
| `NEXT_PUBLIC_API_URL` | Vercel / `frontend/.env.local` | Public | `http://localhost:8000` | Base URL of the FastAPI backend |

### 5.2 Zero-Downtime Secrets Rotation Procedures

1. **Rotating `GEMINI_API_KEY` (or `OPENAI_API_KEY`)**:
   - Create a new API key in [Google AI Studio](https://aistudio.google.com/apikey) (keep the old key active during cutover).
   - Update `GEMINI_API_KEY` in Render Dashboard → **Environment** → **Save Changes** (triggers automatic zero-downtime rolling redeploy).
   - Verify `GET https://<render-host>/api/health` returns `"ai_provider": "gemini"` and run one test query in the Analyzer Workspace.
   - Revoke the old API key in Google AI Studio.
2. **Rotating `DATABASE_URL` & `DATABASE_URL_UNPOOLED` (Neon Postgres Role Password)**:
   - Option A (Zero-downtime): Create a new Postgres role in Neon with identical grants, update both `DATABASE_URL` (pooled) and `DATABASE_URL_UNPOOLED` (direct) in Render, redeploy, verify `GET /api/health` shows `"db_connected": true, "pgvector_enabled": true`, then drop the old role.
   - Option B (Brief maintenance window): Reset the existing Neon role password in the Neon Console, immediately update both `DATABASE_URL` and `DATABASE_URL_UNPOOLED` in Render, and verify `/api/health` after restart.
3. **Updating `CORS_ORIGINS` / `NEXT_PUBLIC_API_URL`**:
   - Changing `NEXT_PUBLIC_API_URL` in Vercel requires triggering a new Vercel deployment because `NEXT_PUBLIC_*` variables are inlined at `next build` time.
   - Update Render's `CORS_ORIGINS` to include the exact Vercel production domain (`https://<app>.vercel.app`) without a trailing slash.
