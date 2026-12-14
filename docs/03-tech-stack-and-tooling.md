# 03 — Technology Stack & Tooling Specification

> **Navigation:** [Docs Index](README.md) · Prev: [02 — System Architecture & Data Flow](02-system-architecture.md) · Next: [04 — Database & Hybrid RAG](04-database-and-hybrid-rag.md)

---

## 1. Complete Versioned Dependency Inventory

All versions below are extracted verbatim from `frontend/package.json`, `backend/requirements.txt`, root `package.json`, `backend/Dockerfile`, `infrastructure/docker-compose.yml`, and `.github/workflows/ci-eval.yml`.

### 1.1 Frontend Runtime & Build Dependencies (`frontend/package.json`)

| Package | Version Spec | Scope | Purpose in VeriHire RAG |
| :--- | :--- | :--- | :--- |
| `next` | `15.3.8` | Runtime | Next.js 15 App Router framework (`reactStrictMode: true` in `next.config.ts`) |
| `react` | `^19.1.0` | Runtime | Client-side interactive workspace, tabs, drawer, and state hooks |
| `react-dom` | `^19.1.0` | Runtime | React DOM renderer |
| `recharts` | `^2.15.3` | Runtime | Evaluation Lab Grouped `BarChart` (Fixed-500 vs. Hybrid) and Historical `LineChart` |
| `lucide-react` | `^0.511.0` | Runtime | Vector UI icons across header, banners, citation badges, and dashboards |
| `typescript` | `^5.8.3` | Dev / Build | Strict static typing (`"strict": true`, `@/*` path alias in `tsconfig.json`) |
| `tailwindcss` | `^3.4.17` | Dev / Build | Utility-first dark-theme styling (`Inter` + `JetBrains Mono` font stacks) |
| `postcss` | `^8.5.3` | Dev / Build | CSS processing pipeline (`postcss.config.mjs`) |
| `autoprefixer` | `^10.4.21` | Dev / Build | Vendor CSS prefixing |
| `eslint` | `^9.27.0` | Dev / Lint | Static code linting |
| `eslint-config-next` | `15.3.2` | Dev / Lint | Next.js Core Web Vitals & TypeScript ESLint rules (`.eslintrc.json`) |
| `@types/node` | `^22.15.18` | Dev / Types | Node 22 TypeScript definitions |
| `@types/react` | `^19.1.4` | Dev / Types | React 19 TypeScript definitions |
| `@types/react-dom` | `^19.1.4` | Dev / Types | React DOM TypeScript definitions |

### 1.2 Backend Python Dependencies (`backend/requirements.txt`)

| Package | Version Spec | Category | Purpose in VeriHire RAG |
| :--- | :--- | :--- | :--- |
| `fastapi` | `==0.115.12` | Web API | Async REST API framework, dependency injection, automatic OpenAPI 3.1 (`/docs`, `/redoc`) |
| `uvicorn[standard]` | `==0.34.0` | ASGI Server | Production ASGI server (`uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}`) |
| `pydantic` | `==2.11.3` | Validation | Pydantic v2 request/response DTO serialization and strict input validation |
| `pydantic-settings` | `==2.8.1` | Config | Typed environment variable loading from `backend/.env` and process env (`config.py`) |
| `python-multipart` | `==0.0.20` | Upload Parsing | Required by FastAPI for `UploadFile` / `Form` multipart file ingestion |
| `sqlalchemy[asyncio]` | `==2.0.40` | ORM & Async SQL | SQLAlchemy 2.0 async engine, `async_sessionmaker`, `DeclarativeBase`, `NullPool` |
| `asyncpg` | `==0.30.0` | DB Driver | High-performance async PostgreSQL wire driver (Neon pooled + unpooled) |
| `pgvector` | `==0.4.0` | Vector Search | SQLAlchemy `Vector(768)` column type and `.cosine_distance()` operator (`<=>`) |
| `pypdf` | `==5.4.0` | Document Parsing | Pure-Python page-by-page PDF text extraction (`PdfReader`) |
| `langchain-core` | `>=0.3.51,<1.0.0` | AI Orchestration | Standardized `SystemMessage`, `HumanMessage`, and response abstractions |
| `langchain-community` | `>=0.3.21,<1.0.0` | AI Ecosystem | Community LangChain utilities |
| `langchain-google-genai` | `>=2.1.3,<3.0.0` | Primary LLM/Embed | Native Google Gemini chat (`ChatGoogleGenerativeAI`) & embeddings (`GoogleGenerativeAIEmbeddings`) supporting `AQ.` keys |
| `langchain-openai` | `>=0.3.12,<1.0.0` | Fallback LLM/Embed | Optional OpenAI fallback (`ChatOpenAI`, `OpenAIEmbeddings`) when `OPENAI_API_KEY` is configured |
| `google-genai` | `>=1.10.0` | Google AI SDK | Underlying Google Gen AI Python SDK |
| `rank-bm25` | `==0.2.2` | Lexical Search | In-memory `BM25Okapi` sparse retrieval scoring fused with Postgres FTS and dense vectors |
| `numpy` | `>=1.26.4` | Numerical | Vector/numerical foundation used by `pgvector` and `rank-bm25` |
| `httpx` | `>=0.28.1` | HTTP Client | Async HTTP transport required by FastAPI `TestClient` and AI SDKs |
| `pytest` | `==8.3.5` | Testing | Backend unit and OpenAPI contract testing (`pytest.ini`) |
| `pytest-asyncio` | `==0.26.0` | Async Testing | Async test runner (`asyncio_mode = auto`) |

### 1.3 Root Workspace & Neon Configuration (`package.json` & `neon.ts`)

| Package / File | Version / Value | Purpose |
| :--- | :--- | :--- |
| `@neon/config` | `^1.14.17` | Declarative Neon project & branching policy in root `neon.ts` (`auth: false`, `ttl: "7d"` for newly created non-default branches) |
| `@neon/env` | `^2.1.20` | Neon CLI environment synchronization helper |

### 1.4 Infrastructure, Containers & CI Tooling

| Component | Version / Image | Manifest Source | Role |
| :--- | :--- | :--- | :--- |
| **Backend Container** | `python:3.12-slim` (2-stage build, non-root `appuser`) | `backend/Dockerfile`, `infrastructure/Dockerfile` | Compiles wheels in `builder` stage into `/opt/venv`, copies only venv + `app/` + `pytest.ini` into slim `runtime` stage with `HEALTHCHECK` against `/api/health` |
| **Local Postgres** | `pgvector/pgvector:pg16` | `infrastructure/docker-compose.yml` | One-command local PostgreSQL 16 + `pgvector` container with `pg_isready` healthcheck |
| **Local Frontend Container** | `node:22-alpine` | `infrastructure/docker-compose.yml` | Local Next.js dev server mounting `../frontend` |
| **Production Backend Host** | Render Free Web Service (`runtime: docker`, `plan: free`) | `render.yaml`, `infrastructure/render.yaml` | Auto-deploys `backend/Dockerfile`, probes `/api/health` |
| **Production Frontend Host** | Vercel Free Hobby Tier (`framework: nextjs`) | `frontend/vercel.json` | Builds & serves Next.js 15 app from `frontend/` root directory |
| **Production Database** | Neon Serverless Postgres (`pgvector` enabled) | `backend/.env.example`, `neon.ts` | Free tier: 1 GB storage, 100 CU-hrs/month, PgBouncer pooler + direct endpoint |
| **CI/CD Runner** | GitHub Actions (`ubuntu-latest`, Python `3.12`, Node `22`) | `.github/workflows/ci-eval.yml` | Runs Pytest, 15-case offline RAG regression gate, and `npm run build` on `main`/`master` pushes & PRs |

---

## 2. Engineering Rationale & Trade-Off Analysis

| Architectural Choice | Selected Tooling | Key Alternatives | Why Selected & Accepted Trade-Offs |
| :--- | :--- | :--- | :--- |
| **Backend API Framework** | **FastAPI `0.115.12` + Pydantic `2.11.3`** | Flask, Django REST Framework, Express.js | Native `async`/`await` matches `asyncpg` and async LangChain calls without thread exhaustion on Render's free CPU/RAM tier; Pydantic v2 enforces strict schemas (`Literal`, bounds, UUIDs) and generates live OpenAPI 3.1 Swagger docs automatically. Trade-off: requires `python-multipart` for file uploads and careful async session lifecycle management. |
| **LLM & Embedding Orchestration** | **`langchain-google-genai` + `AIProviderFactory`** | OpenAI-compatible `/v1beta/openai` shim, raw `httpx` REST, LlamaIndex | Native Google Gen AI integration works cleanly with Google AI Studio `AQ.` keys (which break on OpenAI-compatible shims), exposes standardized `usage_metadata` token counts, and cleanly wraps `langchain-openai` fallback + deterministic offline mock mode behind one factory interface. Trade-off: heavier dependency tree than raw REST, mitigated by multi-stage Docker builds. |
| **Vector & Relational Store** | **Neon Serverless Postgres (`pgvector` HNSW + GIN FTS)** | Pinecone, Qdrant, Chroma, Supabase | Keeps relational metadata (`documents`, `analysis_sessions`, `rag_eval_runs`), `768`-d embeddings, and full-text indexes in one ACID-compliant database with cascade deletes and 7-day dev branch TTLs (`neon.ts`). Trade-off: requires PgBouncer handling (`statement_cache_size=0` and unpooled DDL URL). |
| **Lexical Search Engine** | **`rank-bm25` (`BM25Okapi`) + Postgres `ts_rank_cd`** | Elasticsearch, Meilisearch, Postgres FTS only | Postgres English stemming misses exact symbols (`C++`, `Next.js`, `CI/CD`), whereas Elasticsearch is too RAM-heavy for $0 hosting. Blending in-memory `BM25Okapi` (75%, with tech-preserving tokenization) and Postgres `ts_rank_cd` (25%) achieves both exact technical-token recall and English stemming at zero extra infrastructure cost. Trade-off: candidate pool is capped at `max(top_k * 8, 60)` rows per search. |
| **PDF Extraction** | **`pypdf==5.4.0`** | Unstructured, PyMuPDF (`fitz`), Tesseract OCR | Pure Python, tiny footprint in `python:3.12-slim`, fast startup on Render Free tier, no system C/OCR binaries needed. Trade-off: cannot OCR scanned image-only PDFs (explicitly rejected with HTTP `422` when `< 20` chars are extracted). |
| **Frontend & Visualization** | **Next.js `15.3.8` + Tailwind `3.4` + Recharts `2.15`** | Vite + React, Streamlit, Gradio | Full control over recruiter-grade UX: inline clickable `[Chunk ID]` citation pills, slide-over `CitationDrawer`, cold-start `WakeUpBanner`, and responsive Recharts comparison/trend charts—hosted globally on Vercel Hobby for $0. Trade-off: separate deployment & CORS configuration vs. monolithic Streamlit. |
| **Hosting Split** | **Vercel Hobby (UI) + Render Free (API)** | Single Render container, Railway, Fly.io | Keeps static/SSR frontend instantaneous (0ms cold start) even while Render's Python backend wakes up, allowing `WakeUpBanner` to provide clear real-time progress rather than a blank browser spinner. Trade-off: requires `CORS_ORIGINS` coordination and 15–35s cold-start latency after 15 minutes idle. |
