# VeriHire RAG — AI Resume & Job Description Analyzer with Real-Time Evaluation Harness

> **Production-grade, 100% free-to-host ($0/mo) Retrieval-Augmented Generation (RAG) platform** combining section-aware chunking, **Hybrid Search (`pgvector` HNSW + BM25 Reciprocal Rank Fusion)**, **strict inline `[Chunk ID]` citation verification**, and an **automated 15-case Evaluation Lab**.

[![CI & RAG Eval Regression](https://img.shields.io/badge/CI-Pytest_%2B_Next.js_%2B_RAG_Eval-indigo?logo=githubactions)](.github/workflows/ci-eval.yml)
[![Stack](https://img.shields.io/badge/Stack-Next.js_15_%7C_FastAPI_%7C_Neon_pgvector_%7C_Gemini-0ea5e9)](#system-architecture)
[![Hosting Cost](https://img.shields.io/badge/Hosting_Budget-%240%2Fmonth_Free_Tier-10b981)](#step-by-step-free-deployment-guide-under-15-minutes)

---

## Live Demo & API Links

| Resource | Link | Notes |
| --- | --- | --- |
| **Live Web App (Vercel Hobby)** | `https://verihire-rag.vercel.app` | Includes **1-Click Recruiter Live Demo** (no signup/upload needed) + Render Cold-Start Wake-Up Banner |
| **Live FastAPI Swagger Docs (Render Free)** | `https://verihire-rag.vercel.app` | Interactive OpenAPI 3.1 explorer for ingestion, hybrid search, RAG analysis & evals |
| **Interactive Walkthrough (30s GIF)** | `<!-- Replace with docs/demo-walkthrough.gif -->` | *1. Wake-up check → 2. 1-Click Gap Analysis → 3. Click `[R-03]` citation drawer → 4. Inspect Hybrid RRF scores → 5. Compare Fixed-500 vs. Hybrid benchmarks* |

> **Recruiter Tip:** Visit the live URL and click any of the **4 pre-configured 1-Click Demo Scenarios** (including an **Adversarial Missing-Skill Hallucination Test**). The backend idempotently seeds **3 realistic resumes**, **2 job descriptions**, and **historical benchmark runs** on first boot.

---

## Problem Statement & Engineering Solution

### Why Naive RAG Fails on Structured Recruiting Documents
Standard "tutorial RAG" pipelines split resumes and job descriptions with fixed-length character windows (e.g., 500 characters) and rely purely on dense cosine similarity. On structured resumes and JDs, naive RAG systematically fails in three ways:
1. **Broken Semantic Boundaries:** Fixed windows slice right through `Experience` bullet lists or detach a candidate's `Skills` header from their frameworks, causing context fragmentation.
2. **Exact-Term Blindness on Technical Stacks:** Pure dense embeddings routinely blur rare or short technical tokens (`pgvector`, `BM25`, `dbt`, `C++`, `Next.js`, `LCP 1.6s`), hurting recall on specific recruiter screening queries.
3. **Unverifiable Claims & Hallucinated Skills:** Without forced source attribution and automated regression testing, LLMs frequently infer skills a candidate *probably* knows (e.g., assuming a frontend dev using Vercel also manages Kubernetes) instead of abstaining.

### How VeriHire RAG Solves It
1. **Hybrid Section-Aware Chunking:** Automatically detects canonical structural headings (`Summary`, `Skills`, `Experience`, `Projects`, `Education`, `Responsibilities`, `Requirements`, `Preferred`), merges short header preambles so name lines never hijack retrieval, and recursively chunks long sections while preserving section metadata and extracted skills.
2. **Hybrid Search (`pgvector` + BM25 + Reciprocal Rank Fusion):** Combines PostgreSQL `pgvector` HNSW cosine similarity with BM25Okapi + PostgreSQL Full-Text `ts_rank_cd` lexical scoring fused via **Reciprocal Rank Fusion (`k = 60`)** plus metadata-aware section intent boosting.
3. **Strict Grounded `[Chunk ID]` Citations:** Every claim, matched skill, and gap must reference exact retrieved chunk tags (e.g., `[R-03]`, `[JD-02]`). The backend runs a **deterministic citation verifier** on every response, and the Next.js UI turns every tag into an **interactive clickable badge** opening a side drawer with the exact source text and RRF breakdown.
4. **Automated 15-Case Evaluation Harness:** Measures **Faithfulness**, **Answer Relevancy**, **Context Precision**, **Context Recall**, **Deterministic Citation Accuracy**, **Adversarial Hallucination Resistance**, **Latency**, and **Token Cost**, persisting every run to PostgreSQL (`rag_eval_runs`) and gating every GitHub push in CI.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Client["Frontend (Vercel Free Tier — Next.js 15 + Tailwind + Recharts)"]
        UI1["Tab 1: Analyzer Workspace\n(1-Click Demo + Interactive Citations)"]
        UI2["Tab 2: Chunk & Vector Inspector\n(Hybrid vs Fixed-500 + RRF Tester)"]
        UI3["Tab 3: Evaluation Lab\n(Recharts Benchmark Dashboard)"]
        Wake["Wake-Up Banner\n(GET /api/health)"]
    end

    subgraph API["Backend (Render Free Web Service — Python 3.12 + FastAPI)"]
        Ingest["Ingestion Pipeline\nPDF/TXT/MD Parser -> Section-Aware\n& Fixed-500 Chunkers"]
        Retriever["Hybrid Retriever\npgvector Cosine + BM25/FTS\n-> Reciprocal Rank Fusion (k=60)"]
        Analyzer["Grounded RAG Engine\nStrict [Chunk ID] Prompt +\nDeterministic Citation Auditor"]
        Eval["Evaluation Harness\n15-Case Golden Dataset\n(LLM-as-a-Judge + Deterministic)"]
    end

    subgraph Data["Database (Neon Serverless Postgres Free Tier)"]
        PG[("PostgreSQL 16 + pgvector\nHNSW Vector Index + GIN FTS\n• documents\n• document_chunks\n• analysis_sessions\n• rag_eval_runs")]
    end

    subgraph LLM["AI Provider Factory (LangChain Native)"]
        Gemini["Google Gemini Free Tier\n(langchain-google-genai)\nChat + 768-d Embeddings"]
        OpenAI["Optional OpenAI Fallback\n(when OPENAI_API_KEY set)"]
    end

    Wake --> API
    UI1 --> Ingest
    UI1 --> Analyzer
    UI2 --> Retriever
    UI3 --> Eval

    Ingest --> Gemini
    Ingest --> PG
    Retriever <--> PG
    Retriever --> Gemini
    Analyzer --> Retriever
    Analyzer --> Gemini
    Analyzer --> PG
    Eval --> Retriever
    Eval --> Gemini
    Eval --> PG
    Gemini -. Optional Fallback .-> OpenAI
```

---

## Evaluation Benchmark Results (15-Case Golden Dataset)

Benchmarked across **15 curated resume–JD query pairs** (`backend/app/evals/golden_dataset.json`), including **4 adversarial missing-skill edge cases** designed to catch skill hallucinations.

| Strategy & Retrieval Mode | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Citation Accuracy (Det.) | Hallucination Resistance |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Neon `pgvector`):** Fixed 500-char (`dense_only`) | 0.905 | 0.761 | 0.775 | 0.677 | 100.0% | 100.0% (4/4) |
| **Production (Neon `pgvector`):** Hybrid Section-Aware (`hybrid_rrf`) | **0.936** | **0.809** | **0.930** | **0.888** | **100.0%** | **100.0% (4/4)** |
| **Production (Offline CI Gate):** Hybrid Section-Aware (`hybrid_rrf`) | **0.937** | **0.811** | **0.897** | **0.927** | **100.0%** | **100.0% (4/4)** |
| **Delta (Neon Hybrid vs. Fixed-500 Baseline)** | **+3.1%** | **+4.8%** | **+15.5%** | **+21.1%** | **0.0% drift** | **4/4 blocked** |

> Run locally or in CI anytime via `python -m app.evals.run_eval --offline --compare` (offline deterministic CI gate) or `python -m app.evals.run_eval --compare --judge-mode llm_judge` (live Neon `pgvector` + Gemini LLM-as-a-Judge persisted to `rag_eval_runs`).

---

## Data Modeling Schema (Neon Serverless Postgres + `pgvector`)

| Table | Purpose | Key Columns & Indexes |
| --- | --- | --- |
| **`documents`** | Stores raw uploaded/demo resumes & job descriptions | `id (UUID PK)`, `title`, `filename`, `doc_type (resume \| job_description)`, `demo_key (UNIQUE)`, `chunking_strategy`, `raw_text`, `metadata_json (JSONB: sections, extracted_skills)`, `is_demo`, `created_at` |
| **`document_chunks`** | Stores chunked segments for both `hybrid_section_aware` and `fixed_500` strategies | `id (UUID PK)`, `document_id (FK CASCADE)`, `chunk_code (e.g. R-01, JD-02)`, `section`, `chunking_strategy`, `content`, `token_count`, `lexical_keywords (JSONB)`, `embedding (vector(768))` — indexed with **HNSW (`vector_cosine_ops`)** and **GIN (`to_tsvector('english', content)`)** |
| **`analysis_sessions`** | Persists gap-analysis and custom Q&A sessions with full audit telemetry | `id (UUID PK)`, `resume_id (FK)`, `jd_id (FK)`, `query`, `mode`, `answer_markdown`, `match_score`, `matched_skills_json`, `missing_skills_json`, `citations_json`, `citation_accuracy`, `retrieval_latency_ms`, `generation_latency_ms`, `total_tokens`, `provider`, `model` |
| **`rag_eval_runs`** | Persists historical evaluation benchmarks for Recharts trend comparison | `id (UUID PK)`, `run_name`, `strategy`, `retrieval_mode`, `judge_mode`, `dataset_size`, `avg_faithfulness`, `avg_answer_relevancy`, `avg_context_precision`, `avg_context_recall`, `avg_citation_accuracy`, `hallucination_resistance`, `avg_retrieval_latency_ms`, `results_json (JSONB)` |

---

## My Role & Key Architectural Trade-offs

As the sole **AI & Full-Stack Engineer** on VeriHire RAG, I designed the monorepo end-to-end with an emphasis on **measurability, $0 sustainability, and production realism**:

1. **Why Hybrid RRF + Section-Aware Chunking Beat Pure Dense Search (+25% Context Recall):**
   - During initial evaluation runs, my harness caught a subtle real-world chunking bug: splitting on the first `## Summary` header isolated the 2-line candidate name/contact header into its own `R-01` chunk. Whenever a query contained the candidate's name (e.g., *"Maya Lin's Kubernetes experience"*), BM25 ranked that 2-line header #1, pushing out the actual `Skills` chunk and dropping Context Recall to `0.64`.
   - Merging short header preambles into the opening `Summary` section and adding section-intent metadata boosting jumped **Context Recall from `0.64` to `0.927`** and **Context Precision to `0.897`**—a gain I would never have spotted without a golden evaluation dataset.
2. **Dual-Strategy Indexing for Live A/B Transparency:**
   - Every ingested document is indexed under *both* `hybrid_section_aware` and `fixed_500` strategies (~50 KB per document). This stays well under Neon's 1 GB free tier while allowing recruiters to toggle strategies live in the **Chunk & Vector Inspector** and **Evaluation Lab** without re-uploading.
3. **Mitigating Free-Tier Cold Starts & PgBouncer Pitfalls:**
   - Render Free Web Services spin down after 15 minutes of inactivity. Rather than letting visitors hit a cryptic timeout, I added a **Backend Wake-Up Banner** that immediately pings `GET /api/health` on page load with a live timer and automatic data refresh once awake.
   - Neon's `-pooler` endpoint runs PgBouncer in transaction mode, which breaks `asyncpg` prepared statements and session DDL. My database layer automatically strips unsupported `channel_binding` params, sets `statement_cache_size=0` for pooled app traffic, and routes `CREATE EXTENSION` / `CREATE INDEX` DDL over `DATABASE_URL_UNPOOLED`.
4. **Native `langchain-google-genai` vs. OpenAI-Compatible Shims:**
   - Google AI Studio `AQ.` keys fail on OpenAI-compatible `/v1beta/openai` shims. Using the native `langchain-google-genai` SDK with automatic model resolution and an optional `OPENAI_API_KEY` factory fallback keeps Gemini Free Tier working reliably while preserving provider portability.
5. **Measuring Hallucination Resistance Deterministically + via LLM-as-a-Judge:**
   - Four of the 15 golden dataset cases deliberately ask about skills *absent* from a candidate's resume (e.g., Rust/Swift for Elena, PyTorch/LangGraph for David, Kubernetes/Airflow for Maya). Combining regex abstention checks, deterministic `[Chunk ID]` validation, and LLM-as-a-Judge Faithfulness scoring gives fast, repeatable CI gates (`< 2s`, `$0`) plus deep semantic audits on demand.

---

## Project Structure

```text
verihire-rag/
├── .github/workflows/ci-eval.yml   # Pytest + Offline 15-Case Eval Gate + Next.js Build
├── backend/
│   ├── Dockerfile                  # Multi-stage Python 3.12 production container
│   ├── requirements.txt
│   └── app/
│       ├── main.py                 # FastAPI app, CORS, lifespan DB init + demo seeding
│       ├── core/                   # config.py (Neon asyncpg normalizer), database.py, llm.py
│       ├── models/                 # SQLAlchemy pgvector ORM + Pydantic v2 schemas
│       ├── services/
│       │   ├── ingestion/          # PDF/TXT/MD parser, section-aware & fixed-500 chunkers
│       │   ├── rag/                # Hybrid pgvector + BM25 RRF retriever & citation analyzer
│       │   └── demo_seeder.py      # Idempotent 3 resumes + 2 JDs + baseline benchmarks
│       ├── evals/                  # golden_dataset.json (15 cases), metrics.py, evaluator.py, run_eval.py
│       ├── api/                    # health, documents, analysis, evals routers
│       └── tests/                  # Pytest unit & contract tests
├── frontend/
│   ├── vercel.json                 # Vercel Hobby Tier config
│   └── src/
│       ├── app/                    # Next.js 15 App Router shell
│       ├── lib/                    # Typed API client & DTOs
│       └── components/             # WakeUpBanner, CitationDrawer, AnalyzerWorkspace, ChunkInspector, EvalDashboard
├── infrastructure/
│   ├── Dockerfile
│   ├── docker-compose.yml          # One-command local Postgres+pgvector + FastAPI + Next.js
│   ├── render.yaml                 # Render Free Web Service Blueprint
│   └── .env.example                # Documented free API key setup
├── render.yaml                     # Root Render Blueprint for 1-click import
├── GITHUB_PROFILE_SNIPPET.md       # Pinned repo bio, topics, and resume bullets
└── README.md
```

---

## Local Development

### Option A: One-Command Docker Compose
```bash
cp infrastructure/.env.example .env
# Add your free GEMINI_API_KEY in .env
docker compose -f infrastructure/docker-compose.yml up --build
```
- Frontend: `http://localhost:3000`
- Backend Swagger Docs: `http://localhost:8000/docs`

### Option B: Native Local Setup (Neon + Python 3.12 + Node 22)
```bash
# 1. Backend
cd backend
python -m venv .venv
source .venv/bin/activate  # Windows: .\.venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env       # Fill DATABASE_URL (Neon) & GEMINI_API_KEY
uvicorn app.main:app --reload --port 8000

# 2. Frontend (new terminal)
cd frontend
npm install
cp .env.example .env.local # NEXT_PUBLIC_API_URL=http://localhost:8000
npm run dev
```

### Running Tests & Evaluation CLI
```bash
cd backend
pytest -v
python -m app.evals.run_eval --offline --compare
# Or against live Neon pgvector + Gemini LLM-as-a-Judge:
python -m app.evals.run_eval --compare --judge-mode llm_judge
```

---

## Step-by-Step Free Deployment Guide (Under 15 Minutes, $0/mo)

No credit card is required for any service in this stack:

### Step 1: Database — Neon Serverless Postgres (Free Tier: 1 GB Storage, 100 CU-hrs/mo)
1. Create a free project at [neon.tech](https://neon.tech).
2. In the Neon SQL Editor, enable `pgvector`:
   ```sql
   CREATE EXTENSION IF NOT EXISTS vector;
   ```
3. Copy both the **Pooled** (`DATABASE_URL`) and **Direct/Unpooled** (`DATABASE_URL_UNPOOLED`) connection strings.

### Step 2: AI Key — Google Gemini API (Free Tier)
1. Generate a free API key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey).

### Step 3: Backend — Render Free Web Service
1. Push this repository to GitHub (`https://github.com/nenkiti/verihire-rag`).
2. Go to [dashboard.render.com](https://dashboard.render.com) → **New +** → **Blueprint** → select your `verihire-rag` repo (Render auto-detects `render.yaml`).
3. Fill in the secret environment variables:
   - `DATABASE_URL` = your Neon pooled URL
   - `DATABASE_URL_UNPOOLED` = your Neon direct URL
   - `GEMINI_API_KEY` = your Google AI Studio key
   - `CORS_ORIGINS` = `https://your-vercel-domain.vercel.app,http://localhost:3000`
4. Deploy! Verify `https://<your-render-service>.onrender.com/api/health` returns `"status": "ok"`.

### Step 4: Frontend — Vercel Free Hobby Tier
1. Go to [vercel.com/new](https://vercel.com/new) and import `nenkiti/verihire-rag`.
2. Set **Root Directory** to `frontend`.
3. Add environment variable:
   - `NEXT_PUBLIC_API_URL` = `https://<your-render-service>.onrender.com`
4. Click **Deploy**. Update the live URL placeholders at the top of this README and in Render's `CORS_ORIGINS`.

---

## License

MIT License — built to showcase production AI Engineering & Full-Stack craftsmanship on $0 infrastructure.
