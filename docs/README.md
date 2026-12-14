# VeriHire RAG — Software Engineering Documentation Suite

> **System Version:** `1.0.0` (`VeriHire RAG API`)  
> **Architecture Profile:** $0/month Free-Tier Full-Stack RAG Platform (`Next.js 15` + `FastAPI` + `Neon Serverless Postgres / pgvector` + `Google Gemini` + `GitHub Actions`)  
> **Source Verification:** Every endpoint, table column, index, algorithm, dependency version, and CI threshold in this suite is verified directly against the `verihire-rag` repository source code.

---

## Documentation Map

| # | Document | Focus Area | Primary Audience |
| :---: | :--- | :--- | :--- |
| **01** | [Requirements & PRD](01-requirements-and-prd.md) | Problem statement, target personas, Functional Requirements (`FR-01`–`FR-12`), Non-Functional Requirements (`NFR-01`–`NFR-07`), and scope boundaries | Product Managers, Recruiters, Hiring Managers, Tech Leads |
| **02** | [System Architecture & Data Flow](02-system-architecture.md) | End-to-end architecture diagram, 4 sequence diagrams (wake-up, ingestion, hybrid RAG, evaluation), component decomposition, and ADRs (`ADR-001`–`ADR-007`) | Principal / Staff Engineers, AI Systems Architects |
| **03** | [Tech Stack & Tooling Specification](03-tech-stack-and-tooling.md) | Complete versioned inventory from `frontend/package.json`, `backend/requirements.txt`, root `package.json`, Dockerfiles, and trade-off matrices | Full-Stack Engineers, AI Engineers, Platform Engineers |
| **04** | [Neon Database Schema & Hybrid RAG Engine](04-database-and-hybrid-rag.md) | Entity-Relationship diagram, exact SQL/ORM schema & HNSW/GIN indexes, section-aware chunking, dense + BM25/FTS RRF math, and citation verification | Backend Engineers, Search/RAG Engineers, DBAs |
| **05** | [API Contract, Security & Secrets Management](05-api-and-security-spec.md) | Complete reference for all 16 FastAPI endpoints, Pydantic v2 schemas, CORS & API key isolation, security hardening checklist, and secrets rotation runbook | Frontend/Backend Engineers, Security Reviewers |
| **06** | [Evaluation Harness, CI/CD & Operations Runbook](06-evaluation-and-devops.md) | 15-case Golden Dataset & metric formulas, GitHub Actions CI gates (`ci-eval.yml`), local Docker/native setup, Render/Vercel deployment, and troubleshooting | AI/ML Engineers, SREs, DevOps Engineers |

---

## Recommended Reading Paths

- **New Engineering Onboarding:** Start with [01-requirements-and-prd.md](01-requirements-and-prd.md) → [02-system-architecture.md](02-system-architecture.md) → [03-tech-stack-and-tooling.md](03-tech-stack-and-tooling.md), then run locally via [06-evaluation-and-devops.md](06-evaluation-and-devops.md).
- **RAG Quality & Retrieval Tuning:** Read [04-database-and-hybrid-rag.md](04-database-and-hybrid-rag.md) alongside the evaluation metric definitions and regression gates in [06-evaluation-and-devops.md](06-evaluation-and-devops.md).
- **API Integration & Production Security Review:** Inspect [05-api-and-security-spec.md](05-api-and-security-spec.md) and the Neon/Render deployment topology in [02-system-architecture.md](02-system-architecture.md).

---

## System Snapshot

| Subsystem | Runtime / Host | Key Source Entrypoints | Default Local / Prod URL |
| :--- | :--- | :--- | :--- |
| **Frontend UI** | Next.js `15.3.8` / React `^19.1.0` on Vercel Hobby | `frontend/src/app/page.tsx`, `frontend/src/lib/api.ts`, `frontend/src/components/` | `http://localhost:3000` / Vercel deployment |
| **Backend API** | FastAPI `0.115.12` / Python `3.12` on Render Free Docker | `backend/app/main.py`, `backend/app/api/`, `backend/app/services/` | `http://localhost:8000` (`/docs`, `/api/health`) |
| **Database & Vectors** | PostgreSQL `16` + `pgvector` on Neon Serverless Postgres Free Tier | `backend/app/core/database.py`, `backend/app/models/db_models.py`, `neon.ts` | `DATABASE_URL` (pooled) + `DATABASE_URL_UNPOOLED` (DDL) |
| **LLM & Embeddings** | `langchain-google-genai` (Gemini Free Tier) + OpenAI/Mock fallbacks | `backend/app/core/llm.py`, `backend/app/core/config.py` | Render Blueprint: `gemini-3.5-flash-lite` + `models/gemini-embedding-001` (`768`-d) |
| **CI / Regression Gate** | GitHub Actions (`ubuntu-latest`, Python `3.12` + Node `22`) | `.github/workflows/ci-eval.yml`, `backend/app/evals/run_eval.py` | Triggered on `push` / `pull_request` to `main` & `master` |

---

## Quick Verification Commands

```bash
# Backend unit & contract tests (mock provider, no DB required)
cd backend
LLM_PROVIDER=mock AUTO_SEED_DEMO=false pytest -v

# Offline 15-case Golden Evaluation regression gate (Fixed-500 vs. Hybrid RRF)
LLM_PROVIDER=mock python -m app.evals.run_eval --offline --compare --min-citation-accuracy 0.95 --min-context-recall 0.80

# Live Neon pgvector + Gemini LLM-as-a-Judge benchmark (persisted to rag_eval_runs)
python -m app.evals.run_eval --compare --judge-mode llm_judge

# Frontend TypeScript check & production build
cd ../frontend
npm run build
```
