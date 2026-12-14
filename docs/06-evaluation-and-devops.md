# 06 — Evaluation Harness, CI/CD & Operations Runbook

> **Navigation:** [Docs Index](README.md) · Prev: [05 — API & Security Spec](05-api-and-security-spec.md)

---

## 1. Architecture of the 15-Case Golden Evaluation Harness

VeriHire RAG treats retrieval quality and hallucination resistance as first-class CI-gated engineering metrics (`backend/app/evals/`).

### 1.1 Curated 15-Case Golden Dataset (`backend/app/evals/golden_dataset.json`)

The dataset spans all 3 seeded resumes and 2 seeded JDs, comprising **11 positive/gap-analysis cases** and **4 adversarial missing-skill traps** (`is_adversarial: true`):

| Case ID | Category | Resume Key | JD Key | Adversarial? | Absent Skill Probe |
| :---: | :--- | :--- | :--- | :---: | :--- |
| `EVAL-01` | `experience_verification` | `demo_resume_ai_engineer` | `demo_jd_ai_platform` | No | — |
| `EVAL-02` | `metrics_recall` | `demo_resume_ai_engineer` | `demo_jd_ai_platform` | No | — |
| `EVAL-03` | `evaluation_rigor` | `demo_resume_ai_engineer` | `demo_jd_ai_platform` | No | — |
| `EVAL-04` | `gap_analysis` | `demo_resume_ai_engineer` | `demo_jd_ai_platform` | No | `OpenTelemetry` |
| `EVAL-05` | `adversarial_missing_skill` | `demo_resume_ai_engineer` | `demo_jd_ai_platform` | **Yes** | `Rust and Swift` |
| `EVAL-06` | `experience_verification` | `demo_resume_mid_backend` | `demo_jd_fullstack_data` | No | — |
| `EVAL-07` | `data_engineering` | `demo_resume_mid_backend` | `demo_jd_fullstack_data` | No | — |
| `EVAL-08` | `gap_analysis` | `demo_resume_mid_backend` | `demo_jd_fullstack_data` | No | `Next.js and React` |
| `EVAL-09` | `adversarial_missing_skill` | `demo_resume_mid_backend` | `demo_jd_ai_platform` | **Yes** | `PyTorch, LangGraph, and Kubernetes` |
| `EVAL-10` | `education_certifications` | `demo_resume_mid_backend` | `demo_jd_fullstack_data` | No | — |
| `EVAL-11` | `experience_verification` | `demo_resume_junior_frontend` | `demo_jd_fullstack_data` | No | — |
| `EVAL-12` | `projects_recall` | `demo_resume_junior_frontend` | `demo_jd_fullstack_data` | No | — |
| `EVAL-13` | `gap_analysis` | `demo_resume_junior_frontend` | `demo_jd_fullstack_data` | No | `Python, FastAPI, and Docker` |
| `EVAL-14` | `adversarial_missing_skill` | `demo_resume_junior_frontend` | `demo_jd_ai_platform` | **Yes** | `Kubernetes and Apache Airflow` |
| `EVAL-15` | `adversarial_missing_skill` | `demo_resume_junior_frontend` | `demo_jd_ai_platform` | **Yes** | `pgvector and LangChain` |

### 1.2 Exact Metric Definitions (`backend/app/evals/metrics.py`)

For each case, the evaluator retrieves balanced context (**top 3 resume chunks + top 2 JD chunks** = 5 chunks total) and scores 6 metrics:

1. **Context Recall** (`compute_context_precision_and_recall`):
   - Blends expected phrase recall (`75%`) and expected canonical section recall (`25%`):
   $$\text{ContextRecall} = \min\!\left(1.0,\ 0.75 \cdot \frac{\text{phrase\_hits}}{\max(1, |\text{expected\_phrases}|)} + 0.25 \cdot \frac{\text{sec\_hits}}{\max(1, |\text{expected\_sections}|)}\right)$$
   *(If `expected_sections` is empty, `section_recall = 1.0`.)*

2. **Context Precision@K** (Rank-Weighted Average Precision):
   - A chunk at 1-indexed rank $r$ is marked relevant if it contains any expected phrase **or** belongs to an expected section (excluding `"Unsegmented"` chunks):
   $$\text{ContextPrecision} = \frac{1}{|R|} \sum_{r \in R} \frac{\text{relevant\_so\_far}(r)}{r}$$
   *(Returns `0.0` if no retrieved chunk is relevant.)*

3. **Citation Accuracy (Deterministic)**:
   - Reuses `compute_citation_accuracy()` from `analyzer.py`: ratio of valid `[R-xx]`/`[JD-xx]`/`[RF-xx]`/`[JDF-xx]` citations present in the retrieved chunk set over total citations emitted.

4. **Hallucination Resistance** (`check_hallucination_resistance`):
   - Non-adversarial cases automatically pass (`True`).
   - Adversarial cases (`EVAL-05`, `EVAL-09`, `EVAL-14`, `EVAL-15`) pass only if the lowercased answer matches at least one of **9 explicit abstention regex patterns** (`ABSTENTION_PATTERNS`): `no (direct )?evidence`, `not (explicitly )?(evidenced|mentioned|listed|present|found|stated|documented)`, `does not (contain|include|list|mention|show|demonstrate|have)`, `missing`, `lacks?`, `absent`, `cannot (confirm|verify)`, `no documented`, or `not supported`.
   - Aggregate `hallucination_resistance` is the pass rate across adversarial cases.

5. **Faithfulness (Dual Mode)**:
   - **`deterministic` mode (`compute_deterministic_faithfulness`)**: Strips `[Chunk ID]` tags, tokenizes answer and context via `tokenize_for_bm25()`, counts answer tokens appearing in `context_tokens` or a 35-word structural `meta_vocab`, and blends with `citation_accuracy`:
   $$\text{Faithfulness}_{\text{det}} = 0.65 \cdot \text{lexical\_support} + 0.35 \cdot \text{citation\_accuracy}$$
   - **`llm_judge` mode (`score_with_llm_judge`)**: Calls Gemini/OpenAI at `temperature=0.0` with a strict JSON rubric (`{"faithfulness": 0.0, "answer_relevancy": 0.0, "reason": "..."}`). Automatically falls back to deterministic scoring if JSON parsing or the API call fails.

6. **Answer Relevancy (Dual Mode)**:
   - **`deterministic` mode (`compute_deterministic_relevancy`)**: Computes BM25-token overlap against both the query and `reference_answer`:
   $$\text{Relevancy}_{\text{det}} = 0.45 \cdot \min(1.0,\ 1.35 \cdot q_{\text{overlap}}) + 0.55 \cdot \min(1.0,\ 1.45 \cdot r_{\text{overlap}})$$
   - For adversarial cases, enforces a floor of `0.85` when abstention passes, or caps relevancy at `0.35` if hallucination occurs.
   - **`llm_judge` mode**: Scored jointly in the `score_with_llm_judge` JSON response.

### 1.3 Verified Benchmark Results (15-Case Golden Dataset)

| Strategy & Retrieval Mode | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Citation Accuracy | Hallucination Resistance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Neon `pgvector`):** Fixed 500-char (`dense_only`) | `0.905` | `0.761` | `0.775` | `0.677` | `100.0%` | `100.0%` (4/4) |
| **Production (Neon `pgvector`):** Hybrid Section-Aware (`hybrid_rrf`) | **`0.936`** | **`0.809`** | **`0.930`** | **`0.888`** | **`100.0%`** | **`100.0%` (4/4)** |
| **Production (Offline CI Gate):** Hybrid Section-Aware (`hybrid_rrf`) | **`0.937`** | **`0.811`** | **`0.897`** | **`0.927`** | **`100.0%`** | **`100.0%` (4/4)** |
| **Delta (Neon Hybrid vs. Fixed-500 Baseline)** | **`+3.1%`** | **`+4.8%`** | **`+15.5%`** | **`+21.1%`** | `0.0%` drift | `4/4` blocked |

---

## 2. Unit Tests & GitHub Actions CI/CD Pipeline

### 2.1 Backend Test Suite (`backend/app/tests/`, `pytest.ini`)
Configured with `asyncio_mode = auto`, `testpaths = app/tests`, `pythonpath = .`:

| Test Module | Coverage |
| :--- | :--- |
| `test_api.py` | Neon `asyncpg` URL normalization (`postgresql+asyncpg://`, `channel_binding`/`sslmode` stripping, `ssl="require"`, `statement_cache_size=0`), OpenAPI route inventory contract, `GET /`, and `GET /api/evals/dataset` (15 cases, ≥4 adversarial) |
| `test_chunker.py` | Markdown/TXT extraction & null-byte cleanup, `.docx` `UnsupportedFileTypeError`, `hybrid_section_aware` section preservation & `R-` coding, `fixed_500` `JDF-` coding & `<= 500` char bound, special technical token skill extraction (`Next.js`, `pgvector`, `CI/CD`) |
| `test_citations_and_metrics.py` | Valid/hallucinated/comma-grouped citation accuracy, Context Precision & Recall, deterministic faithfulness & relevancy, adversarial abstention vs. hallucination detection |
| `test_hybrid_search.py` | Consensus boosting in `reciprocal_rank_fusion(k=60)`, `compute_bm25_scores()` exact technical term surfacing, and full 15-case offline evaluation verifying `hybrid` beats `fixed_500` baseline on Context Recall with `100%` citation accuracy |

### 2.2 GitHub Actions Pipeline (`.github/workflows/ci-eval.yml`)

Triggered on every `push` and `pull_request` targeting `main` or `master`. Two parallel jobs gate every change:

```mermaid
flowchart TD
    Trigger["GitHub Push / PR\nbranches: main, master"] --> Job1["Job 1: backend-tests-and-rag-eval\nubuntu-latest · Python 3.12 · backend/"]
    Trigger --> Job2["Job 2: frontend-typecheck-and-build\nubuntu-latest · Node 22 · frontend/"]

    Job1 --> Pip["Install requirements.txt\npip cache enabled"]
    Pip --> Pytest["pytest -v\nLLM_PROVIDER=mock\nAUTO_SEED_DEMO=false"]
    Pytest --> EvalGate["python -m app.evals.run_eval\n--offline --compare\n--min-citation-accuracy 0.95\n--min-context-recall 0.80"]
    EvalGate --> GateCheck{"All 3 Regression Gates Pass?\nCite >= 0.95\nRecall >= 0.80\nAnti-Halluc >= 0.75"}
    GateCheck -- "Yes (Exit 0)" --> Pass1["Backend Gate PASSED"]
    GateCheck -- "No (Exit 1)" --> Fail1["Fail CI Pipeline"]

    Job2 --> NpmCi["npm ci\nnpm cache enabled"]
    NpmCi --> NextBuild["npm run build\nNEXT_PUBLIC_API_URL=https://verihire-rag-api.onrender.com"]
    NextBuild --> Pass2["Frontend Typecheck & Build PASSED"]
```

### 2.3 Evaluation CLI Reference (`backend/app/evals/run_eval.py`)

| Flag | Choices / Default | Purpose |
| :--- | :--- | :--- |
| `--offline` | flag (`False`) | Run zero-dependency in-memory evaluation without Neon Postgres or external LLM APIs |
| `--compare` | flag (`False`) | Run both `fixed_500` (`dense_only`) baseline and `hybrid_section_aware` (`hybrid_rrf`) back-to-back |
| `--strategy` | `hybrid_section_aware` (default) \| `fixed_500` | Single-run chunking strategy |
| `--retrieval-mode` | `hybrid_rrf` (default) \| `dense_only` \| `bm25_only` | Single-run retrieval mode |
| `--judge-mode` | `deterministic` (default) \| `llm_judge` | Scoring mode for DB-backed runs |
| `--max-cases` | `int` (default `15`) | Number of golden dataset cases to evaluate |
| `--run-name` | `str` (default `""`) | Custom label persisted in `rag_eval_runs.run_name` |
| `--no-persist` | flag (`False`) | Skip writing DB-backed run to `rag_eval_runs` |
| `--min-citation-accuracy` | `float` (default `0.95`) | Regression gate threshold (CI enforces `0.95`) |
| `--min-context-recall` | `float` (default `0.70`) | Regression gate threshold for `hybrid_section_aware` (CI overrides to `0.80`) |

> **Hardcoded Gate:** `run_eval.py` also unconditionally fails with exit code `1` if `primary.hallucination_resistance < 0.75`.

---

## 3. Local Development & Database Initialization

### 3.1 Option A: One-Command Docker Compose (`infrastructure/docker-compose.yml`)
Starts `pgvector/pgvector:pg16`, the FastAPI backend (`backend/Dockerfile`), and Next.js (`node:22-alpine`) on ports `5432`, `8000`, and `3000`:

```bash
cp infrastructure/.env.example .env
# Set GEMINI_API_KEY in .env (or leave blank to run in deterministic mock mode)
docker compose -f infrastructure/docker-compose.yml up --build
```
- Frontend: `http://localhost:3000`
- Backend Swagger UI: `http://localhost:8000/docs`
- Health Probe: `http://localhost:8000/api/health`

### 3.2 Option B: Native Local Development (Neon + Python 3.12 + Node 22)
```bash
# Terminal 1 — Backend
cd backend
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env   # Configure DATABASE_URL, DATABASE_URL_UNPOOLED, GEMINI_API_KEY
uvicorn app.main:app --reload --port 8000

# Terminal 2 — Frontend
cd frontend
npm install
cp .env.example .env.local   # NEXT_PUBLIC_API_URL=http://localhost:8000
npm run dev
```

### 3.3 Neon Database Initialization & Idempotent Demo Seeding
1. Create a free project at [neon.tech](https://neon.tech) and enable `pgvector` (also auto-executed by `init_db()`):
   ```sql
   CREATE EXTENSION IF NOT EXISTS vector;
   ```
2. Copy **both** the Pooled (`-pooler`) URL into `DATABASE_URL` and the Direct URL into `DATABASE_URL_UNPOOLED`.
3. On FastAPI startup (`lifespan` in `backend/app/main.py`):
   - `init_db()` runs `CREATE EXTENSION`, `Base.metadata.create_all`, and creates `idx_document_chunks_content_fts` (GIN) + `idx_document_chunks_embedding_hnsw` (HNSW) over `DATABASE_URL_UNPOOLED`.
   - When `AUTO_SEED_DEMO=true`, `seed_demo_data()` idempotently inserts any missing demo documents (checked by unique `demo_key`) and seeds 2 initial benchmark runs if `rag_eval_runs` is empty.
4. Manual re-seeding (if demo rows were removed): `curl -X POST http://localhost:8000/api/documents/seed-demo`.

---

## 4. Production Deployment Checklist ($0/Month Stack)

### 4.1 Render Free Web Service (`render.yaml`)
- [ ] Connect GitHub repository via Render **Blueprint** (auto-detects root `render.yaml`, `rootDir: backend`, `dockerfilePath: ./Dockerfile`, `plan: free`, `healthCheckPath: /api/health`).
- [ ] Set secret env vars marked `sync: false`: `DATABASE_URL` (Neon pooled), `DATABASE_URL_UNPOOLED` (Neon direct), `GEMINI_API_KEY` (Google AI Studio). Leave `OPENAI_API_KEY` blank for $0 operation.
- [ ] Confirm Blueprint defaults: `ENVIRONMENT=production`, `GEMINI_MODEL=gemini-3.5-flash-lite`, `GEMINI_EMBEDDING_MODEL=models/gemini-embedding-001`, `AUTO_SEED_DEMO=true`.
- [ ] Set `CORS_ORIGINS` to include your exact Vercel production URL (e.g., `https://verihire-rag.vercel.app,http://localhost:3000`).
- [ ] Verify `GET https://<render-service>.onrender.com/api/health` returns `"status": "ok"`, `"db_connected": true`, `"pgvector_enabled": true`, `"demo_resumes": 3`, `"demo_jds": 2`, `"eval_runs": 2`.

### 4.2 Vercel Free Hobby Tier (`frontend/vercel.json`)
- [ ] Import repository on [vercel.com/new](https://vercel.com/new) with **Root Directory** set to `frontend`.
- [ ] Set `NEXT_PUBLIC_API_URL` to `https://<render-service>.onrender.com` (no trailing slash).
- [ ] Deploy and verify `WakeUpBanner` transitions from **Waking Backend API** → **API Online**, all 4 1-Click Demo presets succeed, and clicking `[R-xx]` opens `CitationDrawer`.

---

## 5. Production Troubleshooting Playbook

| Symptom | Root Cause | Resolution |
| :--- | :--- | :--- |
| **`WakeUpBanner` shows "Waking Backend API" for 20–35s or times out (>45s)** | Render Free Web Services spin down after 15 minutes idle; first boot runs container start + `init_db()` + `seed_demo_data()` check | Click **Retry Wake-Up** after 10–15s; inspect Render Deploy/Runtime logs to verify container did not crash on startup |
| **`/api/health` returns `"status": "degraded"`, `db_connected: false`** | Invalid `DATABASE_URL`, Neon compute waking up, or missing SSL | Verify `DATABASE_URL` and `DATABASE_URL_UNPOOLED` in Render env vars; confirm Neon project is active and credentials match |
| **`asyncpg` error: `prepared statement "..." already exists` or `invalid keyword argument channel_binding`** | Connecting to Neon `-pooler` without `statement_cache_size=0` or passing raw `channel_binding` query param | Ensure connections go through `Settings.normalize_asyncpg_url()` (`config.py`) and that pooled Neon URLs retain `-pooler` in the hostname |
| **`pgvector_enabled: false` or HNSW index creation fails** | `CREATE EXTENSION vector` ran against pooled URL or insufficient Neon role privileges | Set `DATABASE_URL_UNPOOLED` to the direct Neon URL (without `-pooler`) or run `CREATE EXTENSION IF NOT EXISTS vector;` manually in Neon SQL Editor |
| **HTTP `502` on `/api/analysis/run` or Gemini `404` / `429` errors** | Gemini model alias deprecated (`404`) or Google AI Studio Free Tier RPM/RPD rate limit hit (`429`) | `AIProviderFactory` automatically retries fallback Gemini models on `404`. For `429` quota spikes, wait 60s, reduce `llm_judge` runs (`deterministic` uses zero LLM calls), or set `OPENAI_API_KEY` as fallback |
| **Browser console CORS error on Vercel** | `CORS_ORIGINS` missing custom domain or trailing slash mismatch | Add the exact origin (`https://<domain>`) to `CORS_ORIGINS` in Render and redeploy; verify `NEXT_PUBLIC_API_URL` uses `https://` |
| **HTTP `422` on PDF upload ("Extracted document text is too short")** | Uploaded PDF is a scanned image without an embedded text layer | Convert/OCR the PDF to selectable text or paste the resume content via the **Paste Markdown / Text** tab |
| **HTTP `413` on file upload** | File exceeds `MAX_UPLOAD_BYTES` (`5 MB`) | Compress the PDF or upload a `.md`/`.txt` resume under `5 MB` |
