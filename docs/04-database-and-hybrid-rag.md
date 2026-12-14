# 04 — Neon Database Schema & Hybrid Retrieval Engine

> **Navigation:** [Docs Index](README.md) · Prev: [03 — Tech Stack & Tooling](03-tech-stack-and-tooling.md) · Next: [05 — API & Security Spec](05-api-and-security-spec.md)

---

## 1. Entity-Relationship Diagram (Neon Serverless Postgres 16 + `pgvector`)

All ORM models are defined in `backend/app/models/db_models.py` and initialized via `init_db()` in `backend/app/core/database.py`.

```mermaid
erDiagram
    documents ||--o{ document_chunks : "has chunks (CASCADE)"
    documents ||--o{ analysis_sessions : "resume_id (CASCADE)"
    documents ||--o{ analysis_sessions : "jd_id (CASCADE)"

    documents {
        uuid id PK
        varchar title
        varchar filename
        varchar doc_type "IDX: resume | job_description"
        varchar demo_key UK "IDX nullable"
        varchar candidate_or_role
        varchar chunking_strategy
        text raw_text
        int char_count
        int chunk_count
        jsonb metadata_json
        boolean is_demo
        timestamptz created_at
    }

    document_chunks {
        uuid id PK
        uuid document_id FK "IDX CASCADE"
        varchar chunk_code "IDX: R-01, JD-02, RF-01"
        int chunk_index
        varchar section "IDX"
        varchar chunking_strategy "IDX"
        text content "GIN FTS index"
        int token_count
        int char_start
        int char_end
        jsonb lexical_keywords
        jsonb metadata_json
        vector embedding "vector(768) HNSW cosine"
        timestamptz created_at
    }

    analysis_sessions {
        uuid id PK
        uuid resume_id FK "IDX CASCADE"
        uuid jd_id FK "IDX CASCADE"
        text query
        varchar mode "gap_analysis | custom_qa"
        varchar chunking_strategy
        text answer_markdown
        float match_score
        jsonb matched_skills_json
        jsonb missing_skills_json
        jsonb citations_json
        float citation_accuracy
        float retrieval_latency_ms
        float generation_latency_ms
        int total_tokens
        varchar provider
        varchar model
        timestamptz created_at
    }

    rag_eval_runs {
        uuid id PK
        varchar run_name
        varchar strategy "IDX"
        varchar retrieval_mode
        varchar judge_mode
        int dataset_size
        float avg_faithfulness
        float avg_answer_relevancy
        float avg_context_precision
        float avg_context_recall
        float avg_citation_accuracy
        float hallucination_resistance
        float avg_retrieval_latency_ms
        float avg_generation_latency_ms
        int total_tokens
        float estimated_cost_usd
        jsonb results_json
        timestamptz created_at
    }
```

---

## 2. Exact SQL Schema, Indexes & Neon Configuration

### 2.1 `documents` (13 Columns)

| Column | PostgreSQL / SQLAlchemy Type | Nullable | Default | Constraints / Indexes |
| :--- | :--- | :---: | :--- | :--- |
| `id` | `UUID` | No | `uuid.uuid4` | `PRIMARY KEY` |
| `title` | `VARCHAR(255)` | No | — | — |
| `filename` | `VARCHAR(255)` | No | — | — |
| `doc_type` | `VARCHAR(32)` | No | — | `INDEX` (`"resume"` \| `"job_description"`) |
| `demo_key` | `VARCHAR(64)` | Yes | `NULL` | `UNIQUE`, `INDEX` (idempotent demo seeding key) |
| `candidate_or_role` | `VARCHAR(160)` | No | `""` | — |
| `chunking_strategy` | `VARCHAR(64)` | No | `"hybrid_section_aware"` | Primary strategy selected on upload |
| `raw_text` | `TEXT` | No | — | Normalized full document text |
| `char_count` | `INTEGER` | No | `0` | `len(cleaned_text)` |
| `chunk_count` | `INTEGER` | No | `0` | Count of primary strategy chunks |
| `metadata_json` | `JSONB` | No | `{}` | Keys: `file_format`, `detected_sections`, `extracted_skills`, `hybrid_chunk_count`, `fixed_500_chunk_count`, `embedding_model` |
| `is_demo` | `BOOLEAN` | No | `False` | Protects seeded docs from deletion in UI |
| `created_at` | `TIMESTAMPTZ` | No | `utcnow()` | UTC timestamp |

### 2.2 `document_chunks` (14 Columns)

| Column | PostgreSQL / SQLAlchemy Type | Nullable | Default | Constraints / Indexes |
| :--- | :--- | :---: | :--- | :--- |
| `id` | `UUID` | No | `uuid.uuid4` | `PRIMARY KEY` |
| `document_id` | `UUID` | No | — | `FOREIGN KEY (documents.id) ON DELETE CASCADE`, `INDEX` |
| `chunk_code` | `VARCHAR(32)` | No | — | `INDEX` (`R-01..`, `JD-01..`, `RF-01..`, `JDF-01..`) |
| `chunk_index` | `INTEGER` | No | — | 0-based sequential chunk order per strategy |
| `section` | `VARCHAR(64)` | No | — | `INDEX` (canonical section or `"Unsegmented"`) |
| `chunking_strategy` | `VARCHAR(64)` | No | `"hybrid_section_aware"` | `INDEX` (`"hybrid_section_aware"` \| `"fixed_500"`) |
| `content` | `TEXT` | No | — | Indexed by GIN FTS `idx_document_chunks_content_fts` |
| `token_count` | `INTEGER` | No | `0` | `estimate_tokens(content)` (`ceil(len / 4)`) |
| `char_start` | `INTEGER` | No | `0` | Start character offset in `raw_text` |
| `char_end` | `INTEGER` | No | `0` | End character offset in `raw_text` |
| `lexical_keywords` | `JSONB` | No | `[]` | Top 12 frequency-ranked BM25 tokens |
| `metadata_json` | `JSONB` | No | `{}` | Keys: `section`, `skills`, `doc_type`, `strategy` |
| `embedding` | `vector(768)` | No | — | Indexed by HNSW `idx_document_chunks_embedding_hnsw` |
| `created_at` | `TIMESTAMPTZ` | No | `utcnow()` | UTC timestamp |

### 2.3 `analysis_sessions` (18 Columns)

| Column | PostgreSQL / SQLAlchemy Type | Nullable | Default | Constraints / Indexes |
| :--- | :--- | :---: | :--- | :--- |
| `id` | `UUID` | No | `uuid.uuid4` | `PRIMARY KEY` |
| `resume_id` | `UUID` | No | — | `FOREIGN KEY (documents.id) ON DELETE CASCADE`, `INDEX` |
| `jd_id` | `UUID` | No | — | `FOREIGN KEY (documents.id) ON DELETE CASCADE`, `INDEX` |
| `query` | `TEXT` | No | — | User prompt or preset query |
| `mode` | `VARCHAR(32)` | No | `"gap_analysis"` | `"gap_analysis"` \| `"custom_qa"` |
| `chunking_strategy` | `VARCHAR(64)` | No | `"hybrid_section_aware"` | Strategy used during retrieval |
| `answer_markdown` | `TEXT` | No | — | Grounded LLM response containing `[Chunk ID]` tags |
| `match_score` | `DOUBLE PRECISION` | No | `0.0` | Bounded fit score (`12.0`–`98.0`) |
| `matched_skills_json` | `JSONB` | No | `[]` | Serialized `list[CitedSkillItem]` |
| `missing_skills_json` | `JSONB` | No | `[]` | Serialized `list[CitedSkillItem]` |
| `citations_json` | `JSONB` | No | `[]` | Serialized `list[RetrievedChunkDTO]` |
| `citation_accuracy` | `DOUBLE PRECISION` | No | `1.0` | `0.0`–`1.0` deterministic ratio |
| `retrieval_latency_ms` | `DOUBLE PRECISION` | No | `0.0` | Sum of resume + JD retrieval latencies |
| `generation_latency_ms` | `DOUBLE PRECISION` | No | `0.0` | LLM completion latency |
| `total_tokens` | `INTEGER` | No | `0` | Prompt + completion tokens |
| `provider` | `VARCHAR(32)` | No | `"gemini"` | `"gemini"` \| `"openai"` \| `"mock"` |
| `model` | `VARCHAR(64)` | No | `"gemini-2.5-flash"` | Actual resolved model name saved at runtime |
| `created_at` | `TIMESTAMPTZ` | No | `utcnow()` | UTC timestamp |

> **Schema Note:** `analysis_sessions` does not include a `retrieval_mode` column. When `GET /api/analysis/sessions/{session_id}` hydrates a saved session, it populates `retrieval_mode="hybrid_rrf"` by default (`backend/app/api/analysis.py`).

### 2.4 `rag_eval_runs` (18 Columns)

| Column | PostgreSQL / SQLAlchemy Type | Nullable | Default | Constraints / Indexes |
| :--- | :--- | :---: | :--- | :--- |
| `id` | `UUID` | No | `uuid.uuid4` | `PRIMARY KEY` |
| `run_name` | `VARCHAR(160)` | No | — | Human-readable benchmark run label |
| `strategy` | `VARCHAR(64)` | No | — | `INDEX` (`"hybrid_section_aware"` \| `"fixed_500"`) |
| `retrieval_mode` | `VARCHAR(32)` | No | `"hybrid_rrf"` | `"hybrid_rrf"` \| `"dense_only"` \| `"bm25_only"` |
| `judge_mode` | `VARCHAR(32)` | No | `"llm_judge"` | `"llm_judge"` \| `"deterministic"` |
| `dataset_size` | `INTEGER` | No | `15` | Number of golden cases executed (`1`–`15`) |
| `avg_faithfulness` | `DOUBLE PRECISION` | No | `0.0` | Mean Faithfulness (`0.0`–`1.0`) |
| `avg_answer_relevancy` | `DOUBLE PRECISION` | No | `0.0` | Mean Answer Relevancy (`0.0`–`1.0`) |
| `avg_context_precision` | `DOUBLE PRECISION` | No | `0.0` | Mean Rank-Weighted Precision@K (`0.0`–`1.0`) |
| `avg_context_recall` | `DOUBLE PRECISION` | No | `0.0` | Mean Context Recall (`0.0`–`1.0`) |
| `avg_citation_accuracy` | `DOUBLE PRECISION` | No | `0.0` | Mean Deterministic Citation Accuracy (`0.0`–`1.0`) |
| `hallucination_resistance` | `DOUBLE PRECISION` | No | `0.0` | Pass rate across adversarial cases (`0.0`–`1.0`) |
| `avg_retrieval_latency_ms` | `DOUBLE PRECISION` | No | `0.0` | Mean retrieval latency per case (ms) |
| `avg_generation_latency_ms` | `DOUBLE PRECISION` | No | `0.0` | Mean generation latency per case (ms) |
| `total_tokens` | `INTEGER` | No | `0` | Cumulative tokens (generation + LLM judge) |
| `estimated_cost_usd` | `DOUBLE PRECISION` | No | `0.0` | `$0.0` for `gemini`/`mock`; `total_tokens / 1e6 * 0.25` for `openai` |
| `results_json` | `JSONB` | No | `[]` | Array of `EvalCaseResultDTO` objects |
| `created_at` | `TIMESTAMPTZ` | No | `utcnow()` | UTC timestamp |

### 2.5 Extension & Specialized Search Indexes (`init_db()` DDL)

Executed over `DATABASE_URL_UNPOOLED` (`NullPool`) during FastAPI startup (`backend/app/core/database.py`):

```sql
-- 1. Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Create all ORM tables via Base.metadata.create_all

-- 3. GIN Full-Text Search index for PostgreSQL lexical ranking
CREATE INDEX IF NOT EXISTS idx_document_chunks_content_fts
ON document_chunks
USING GIN (to_tsvector('english', content));

-- 4. HNSW approximate nearest-neighbor index for cosine similarity
CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding_hnsw
ON document_chunks
USING hnsw (embedding vector_cosine_ops);
```

### 2.6 Neon Pooler & Branching Policy
- **Runtime Engine (`engine`)**: `pool_size=5`, `max_overflow=5`, `pool_recycle=300`, `pool_pre_ping=True`, `expire_on_commit=False`. `Settings.normalize_asyncpg_url()` enforces `postgresql+asyncpg://`, strips `sslmode` & `channel_binding`, sets `connect_args["ssl"] = "require"` when SSL is requested or `"neon.tech"` is in the host, and sets `connect_args["statement_cache_size"] = 0` when `"-pooler"` is in the host.
- **Branch Policy (`neon.ts`)**: Declares `auth: false` and sets automatic expiration `{ ttl: "7d" }` for newly created non-default Neon development branches.

---

## 3. Section-Aware Chunking vs. Fixed-500 Baseline

Implemented in `backend/app/services/ingestion/chunker.py`.

### 3.1 `hybrid_section_aware` Algorithm
1. **Canonical Heading Detection (`detect_section_heading`)**:
   - Skips empty lines or lines `> 70` characters.
   - Matches lines against 8 compiled regex patterns (`SECTION_PATTERNS`) mapping synonyms to canonical labels:
     `Summary`, `Skills`, `Experience`, `Projects`, `Education`, `Responsibilities`, `Requirements`, `Preferred`.
   - Fallback for Markdown headers (`# ...`): substring matching for `experience`, `skill`, `project`, `education`/`certif`, `responsib`, `require`/`qualif`, `prefer`/`nice to have`, `summary`/`about`.
   - Default opening section is `"Summary"`; completely unstructured text falls back to `"General"`.
2. **Header Preamble Merging (Recall Bug Fix)**:
   - If buffered text precedes the first `Summary` heading (`not sections`), `detected == "Summary"`, and `len(existing_body) < 240`, the preamble (candidate name/location/links) is merged into the `Summary` buffer rather than emitted as a standalone 2-line chunk.
   - *Empirical Impact:* Prevented candidate-name queries (e.g., *"Maya Lin's Kubernetes experience"*) from ranking a 2-line contact chunk #1 in BM25 and pushing out `Skills`, lifting offline Context Recall from `0.64` to `0.927`.
3. **4-Level Recursive Boundary Splitting (`_split_recursive` + `_pack_units`)**:
   - Parameters for `chunk_hybrid_section_aware`: `max_chars = 800`, `overlap = 100`.
   - Splits hierarchically only when `len(section_body) > max_chars`:
     1. Paragraphs (`\n{2,}`)
     2. Lines / bullets (`\n`)
     3. Sentences (`(?<=[.!?])\s+`)
     4. Hard sliding character window (`step = max(100, max_chars - overlap)`)
   - `_pack_units()` greedily packs units up to `max_chars` and carries over the last unit as trailing overlap whenever `overlap > 0` and `len(current[-1]) <= 2 * overlap`.
4. **Section Context Tagging & Code Assignment**:
   - If the section name does not appear in the chunk's first line, prepends `[{sec_name}] ` so both dense embeddings and BM25 retain section identity.
   - Assigns sequential codes `R-01`, `R-02`, ... (`resume`) or `JD-01`, `JD-02`, ... (`job_description`).
5. **Metadata Enrichment**:
   - Extracts matching skills from the 80-item `CANONICAL_SKILLS` list using non-alphanumeric lookaround boundaries `(?<![a-z0-9])<skill>(?![a-z0-9])`.
   - Extracts top 12 frequency-ranked BM25 tokens into `lexical_keywords`.

### 3.2 `fixed_500` Baseline Algorithm
- Fixed sliding character window: `window_size = 500`, `overlap = 50`, `step = max(100, 500 - 50) = 450`.
- Ignores document structure completely: `section = "Unsegmented"`, codes `RF-01..` (`resume`) and `JDF-01..` (`job_description`).
- Receives `0.0` section-intent boost during retrieval.

---

## 4. Hybrid Retrieval Mathematical Specification

Implemented in `backend/app/services/rag/retriever.py`.

### 4.1 Dense Semantic Retrieval (`pgvector` Cosine Similarity)
Chunk and query embeddings are 768-dimensional L2-normalized vectors (`||v||_2 = 1`). PostgreSQL computes cosine similarity using `pgvector`'s cosine distance operator (`<=>`):

$$\text{dense\_score}(q, d) = \text{clamp}\!\left(1.0 - \text{cosine\_distance}(\mathbf{e}_q, \mathbf{e}_d),\ 0.0,\ 1.0\right)$$

The initial SQL query retrieves a bounded candidate pool of size $N_{\text{pool}} = \max(\text{top\_k} \times 8,\ 60)$ ordered by `dense_score DESC`, simultaneously computing PostgreSQL's full-text rank:

$$\text{pg\_fts\_raw}(q, d) = \text{ts\_rank\_cd}\!\left(\text{to\_tsvector}(\text{'english'}, d_{\text{content}}),\ \text{plainto\_tsquery}(\text{'english'}, q)\right)$$

> **Offline CI Dense Fallback (`deterministic_embed`)**: When running offline or without API keys, `llm.py` hashes all regex tokens (`[a-z0-9\+\#\.]{2,}`) and adjacent token bigrams (`tok_i_tok_{i+1}`) via SHA-256 into two signed coordinates (`+1.0/-1.0` and `+0.5/-0.5`) across `768` dimensions, followed by L2 normalization.

### 4.2 Sparse Lexical Retrieval (`BM25Okapi` + PostgreSQL FTS)
1. **Tech-Preserving Tokenizer (`tokenize_for_bm25`)**: Extracts tokens matching `[a-zA-Z0-9][a-zA-Z0-9\+\#\.\-/]{0,30}`, strips outer `.-/`, retains tokens with `len >= 2`, and removes 47 common English/recruiting stopwords (`STOPWORDS`). This preserves tokens like `c++`, `next.js`, `ci/cd`, and `pgvector`.
2. **BM25Okapi + Exact Overlap Boost**: Over the candidate pool corpus $C$, computes:

$$s_{\text{boosted}}(q, d) = \max\!\left(0,\ \text{BM25Okapi}(q, d)\right) + 0.75 \cdot \frac{|T(q) \cap T(d)|}{\max(1, |T(q)|)}$$

$$\text{bm25\_norm}(q, d) = \begin{cases} \dfrac{s_{\text{boosted}}(q, d)}{\max_{d' \in C} s_{\text{boosted}}(q, d')} & \text{if } \max > 0 \\ 0 & \text{otherwise} \end{cases}$$

3. **PostgreSQL FTS Normalization & Composite Sparse Score**:

$$\text{fts\_norm}(q, d) = \begin{cases} \dfrac{\text{pg\_fts\_raw}(q, d)}{\max_{d' \in C} \text{pg\_fts\_raw}(q, d')} & \text{if } \max > 0 \\ 0 & \text{otherwise} \end{cases}$$

$$\text{bm25\_score}(q, d) = \text{round}\!\left(0.75 \cdot \text{bm25\_norm}(q, d) + 0.25 \cdot \text{fts\_norm}(q, d),\ 4\right)$$

### 4.3 Reciprocal Rank Fusion (RRF) & Section-Intent Boosting
Candidates are sorted into two 1-indexed rank lists:
- `dense_rank(d)`: sorted by `(dense_score, bm25_score)` descending.
- `bm25_rank(d)`: sorted by `(bm25_score, dense_score)` descending.

With default parameters $k = 60$, $w_{\text{dense}} = 1.0$, and $w_{\text{sparse}} = 1.0$:

- **`hybrid_rrf` mode:**

$$\text{Score}_{\text{hybrid}}(q, d) = \frac{1.0}{60 + \text{rank}_{\text{dense}}(d)} + \frac{1.0}{60 + \text{rank}_{\text{sparse}}(d)} + B_{\text{section}}(q, d_{\text{section}})$$

- **`dense_only` mode:** $\text{Score}(q, d) = \dfrac{1.0}{60 + \text{rank}_{\text{dense}}(d)}$ (no section boost).
- **`bm25_only` mode:** $\text{Score}(q, d) = \dfrac{1.0}{60 + \text{rank}_{\text{sparse}}(d)}$ (no section boost).

Final ties in `hybrid_rrf` break on `dense_score` descending.

#### Section-Intent Boost Rules ($B_{\text{section}} = +0.0045$ when triggered, else $0.0$)

`Unsegmented`, `General`, and empty sections always receive $0.0$.

| Canonical Section | Trigger Substrings in Lowercased Query (`compute_section_intent_boost`) |
| :--- | :--- |
| `Education` | `education`, `degree`, `university`, `certif`, `b.s.`, `m.s.`, `gpa` |
| `Projects` | `project`, `pulseboard`, `evalforge`, `streamguard`, `open-source`, `portfolio` |
| `Skills` | `skill`, `stack`, `tech`, `language`, `missing`, `gap`, `experience`, `rust`, `kubernetes`, `airflow`, `pytorch`, `langchain` |
| `Experience` | `experience`, `production`, `latency`, `metric`, `scaled`, `built`, `worked`, `result`, `impact` |
| `Requirements` | `requirement`, `must-have`, `qualif`, `gap`, `missing`, `role`, `jd` |
| `Preferred` | `preferred`, `bonus`, `nice to have`, `opentelemetry`, `airflow`, `playwright` |
| `Responsibilities` | `responsib`, `role`, `align`, `platform`, `hybrid search` |

---

## 5. Grounded Skill Matrix & Deterministic Citation Verification

Implemented in `backend/app/services/rag/analyzer.py`.

### 5.1 Balanced Document Retrieval & Query Enrichment
- Splits `top_k` evenly between the candidate resume and target JD: `per_doc_k = max(2, top_k // 2)` (default `top_k = 8` → `4` resume chunks + `4` JD chunks).
- When `mode == "gap_analysis"`, enriches the search query with the JD's `candidate_or_role` and first 10 `extracted_skills`. When `mode == "custom_qa"`, passes the raw user query directly.

### 5.2 Deterministic Skill Matrix & Fit Score
Using `extracted_skills` on both documents and the retrieved chunks:
- Each JD canonical skill present in `resume_skills` becomes a `matched_skills` `CitedSkillItem` linked to up to 2 matching resume chunk codes + up to 2 matching JD chunk codes.
- Each JD canonical skill absent from `resume_skills` becomes a `missing_skills` `CitedSkillItem` linked to the citing JD chunk codes.
- Overall `match_score` blends canonical skill overlap (`72%`) with average dense similarity of the top 4 retrieved resume chunks (`28%`), clamped to `[12.0, 98.0]`:

$$\text{skill\_ratio} = \begin{cases} \dfrac{|\text{matched\_skills}|}{|\text{jd\_skills}|} & \text{if } |\text{jd\_skills}| > 0 \\ 0.5 & \text{otherwise} \end{cases}$$

$$\text{match\_score} = \text{round}\!\left(\min\!\left(98.0,\ \max\!\left(12.0,\ (0.72 \cdot \text{skill\_ratio} + 0.28 \cdot \overline{\text{dense}}_{\text{top-4}}) \times 100\right)\right),\ 1\right)$$

### 5.3 Anti-Hallucination Prompt & Deterministic Citation Auditor
1. **Strict Grounding Prompt (`SYSTEM_PROMPT`, `temperature=0.1`)**:
   - Mandates inline bracketed Chunk IDs on every factual claim, metric, skill match, and gap (preferring separate brackets `[R-02] [JD-03]`).
   - Prohibits inferring or extrapolating skills, years, tools, or degrees not verbatim in context.
   - Explicitly instructs abstention when a queried skill is missing from resume chunks.
   - Enforces a 4-section Markdown structure: **Executive Verdict**, **Verified Strengths & Skill Matches**, **Identified Skill Gaps & Risks**, and **Recommended Interview Probe Questions**.
2. **Deterministic Citation Auditor (`compute_citation_accuracy`)**:
   - Extracts all bracketed citation groups matching:
     ```regex
     \[((?:R|JD|RF|JDF)-\d{2,3}(?:\s*,\s*(?:R|JD|RF|JDF)-\d{2,3})*)\]
     ```
   - Splits individual IDs via `(?:R|JD|RF|JDF)-\d{2,3}` (supporting both `[R-01]` and comma-grouped `[R-01, R-02]`).
   - Validates every extracted code against `valid_chunk_codes = {c.chunk_code for c in combined_chunks}`:

$$\text{citation\_accuracy} = \begin{cases} \text{round}\!\left(\dfrac{|\{\text{valid hits}\}|}{|\{\text{all extracted citations}\}|},\ 4\right) & \text{if citations} > 0 \\ 0.0 & \text{if citations} = 0 \end{cases}$$

   - Returns `(citation_accuracy, unique_ordered_cited_codes, sorted_invalid_codes)`.
   - On the frontend (`AnalyzerWorkspace.tsx`), each tag renders as an interactive button opening `CitationDrawer`: **indigo** for verified resume chunks (`R*`), **emerald** for verified JD chunks (`JD*`), and **rose** with a warning tooltip for any hallucinated/invalid ID.
