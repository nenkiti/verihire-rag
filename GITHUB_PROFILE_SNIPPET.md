# GitHub Profile Optimization Snippet — VeriHire RAG

Copy and paste the blocks below to turn **VeriHire RAG** into a high-impact pinned showcase repository on your GitHub profile.

---

## 1. Pinned Repository Description (GitHub "About" Box — 157 chars)

```text
Production-grade $0 RAG Resume & JD Analyzer: Next.js 15, FastAPI, LangChain (Gemini), Neon pgvector + BM25 RRF hybrid search, grounded citations & eval lab.
```

---

## 2. Recommended GitHub Repository Topics

Copy these comma-separated tags into **Repository Settings → About → Topics**:

```text
rag, retrieval-augmented-generation, pgvector, hybrid-search, bm25, llm-evaluation, langchain, gemini, fastapi, nextjs, typescript, postgresql, neon, ai-engineering, fullstack
```

---

## 3. Main GitHub Profile README (`README.md`) Portfolio Block

```markdown
### Featured AI Engineering Project

- **[VeriHire RAG — AI Resume & Job Description Analyzer + Eval Harness](https://github.com/nenkiti/verihire-rag)**
  - Architected a 100% free-to-host full-stack RAG system (**Next.js 15 + FastAPI + LangChain/Gemini + Neon Serverless Postgres `pgvector`**) featuring a 1-Click Recruiter Live Demo and Render cold-start wake-up resilience.
  - Engineered **Section-Aware Hybrid Retrieval** fusing `pgvector` HNSW cosine similarity with BM25/PostgreSQL FTS via **Reciprocal Rank Fusion (RRF)**, lifting Context Recall by **+20–25%** over naive Fixed-500 dense chunking while enforcing **100% deterministic `[Chunk ID]` citation grounding**.
  - Built an automated **15-case Golden Evaluation Harness** (Faithfulness, Answer Relevancy, Context Precision/Recall, Citation Accuracy, and adversarial missing-skill hallucination tests) persisted in PostgreSQL (`rag_eval_runs`) with Recharts comparison dashboards and GitHub Actions CI regression gates.
```

---

## 4. Resume Bullet Points (2–3 High-Signal Lines)

```text
VeriHire RAG | Python, FastAPI, LangChain (Gemini), PostgreSQL/pgvector, Next.js 15, Docker, GitHub Actions
• Engineered a production RAG resume-vs-JD analyzer using section-aware chunking and Hybrid Search (pgvector HNSW cosine + BM25 Reciprocal Rank Fusion), achieving 100% verified inline [Chunk ID] citation accuracy and boosting Context Recall by 20%+ over naive fixed-window retrieval.
• Built an automated 15-case RAG evaluation harness (LLM-as-a-Judge + deterministic grounding + adversarial hallucination checks) persisted in Neon Postgres with interactive Recharts benchmark comparisons and GitHub Actions CI regression gates—hosted end-to-end on $0 free-tier infrastructure (Vercel, Render, Neon, Gemini).
```
