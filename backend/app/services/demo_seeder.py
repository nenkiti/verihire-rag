"""Idempotent demo seeder for VeriHire RAG's Recruiter 1-Click Live Demo mode.

Seeds 3 realistic sample resumes, 2 realistic job descriptions, and initial
historical evaluation benchmark runs (Fixed-500 vs Hybrid Section-Aware) so
first-time visitors can explore every tab immediately.
"""

from __future__ import annotations

import logging

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.llm import AIProviderFactory, get_ai_factory
from app.models.db_models import Document, RagEvalRun
from app.services.ingestion.pipeline import ingest_document

logger = logging.getLogger(__name__)

DEMO_DOCUMENTS: list[dict] = [
    {
        "demo_key": "demo_resume_junior_frontend",
        "title": "Maya Lin — Junior Frontend Developer",
        "filename": "maya_lin_junior_frontend_resume.md",
        "doc_type": "resume",
        "candidate_or_role": "Maya Lin (Junior Frontend Developer)",
        "raw_text": """# Maya Lin — Junior Frontend Developer
Location: Austin, TX | GitHub: github.com/mayalin-dev | Portfolio: mayalin.dev

## Summary
Detail-oriented Junior Frontend Developer with 1.5 years of hands-on production experience building accessible, responsive web applications using Next.js, React, TypeScript, and Tailwind CSS. Passionate about design systems, Core Web Vitals optimization, and automated end-to-end UI testing.

## Skills
- Frontend Frameworks: React 19, Next.js 15 (App Router), TypeScript, JavaScript (ES2023), HTML, CSS, Tailwind CSS
- Testing & UI Tooling: Playwright, Jest, Vitest, Storybook, Figma, ESLint
- APIs & Deployment: REST API integration, GraphQL client (Apollo), Vercel, GitHub Actions, Git
- Databases (Basic): SQL fundamentals, Supabase client queries

## Experience
### Frontend Engineer I — BrightCart Commerce (Jun 2024 – Present)
- Built and maintained 28 reusable React and TypeScript UI components documented in Storybook, reducing duplicate styling code by 42% across storefront pages.
- Migrated legacy product listing pages to Next.js App Router with Server Components and Tailwind CSS, improving Largest Contentful Paint (LCP) from 3.4s to 1.6s.
- Authored 65+ Playwright end-to-end checkout tests and Jest unit tests integrated into GitHub Actions CI, catching 11 pre-release regressions.
- Partnered with UX designers in Figma to achieve WCAG 2.1 AA keyboard navigation and screen-reader accessibility across all checkout forms.

### Frontend Engineering Intern — PixelForge Studio (Jan 2024 – May 2024)
- Implemented interactive analytics dashboards consuming REST API endpoints with optimistic UI updates and loading skeletons.
- Deployed marketing and client portal previews on Vercel with automated PR preview environments.

## Projects
### PulseBoard — Real-Time Kanban & Sprint Metrics App
- Built a full-featured Next.js, TypeScript, and Tailwind CSS workspace with drag-and-drop columns, keyboard shortcuts, and Vitest test coverage (89%).
- Consumed public REST APIs and stored user layout preferences in browser storage and Vercel KV.

## Education
- B.S. in Computer Science, University of Texas at Austin (May 2024) — GPA 3.74
- Relevant Coursework: Human-Computer Interaction, Web Engineering, Data Structures & Algorithms, Database Systems
""",
    },
    {
        "demo_key": "demo_resume_mid_backend",
        "title": "David Okafor — Mid-Level Backend & Data Engineer",
        "filename": "david_okafor_backend_data_resume.md",
        "doc_type": "resume",
        "candidate_or_role": "David Okafor (Mid-Level Backend & Data Engineer)",
        "raw_text": """# David Okafor — Mid-Level Backend & Data Engineer
Location: Chicago, IL | GitHub: github.com/dokafor-eng

## Summary
Results-driven Backend & Data Engineer with 4.5 years of experience architecting high-throughput Python/FastAPI microservices, PostgreSQL data models, and reliable batch/streaming ETL pipelines. Proven track record reducing query latency and cloud compute costs on AWS.

## Skills
- Languages: Python, SQL, Bash, Go (working knowledge)
- Backend & APIs: FastAPI, Django, SQLAlchemy, Asyncio, REST API, Microservices, System Design, Pytest
- Data Engineering: PostgreSQL, Redis, Apache Airflow, Kafka, dbt, Snowflake, Pandas, NumPy
- Cloud & DevOps: Docker, AWS (ECS, RDS, S3, Lambda), GitHub Actions, CI/CD, Linux, Prometheus, Grafana

## Experience
### Backend & Data Engineer — LedgerStream Financial (Mar 2023 – Present)
- Designed and scaled async Python FastAPI settlement APIs processing 18,000 requests/minute backed by PostgreSQL and Redis caching, cutting P95 latency from 420ms to 85ms.
- Built 14 production Apache Airflow DAGs and dbt transformation models syncing 60M daily transaction rows from Kafka into Snowflake and PostgreSQL analytics tables.
- Implemented automated data quality checks with Pytest and Great Expectations in GitHub Actions CI/CD, lowering broken pipeline incidents by 68%.
- Optimized slow PostgreSQL queries via composite B-tree and partial indexes, saving $2,400/month in AWS RDS compute spend.

### Software Engineer (Backend) — MetroGrid Logistics (Jul 2021 – Feb 2023)
- Developed containerized Django and FastAPI services using Docker on AWS ECS to track 120,000+ daily freight shipments via REST API webhooks.
- Built real-time shipment delay alerting backed by Redis Streams and Prometheus/Grafana dashboards.
- Mentored 2 junior engineers on SQLAlchemy async patterns, database migrations, and unit testing.

## Projects
### StreamGuard — Real-Time Anomaly Pipeline
- Engineered a Kafka-to-PostgreSQL ingestion pipeline in Python with dead-letter queues, Docker Compose local orchestration, and 94% Pytest coverage.

## Education
- B.S. in Electrical & Computer Engineering, University of Illinois Urbana-Champaign (May 2021)
- AWS Certified Solutions Architect – Associate (2023)
""",
    },
    {
        "demo_key": "demo_resume_ai_engineer",
        "title": "Elena Rostova — Senior AI & RAG Engineer",
        "filename": "elena_rostova_ai_engineer_resume.md",
        "doc_type": "resume",
        "candidate_or_role": "Elena Rostova (Senior AI & RAG Engineer)",
        "raw_text": """# Elena Rostova — Senior AI & RAG Engineer
Location: Seattle, WA | GitHub: github.com/erostova-ai

## Summary
Senior AI & Full-Stack ML Engineer with 6 years of software engineering experience, including 3+ years shipping production Retrieval-Augmented Generation (RAG) systems, LLM evaluation harnesses, and multi-step agentic workflows using Python, FastAPI, LangChain, PostgreSQL/pgvector, and Next.js.

## Skills
- AI & NLP: LangChain, LangGraph, RAG, LLM, Gemini, OpenAI, PyTorch, Transformers, Hugging Face, Prompt Engineering, Evaluation, BM25, Hybrid Search, Vector Database
- Backend & Data: Python, FastAPI, SQLAlchemy, Asyncio, PostgreSQL, pgvector, Redis, SQL, Pytest
- Frontend & Full-Stack: TypeScript, Next.js, React, Tailwind CSS
- Cloud & MLOps: Docker, Kubernetes, AWS (EKS, Bedrock, S3), GitHub Actions, CI/CD, MLflow, Prometheus, Grafana

## Experience
### Senior AI Engineer — Veritas LegalTech AI (Jan 2024 – Present)
- Architected an enterprise contract-review RAG platform using Python, FastAPI, LangChain, and PostgreSQL with pgvector HNSW indexes serving 45,000+ legal documents at sub-180ms retrieval P95.
- Replaced naive fixed-size chunking with section-aware hybrid retrieval combining dense embeddings and BM25 Reciprocal Rank Fusion (RRF), boosting Context Recall from 0.71 to 0.93 and cutting unsupported claims by 61%.
- Built an automated LLM-as-a-Judge evaluation harness (Faithfulness, Answer Relevancy, Citation Accuracy) running in GitHub Actions CI to gate every prompt and retriever release.
- Shipped an interactive Next.js + TypeScript analyst workbench with clickable inline citation badges highlighting exact source clauses.

### Machine Learning Engineer — CloudScale Retail (Aug 2021 – Dec 2023)
- Fine-tuned PyTorch and Hugging Face encoder models for semantic product search, lifting conversion rate by 8.4% across 4M monthly active shoppers.
- Containerized inference microservices with Docker and Kubernetes on AWS EKS with automated canary rollouts and MLflow experiment tracking.
- Collaborated with data teams on Redis feature caching and FastAPI scoring endpoints handling 1,200 QPS.

## Projects
### EvalForge — Open-Source RAG Regression Suite
- Created a lightweight Python evaluation toolkit supporting Gemini and OpenAI judges, golden datasets, and deterministic citation verification (1,100+ GitHub stars).

## Education
- M.S. in Computer Science (Machine Learning Track), University of Washington (2021)
- B.S. in Applied Mathematics, UC San Diego (2019)
""",
    },
    {
        "demo_key": "demo_jd_ai_platform",
        "title": "Senior AI / RAG Platform Engineer — FinTech AI Labs",
        "filename": "jd_senior_ai_rag_platform_engineer.md",
        "doc_type": "job_description",
        "candidate_or_role": "Senior AI / RAG Platform Engineer",
        "raw_text": """# Senior AI / RAG Platform Engineer — FinTech AI Labs
Location: Remote (US) | Compensation: $175,000 – $215,000 + Equity

## Summary
FinTech AI Labs is hiring a Senior AI / RAG Platform Engineer to lead the design of our compliance-grade Retrieval-Augmented Generation platform. You will own document ingestion, hybrid vector/lexical search, grounded citation verification, and automated LLM evaluation pipelines.

## Responsibilities
- Architect and scale production RAG backends using Python, FastAPI, LangChain, and PostgreSQL with pgvector.
- Design section-aware chunking and Hybrid Search (dense vector cosine similarity + BM25 lexical scoring with Reciprocal Rank Fusion) to maximize recall on structured financial and legal documents.
- Enforce strict citation grounding and build automated LLM-as-a-Judge evaluation suites measuring Faithfulness, Answer Relevancy, Context Precision, and Context Recall in CI/CD.
- Deploy and operate containerized AI microservices with Docker, Kubernetes, AWS, and GitHub Actions.

## Requirements
- 4+ years of production software engineering experience with strong proficiency in Python, FastAPI, and SQL/PostgreSQL.
- Proven hands-on experience shipping production RAG systems using LangChain (or LangGraph), Vector Database / pgvector, and Hybrid Search / BM25.
- Deep understanding of LLM Evaluation methodologies, Prompt Engineering, and hallucination mitigation strategies.
- Practical experience with Docker, Kubernetes, AWS, and automated CI/CD testing via GitHub Actions and Pytest.

## Preferred
- Full-stack familiarity with TypeScript and Next.js for internal AI evaluation tools.
- Experience with PyTorch, Hugging Face Transformers, or fine-tuning embedding/reranker models.
- Familiarity with OpenTelemetry distributed tracing for LLM latency profiling.
""",
    },
    {
        "demo_key": "demo_jd_fullstack_data",
        "title": "Full-Stack & Data Platform Engineer — CloudPulse Analytics",
        "filename": "jd_fullstack_data_platform_engineer.md",
        "doc_type": "job_description",
        "candidate_or_role": "Full-Stack & Data Platform Engineer",
        "raw_text": """# Full-Stack & Data Platform Engineer — CloudPulse Analytics
Location: Hybrid (Austin / Chicago / Remote) | Compensation: $135,000 – $165,000

## Summary
CloudPulse Analytics builds real-time operational analytics for SaaS teams. We are looking for a versatile Full-Stack & Data Platform Engineer who can ship polished Next.js/TypeScript customer dashboards while building reliable Python/FastAPI and PostgreSQL data services.

## Responsibilities
- Build responsive, accessible customer-facing analytics views in Next.js, React, TypeScript, and Tailwind CSS.
- Design and maintain async REST API backends in Python and FastAPI backed by PostgreSQL and SQLAlchemy.
- Maintain automated data ingestion jobs, schema migrations, and CI/CD quality gates using Docker and GitHub Actions.
- Collaborate directly with product designers and data analysts to turn customer requirements into end-to-end features.

## Requirements
- 2+ years of experience with TypeScript, React, Next.js, and Tailwind CSS.
- Solid backend development skills in Python, FastAPI, REST API design, and PostgreSQL / SQL optimization.
- Comfort shipping containerized applications with Docker and writing automated tests in GitHub Actions CI/CD.

## Preferred
- Data pipeline experience with Apache Airflow, dbt, or Redis caching.
- Automated UI testing experience with Playwright and Jest.
- Cloud deployment experience on AWS or Vercel.
""",
    },
]


async def seed_demo_data(
    db: AsyncSession,
    *,
    ai_factory: AIProviderFactory | None = None,
    force_eval_seed: bool = False,
) -> dict[str, int]:
    """Idempotently seed demo resumes, JDs, and baseline vs hybrid eval runs."""
    factory = ai_factory or get_ai_factory()
    seeded_docs = 0

    for item in DEMO_DOCUMENTS:
        existing = await db.scalar(
            select(Document).where(Document.demo_key == item["demo_key"])
        )
        if existing is not None:
            continue

        await ingest_document(
            db,
            title=item["title"],
            filename=item["filename"],
            doc_type=item["doc_type"],
            raw_text=item["raw_text"],
            candidate_or_role=item["candidate_or_role"],
            chunking_strategy="hybrid_section_aware",
            file_format="markdown",
            is_demo=True,
            demo_key=item["demo_key"],
            index_both_strategies=True,
            ai_factory=factory,
        )
        seeded_docs += 1

    # Seed historical benchmark comparison runs if none exist yet
    existing_evals = await db.scalar(select(func.count()).select_from(RagEvalRun))
    seeded_evals = 0
    if (existing_evals or 0) == 0 or force_eval_seed:
        from app.evals.evaluator import run_evaluation_suite

        # 1. Baseline: Fixed 500-char + Dense-only retrieval (deterministic fast seed)
        await run_evaluation_suite(
            db,
            run_name="Baseline: Fixed 500-char (Dense Only)",
            strategy="fixed_500",
            retrieval_mode="dense_only",
            judge_mode="deterministic",
            max_cases=15,
            persist=True,
            ai_factory=factory,
        )
        # 2. Hybrid Section-Aware + Hybrid RRF retrieval (deterministic fast seed)
        await run_evaluation_suite(
            db,
            run_name="Production: Hybrid Section-Aware + RRF",
            strategy="hybrid_section_aware",
            retrieval_mode="hybrid_rrf",
            judge_mode="deterministic",
            max_cases=15,
            persist=True,
            ai_factory=factory,
        )
        seeded_evals = 2

    total_resumes = (
        await db.scalar(
            select(func.count())
            .select_from(Document)
            .where(Document.doc_type == "resume")
        )
        or 0
    )
    total_jds = (
        await db.scalar(
            select(func.count())
            .select_from(Document)
            .where(Document.doc_type == "job_description")
        )
        or 0
    )
    total_evals = await db.scalar(select(func.count()).select_from(RagEvalRun)) or 0

    logger.info(
        "Demo seeding complete (newly added: %d docs, %d eval runs | totals: %d resumes, %d JDs, %d eval runs)",
        seeded_docs,
        seeded_evals,
        total_resumes,
        total_jds,
        total_evals,
    )
    return {
        "seeded_docs": seeded_docs,
        "seeded_evals": seeded_evals,
        "total_resumes": int(total_resumes),
        "total_jds": int(total_jds),
        "total_evals": int(total_evals),
    }
