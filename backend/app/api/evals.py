"""Evaluation Lab endpoints for triggering benchmarks and reading historical runs."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.evals.evaluator import load_golden_dataset, run_evaluation_suite
from app.models.db_models import RagEvalRun
from app.models.schemas import EvalCaseResultDTO, EvalRunRequest, EvalRunResponse

router = APIRouter(prefix="/api/evals", tags=["Evaluation Lab"])


def _row_to_response(row: RagEvalRun) -> EvalRunResponse:
    return EvalRunResponse(
        id=row.id,
        run_name=row.run_name,
        strategy=row.strategy,
        retrieval_mode=row.retrieval_mode,
        judge_mode=row.judge_mode,
        dataset_size=row.dataset_size,
        avg_faithfulness=row.avg_faithfulness,
        avg_answer_relevancy=row.avg_answer_relevancy,
        avg_context_precision=row.avg_context_precision,
        avg_context_recall=row.avg_context_recall,
        avg_citation_accuracy=row.avg_citation_accuracy,
        hallucination_resistance=row.hallucination_resistance,
        avg_retrieval_latency_ms=row.avg_retrieval_latency_ms,
        avg_generation_latency_ms=row.avg_generation_latency_ms,
        total_tokens=row.total_tokens,
        estimated_cost_usd=row.estimated_cost_usd,
        results=[
            EvalCaseResultDTO.model_validate(item)
            for item in (row.results_json or [])
        ],
        created_at=row.created_at,
    )


@router.get("/dataset")
async def get_golden_dataset() -> list[dict]:
    """Return the 15-case curated golden evaluation dataset."""
    return load_golden_dataset()


@router.get("/runs", response_model=list[EvalRunResponse])
async def list_eval_runs(
    limit: int = Query(default=20, ge=1, le=50),
    db: AsyncSession = Depends(get_db),
) -> list[EvalRunResponse]:
    """Return historical benchmark runs from `rag_eval_runs` ordered newest first."""
    rows = (
        await db.scalars(
            select(RagEvalRun).order_by(RagEvalRun.created_at.desc()).limit(limit)
        )
    ).all()
    return [_row_to_response(r) for r in rows]


@router.get("/runs/{run_id}", response_model=EvalRunResponse)
async def get_eval_run(
    run_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
) -> EvalRunResponse:
    """Return detailed per-case results for a single evaluation run."""
    row = await db.scalar(select(RagEvalRun).where(RagEvalRun.id == run_id))
    if not row:
        raise HTTPException(status_code=404, detail="Evaluation run not found.")
    return _row_to_response(row)


@router.post("/run", response_model=EvalRunResponse, status_code=201)
async def trigger_eval_run(
    payload: EvalRunRequest,
    db: AsyncSession = Depends(get_db),
) -> EvalRunResponse:
    """Execute the automated evaluation harness and persist results to `rag_eval_runs`."""
    try:
        return await run_evaluation_suite(
            db,
            run_name=payload.run_name,
            strategy=payload.strategy,
            retrieval_mode=payload.retrieval_mode,
            judge_mode=payload.judge_mode,
            max_cases=payload.max_cases,
            persist=True,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Evaluation run failed: {exc}"
        ) from exc
