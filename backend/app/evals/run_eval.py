"""CLI entrypoint for VeriHire RAG automated evaluation suite.

Usage:
  python -m app.evals.run_eval --offline --compare
  python -m app.evals.run_eval --strategy hybrid_section_aware --retrieval-mode hybrid_rrf --judge-mode llm_judge
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from app.evals.evaluator import run_evaluation_suite, run_offline_evaluation
from app.models.schemas import EvalRunResponse


def _print_summary(runs: list[EvalRunResponse]) -> None:
    print("\n=== VeriHire RAG Evaluation Benchmark Summary ===")
    header = (
        f"{'Run Name':<42} | {'Faith':>6} | {'Relev':>6} | {'CtxP':>6} | "
        f"{'CtxR':>6} | {'Cite%':>6} | {'AntiHal':>7} | {'RetMs':>6}"
    )
    print(header)
    print("-" * len(header))
    for r in runs:
        print(
            f"{r.run_name[:42]:<42} | "
            f"{r.avg_faithfulness:>6.3f} | "
            f"{r.avg_answer_relevancy:>6.3f} | "
            f"{r.avg_context_precision:>6.3f} | "
            f"{r.avg_context_recall:>6.3f} | "
            f"{r.avg_citation_accuracy * 100:>5.1f}% | "
            f"{r.hallucination_resistance * 100:>6.1f}% | "
            f"{r.avg_retrieval_latency_ms:>6.1f}"
        )
    print()


async def _run_db_eval(args: argparse.Namespace) -> list[EvalRunResponse]:
    from app.core.database import AsyncSessionLocal, init_db
    from app.services.demo_seeder import seed_demo_data

    await init_db()
    async with AsyncSessionLocal() as db:
        await seed_demo_data(db)
        runs: list[EvalRunResponse] = []
        if args.compare:
            runs.append(
                await run_evaluation_suite(
                    db,
                    run_name="CLI Baseline: Fixed 500-char (Dense Only)",
                    strategy="fixed_500",
                    retrieval_mode="dense_only",
                    judge_mode=args.judge_mode,
                    max_cases=args.max_cases,
                    persist=not args.no_persist,
                )
            )
            runs.append(
                await run_evaluation_suite(
                    db,
                    run_name="CLI Production: Hybrid Section-Aware + RRF",
                    strategy="hybrid_section_aware",
                    retrieval_mode="hybrid_rrf",
                    judge_mode=args.judge_mode,
                    max_cases=args.max_cases,
                    persist=not args.no_persist,
                )
            )
        else:
            runs.append(
                await run_evaluation_suite(
                    db,
                    run_name=args.run_name,
                    strategy=args.strategy,
                    retrieval_mode=args.retrieval_mode,
                    judge_mode=args.judge_mode,
                    max_cases=args.max_cases,
                    persist=not args.no_persist,
                )
            )
        return runs


def main() -> int:
    parser = argparse.ArgumentParser(description="VeriHire RAG Evaluation CLI")
    parser.add_argument(
        "--strategy",
        choices=["hybrid_section_aware", "fixed_500"],
        default="hybrid_section_aware",
    )
    parser.add_argument(
        "--retrieval-mode",
        choices=["hybrid_rrf", "dense_only", "bm25_only"],
        default="hybrid_rrf",
    )
    parser.add_argument(
        "--judge-mode",
        choices=["deterministic", "llm_judge"],
        default="deterministic",
    )
    parser.add_argument("--max-cases", type=int, default=15)
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run zero-dependency deterministic benchmark without Postgres/LLM API calls (ideal for CI).",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run both Fixed-500 Dense baseline and Hybrid Section-Aware RRF for side-by-side comparison.",
    )
    parser.add_argument("--no-persist", action="store_true")
    parser.add_argument(
        "--min-citation-accuracy",
        type=float,
        default=0.95,
        help="CI quality gate minimum citation accuracy (0.0-1.0).",
    )
    parser.add_argument(
        "--min-context-recall",
        type=float,
        default=0.70,
        help="CI quality gate minimum context recall for hybrid strategy.",
    )
    args = parser.parse_args()

    if args.offline:
        runs: list[EvalRunResponse] = []
        if args.compare:
            runs.append(
                run_offline_evaluation(
                    strategy="fixed_500",
                    retrieval_mode="dense_only",
                    max_cases=args.max_cases,
                )
            )
            runs.append(
                run_offline_evaluation(
                    strategy="hybrid_section_aware",
                    retrieval_mode="hybrid_rrf",
                    max_cases=args.max_cases,
                )
            )
        else:
            runs.append(
                run_offline_evaluation(
                    strategy=args.strategy,
                    retrieval_mode=args.retrieval_mode,
                    max_cases=args.max_cases,
                )
            )
    else:
        runs = asyncio.run(_run_db_eval(args))

    _print_summary(runs)

    # Regression gate on the primary (last) run
    primary = runs[-1]
    if primary.avg_citation_accuracy < args.min_citation_accuracy:
        print(
            f"FAILED quality gate: Citation Accuracy {primary.avg_citation_accuracy:.3f} "
            f"< {args.min_citation_accuracy:.3f}",
            file=sys.stderr,
        )
        return 1
    if (
        primary.strategy == "hybrid_section_aware"
        and primary.avg_context_recall < args.min_context_recall
    ):
        print(
            f"FAILED quality gate: Context Recall {primary.avg_context_recall:.3f} "
            f"< {args.min_context_recall:.3f}",
            file=sys.stderr,
        )
        return 1
    if primary.hallucination_resistance < 0.75:
        print(
            f"FAILED quality gate: Hallucination Resistance {primary.hallucination_resistance:.3f} < 0.75",
            file=sys.stderr,
        )
        return 1

    print("PASSED all RAG evaluation regression gates.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
