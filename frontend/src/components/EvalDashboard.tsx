"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  FlaskConical,
  Loader2,
  Play,
  ShieldAlert,
  TrendingUp,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { api } from "@/lib/api";
import type {
  ChunkingStrategy,
  EvalRunResponse,
  JudgeMode,
  RetrievalMode,
} from "@/lib/types";

export function EvalDashboard() {
  const [runs, setRuns] = useState<EvalRunResponse[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string>("");
  const [loading, setLoading] = useState(true);
  const [runningEval, setRunningEval] = useState(false);
  const [error, setError] = useState("");

  // Trigger form state
  const [strategy, setStrategy] = useState<ChunkingStrategy>("hybrid_section_aware");
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>("hybrid_rrf");
  const [judgeMode, setJudgeMode] = useState<JudgeMode>("deterministic");
  const [maxCases, setMaxCases] = useState<number>(15);

  const loadRuns = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const data = await api.listEvalRuns();
      setRuns(data);
      if (data.length > 0) {
        setSelectedRunId((prev) => prev || data[0].id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load eval runs");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadRuns();
  }, [loadRuns]);

  const handleRunEval = async () => {
    setRunningEval(true);
    setError("");
    try {
      const created = await api.triggerEvalRun({
        strategy,
        retrieval_mode: retrievalMode,
        judge_mode: judgeMode,
        max_cases: maxCases,
      });
      setRuns((prev) => [created, ...prev]);
      setSelectedRunId(created.id);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Evaluation harness run failed"
      );
    } finally {
      setRunningEval(false);
    }
  };

  const activeRun = useMemo(
    () => runs.find((r) => r.id === selectedRunId) || runs[0] || null,
    [runs, selectedRunId]
  );

  // Latest Hybrid vs latest Fixed-500 comparison data for Recharts Grouped BarChart
  const comparisonData = useMemo(() => {
    const latestHybrid = runs.find(
      (r) => r.strategy === "hybrid_section_aware"
    );
    const latestFixed = runs.find((r) => r.strategy === "fixed_500");

    const pct = (v?: number) => (v !== undefined ? Number((v * 100).toFixed(1)) : 0);

    return [
      {
        metric: "Faithfulness",
        "Fixed 500-char": pct(latestFixed?.avg_faithfulness),
        "Hybrid Section-Aware": pct(latestHybrid?.avg_faithfulness),
      },
      {
        metric: "Relevancy",
        "Fixed 500-char": pct(latestFixed?.avg_answer_relevancy),
        "Hybrid Section-Aware": pct(latestHybrid?.avg_answer_relevancy),
      },
      {
        metric: "Ctx Precision",
        "Fixed 500-char": pct(latestFixed?.avg_context_precision),
        "Hybrid Section-Aware": pct(latestHybrid?.avg_context_precision),
      },
      {
        metric: "Ctx Recall",
        "Fixed 500-char": pct(latestFixed?.avg_context_recall),
        "Hybrid Section-Aware": pct(latestHybrid?.avg_context_recall),
      },
      {
        metric: "Citation Acc",
        "Fixed 500-char": pct(latestFixed?.avg_citation_accuracy),
        "Hybrid Section-Aware": pct(latestHybrid?.avg_citation_accuracy),
      },
      {
        metric: "Anti-Halluc.",
        "Fixed 500-char": pct(latestFixed?.hallucination_resistance),
        "Hybrid Section-Aware": pct(latestHybrid?.hallucination_resistance),
      },
    ];
  }, [runs]);

  const trendData = useMemo(() => {
    return [...runs]
      .reverse()
      .slice(-10)
      .map((r, idx) => ({
        label: `#${idx + 1} ${r.strategy === "hybrid_section_aware" ? "Hybrid" : "Fixed"}`,
        Faithfulness: Number((r.avg_faithfulness * 100).toFixed(1)),
        ContextRecall: Number((r.avg_context_recall * 100).toFixed(1)),
        CitationAcc: Number((r.avg_citation_accuracy * 100).toFixed(1)),
      }));
  }, [runs]);

  return (
    <div className="space-y-6">
      {/* Evaluation Trigger Console */}
      <section className="rounded-2xl border border-indigo-500/30 bg-slate-900/75 p-5 shadow-lg">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <FlaskConical className="h-5 w-5 text-indigo-400" />
            <div>
              <h2 className="text-sm font-semibold text-white">
                Automated RAG Evaluation Lab (15-Case Golden Dataset)
              </h2>
              <p className="text-xs text-slate-400">
                Benchmark chunking &amp; retrieval strategies with adversarial
                missing-skill checks and persist every run to PostgreSQL{" "}
                <code className="text-indigo-300">rag_eval_runs</code>.
              </p>
            </div>
          </div>
          <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 font-mono text-[11px] text-emerald-300">
            CLI: python -m app.evals.run_eval
          </span>
        </div>

        <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
          <div>
            <label className="mb-1 block text-xs text-slate-400">
              Chunking Strategy
            </label>
            <select
              value={strategy}
              onChange={(e) => setStrategy(e.target.value as ChunkingStrategy)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
            >
              <option value="hybrid_section_aware">Hybrid Section-Aware</option>
              <option value="fixed_500">Baseline: Fixed 500-char</option>
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs text-slate-400">
              Retrieval Mode
            </label>
            <select
              value={retrievalMode}
              onChange={(e) =>
                setRetrievalMode(e.target.value as RetrievalMode)
              }
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
            >
              <option value="hybrid_rrf">Hybrid RRF (Dense + BM25)</option>
              <option value="dense_only">Dense Vector Only</option>
              <option value="bm25_only">BM25 Lexical Only</option>
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs text-slate-400">
              Judge Mode
            </label>
            <select
              value={judgeMode}
              onChange={(e) => setJudgeMode(e.target.value as JudgeMode)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
            >
              <option value="deterministic">
                Deterministic Grounding (Fast)
              </option>
              <option value="llm_judge">Gemini LLM-as-a-Judge (Live)</option>
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs text-slate-400">
              Golden Cases
            </label>
            <select
              value={maxCases}
              onChange={(e) => setMaxCases(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
            >
              <option value={15}>All 15 Cases (incl. 4 Adversarial)</option>
              <option value={6}>Quick Sample (6 Cases)</option>
            </select>
          </div>

          <div className="flex items-end">
            <button
              type="button"
              disabled={runningEval}
              onClick={handleRunEval}
              className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-indigo-500 disabled:opacity-50"
            >
              {runningEval ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Evaluating...
                </>
              ) : (
                <>
                  <Play className="h-4 w-4" />
                  Run Benchmark
                </>
              )}
            </button>
          </div>
        </div>

        {error && (
          <div className="mt-3 flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
            <AlertTriangle className="h-4 w-4 text-rose-400" />
            <span>{error}</span>
          </div>
        )}
      </section>

      {loading ? (
        <div className="flex items-center justify-center rounded-2xl border border-slate-800 bg-slate-900/50 py-16 text-sm text-slate-400">
          <Loader2 className="mr-2 h-5 w-5 animate-spin text-indigo-400" />
          Loading historical benchmark runs...
        </div>
      ) : (
        <>
          {/* Charts Row */}
          <div className="grid gap-6 lg:grid-cols-2">
            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
              <div className="mb-4 flex items-center justify-between">
                <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
                  <BarChart3 className="h-4 w-4 text-indigo-400" />
                  Fixed 500-char vs. Hybrid Section-Aware (%)
                </h3>
                <span className="text-[11px] text-slate-400">
                  Latest persisted runs
                </span>
              </div>
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={comparisonData}
                    margin={{ top: 8, right: 12, left: -12, bottom: 0 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis
                      dataKey="metric"
                      tick={{ fill: "#94a3b8", fontSize: 11 }}
                    />
                    <YAxis
                      domain={[0, 100]}
                      tick={{ fill: "#94a3b8", fontSize: 11 }}
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0f172a",
                        borderColor: "#334155",
                        borderRadius: "8px",
                        fontSize: "12px",
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: "12px" }} />
                    <Bar
                      dataKey="Fixed 500-char"
                      fill="#f59e0b"
                      radius={[4, 4, 0, 0]}
                    />
                    <Bar
                      dataKey="Hybrid Section-Aware"
                      fill="#6366f1"
                      radius={[4, 4, 0, 0]}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
              <div className="mb-4 flex items-center justify-between">
                <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
                  <TrendingUp className="h-4 w-4 text-emerald-400" />
                  Historical Benchmark Progression (rag_eval_runs)
                </h3>
                <span className="text-[11px] text-slate-400">
                  {runs.length} saved runs
                </span>
              </div>
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart
                    data={trendData}
                    margin={{ top: 8, right: 12, left: -12, bottom: 0 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis
                      dataKey="label"
                      tick={{ fill: "#94a3b8", fontSize: 11 }}
                    />
                    <YAxis
                      domain={[0, 100]}
                      tick={{ fill: "#94a3b8", fontSize: 11 }}
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0f172a",
                        borderColor: "#334155",
                        borderRadius: "8px",
                        fontSize: "12px",
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: "12px" }} />
                    <Line
                      type="monotone"
                      dataKey="Faithfulness"
                      stroke="#6366f1"
                      strokeWidth={2}
                      dot={{ r: 4 }}
                    />
                    <Line
                      type="monotone"
                      dataKey="ContextRecall"
                      stroke="#10b981"
                      strokeWidth={2}
                      dot={{ r: 4 }}
                    />
                    <Line
                      type="monotone"
                      dataKey="CitationAcc"
                      stroke="#22d3ee"
                      strokeWidth={2}
                      dot={{ r: 4 }}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Historical Runs Selector + Selected Run KPI Strip */}
          <section className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h3 className="text-sm font-semibold text-white">
                Inspect Saved Evaluation Run
              </h3>
              <select
                value={activeRun?.id || ""}
                onChange={(e) => setSelectedRunId(e.target.value)}
                className="max-w-md rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-white"
              >
                {runs.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.run_name} ({r.dataset_size} cases · CtxR{" "}
                    {(r.avg_context_recall * 100).toFixed(1)}%)
                  </option>
                ))}
              </select>
            </div>

            {activeRun && (
              <>
                <div className="mt-4 grid gap-3 sm:grid-cols-3 lg:grid-cols-6">
                  {[
                    {
                      label: "Faithfulness",
                      val: `${(activeRun.avg_faithfulness * 100).toFixed(1)}%`,
                      accent: "text-indigo-300",
                    },
                    {
                      label: "Answer Relevancy",
                      val: `${(activeRun.avg_answer_relevancy * 100).toFixed(1)}%`,
                      accent: "text-cyan-300",
                    },
                    {
                      label: "Context Precision",
                      val: `${(activeRun.avg_context_precision * 100).toFixed(1)}%`,
                      accent: "text-emerald-300",
                    },
                    {
                      label: "Context Recall",
                      val: `${(activeRun.avg_context_recall * 100).toFixed(1)}%`,
                      accent: "text-emerald-400",
                    },
                    {
                      label: "Citation Accuracy",
                      val: `${(activeRun.avg_citation_accuracy * 100).toFixed(1)}%`,
                      accent: "text-white",
                    },
                    {
                      label: "Avg Retrieval",
                      val: `${activeRun.avg_retrieval_latency_ms.toFixed(0)}ms`,
                      accent: "text-amber-300",
                    },
                  ].map((kpi) => (
                    <div
                      key={kpi.label}
                      className="rounded-xl border border-slate-800 bg-slate-950/70 p-3"
                    >
                      <div className="text-[11px] text-slate-400">
                        {kpi.label}
                      </div>
                      <div
                        className={`mt-1 font-mono text-xl font-bold ${kpi.accent}`}
                      >
                        {kpi.val}
                      </div>
                    </div>
                  ))}
                </div>

                {/* Per-Case Breakdown Table */}
                <div className="mt-5 overflow-x-auto rounded-xl border border-slate-800">
                  <table className="min-w-full divide-y divide-slate-800 text-left text-xs">
                    <thead className="bg-slate-950/90 text-[11px] uppercase tracking-wider text-slate-400">
                      <tr>
                        <th className="px-3 py-2.5">Case</th>
                        <th className="px-3 py-2.5">Query</th>
                        <th className="px-3 py-2.5">Faith</th>
                        <th className="px-3 py-2.5">Relev</th>
                        <th className="px-3 py-2.5">Ctx P/R</th>
                        <th className="px-3 py-2.5">Cite%</th>
                        <th className="px-3 py-2.5">Guard</th>
                        <th className="px-3 py-2.5">Latency</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/80 bg-slate-900/40">
                      {activeRun.results.map((row) => (
                        <tr key={row.case_id} className="hover:bg-slate-800/40">
                          <td className="whitespace-nowrap px-3 py-2.5 font-mono font-semibold text-indigo-300">
                            <div>{row.case_id}</div>
                            {row.is_adversarial && (
                              <span className="mt-0.5 inline-flex items-center gap-0.5 rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px] text-amber-300">
                                <ShieldAlert className="h-2.5 w-2.5" />
                                Adversarial
                              </span>
                            )}
                          </td>
                          <td className="max-w-xs px-3 py-2.5 text-slate-200">
                            <div className="line-clamp-2">{row.query}</div>
                            <div className="mt-1 flex flex-wrap gap-1">
                              {row.cited_codes.map((c) => (
                                <span
                                  key={c}
                                  className="rounded bg-slate-800 px-1 py-0.5 font-mono text-[10px] text-slate-300"
                                >
                                  [{c}]
                                </span>
                              ))}
                            </div>
                          </td>
                          <td className="whitespace-nowrap px-3 py-2.5 font-mono text-slate-200">
                            {row.faithfulness.toFixed(2)}
                          </td>
                          <td className="whitespace-nowrap px-3 py-2.5 font-mono text-slate-200">
                            {row.answer_relevancy.toFixed(2)}
                          </td>
                          <td className="whitespace-nowrap px-3 py-2.5 font-mono text-emerald-300">
                            {row.context_precision.toFixed(2)} /{" "}
                            {row.context_recall.toFixed(2)}
                          </td>
                          <td className="whitespace-nowrap px-3 py-2.5 font-mono text-cyan-300">
                            {(row.citation_accuracy * 100).toFixed(0)}%
                          </td>
                          <td className="whitespace-nowrap px-3 py-2.5">
                            {row.hallucination_passed ? (
                              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2 py-0.5 text-[11px] font-medium text-emerald-300">
                                <CheckCircle2 className="h-3 w-3" />
                                Pass
                              </span>
                            ) : (
                              <span className="inline-flex items-center gap-1 rounded-full bg-rose-500/15 px-2 py-0.5 text-[11px] font-medium text-rose-300">
                                <AlertTriangle className="h-3 w-3" />
                                Drift
                              </span>
                            )}
                          </td>
                          <td className="whitespace-nowrap px-3 py-2.5 font-mono text-slate-400">
                            {row.retrieval_latency_ms.toFixed(0)}ms
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </section>
        </>
      )}
    </div>
  );
}
