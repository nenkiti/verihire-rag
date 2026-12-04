"use client";

import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Database,
  Loader2,
  RefreshCw,
} from "lucide-react";

import { api, API_BASE_URL } from "@/lib/api";
import type { HealthResponse } from "@/lib/types";

interface WakeUpBannerProps {
  onReady?: (health: HealthResponse) => void;
}

export function WakeUpBanner({ onReady }: WakeUpBannerProps) {
  const [status, setStatus] = useState<"waking" | "online" | "degraded" | "error">(
    "waking"
  );
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string>("");
  const [elapsed, setElapsed] = useState<number>(0);

  const checkHealth = useCallback(async () => {
    setStatus("waking");
    setErrorMsg("");
    setElapsed(0);
    try {
      const data = await api.getHealth();
      setHealth(data);
      setStatus(data.status === "ok" ? "online" : "degraded");
      onReady?.(data);
    } catch (err) {
      setStatus("error");
      setErrorMsg(
        err instanceof Error ? err.message : "Could not reach FastAPI backend"
      );
    }
  }, [onReady]);

  useEffect(() => {
    checkHealth();
  }, [checkHealth]);

  useEffect(() => {
    if (status !== "waking") return;
    const interval = setInterval(() => {
      setElapsed((prev) => prev + 1);
    }, 1000);
    return () => clearInterval(interval);
  }, [status]);

  if (status === "waking") {
    return (
      <div className="border-b border-amber-500/30 bg-amber-500/10 px-4 py-2.5 text-xs text-amber-200">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <Loader2 className="h-4 w-4 animate-spin text-amber-400" />
            <span>
              <strong className="font-semibold text-amber-100">
                Waking Backend API ({elapsed}s)
              </strong>{" "}
              — Pinging <code className="rounded bg-amber-950/60 px-1.5 py-0.5">{API_BASE_URL}/api/health</code>.
              Render Free Web Services spin down after 15 min of inactivity; cold start typically takes 15–35s.
            </span>
          </div>
          <span className="rounded-full border border-amber-500/30 bg-amber-950/50 px-2.5 py-0.5 font-mono text-[11px] text-amber-300">
            $0 Free Tier Cold-Start Guard
          </span>
        </div>
      </div>
    );
  }

  if (status === "error") {
    return (
      <div className="border-b border-rose-500/30 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-200">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 text-rose-400" />
            <span>
              <strong className="font-semibold text-rose-100">
                Backend API Unreachable
              </strong>{" "}
              — {errorMsg} ({API_BASE_URL})
            </span>
          </div>
          <button
            onClick={checkHealth}
            className="inline-flex items-center gap-1.5 rounded-md border border-rose-400/40 bg-rose-500/20 px-2.5 py-1 text-xs font-medium text-rose-100 transition hover:bg-rose-500/30"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Retry Wake-Up
          </button>
        </div>
      </div>
    );
  }

  const isHealthy = status === "online";

  return (
    <div
      className={`border-b px-4 py-2 text-xs ${
        isHealthy
          ? "border-emerald-500/20 bg-emerald-950/25 text-emerald-200"
          : "border-amber-500/30 bg-amber-950/30 text-amber-200"
      }`}
    >
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-3">
          <span className="inline-flex items-center gap-1.5 font-medium">
            {isHealthy ? (
              <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
            ) : (
              <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />
            )}
            <span>API {isHealthy ? "Online" : "Degraded"}</span>
          </span>
          <span className="hidden text-slate-600 sm:inline">|</span>
          <span className="inline-flex items-center gap-1 text-slate-300">
            <Database className="h-3.5 w-3.5 text-cyan-400" />
            Neon Postgres + pgvector {health?.pgvector_enabled ? "Ready" : "Off"}
          </span>
          <span className="hidden text-slate-600 sm:inline">|</span>
          <span className="inline-flex items-center gap-1 text-slate-300">
            <Cpu className="h-3.5 w-3.5 text-indigo-400" />
            <span className="uppercase">{health?.ai_provider}</span>:{" "}
            <code className="font-mono text-[11px] text-indigo-300">
              {health?.chat_model}
            </code>
          </span>
          <span className="hidden text-slate-600 md:inline">|</span>
          <span className="hidden items-center gap-1 text-slate-400 md:inline-flex">
            <Activity className="h-3.5 w-3.5 text-emerald-400" />
            {health?.demo_resumes ?? 0} Resumes · {health?.demo_jds ?? 0} JDs ·{" "}
            {health?.eval_runs ?? 0} Eval Runs
          </span>
        </div>
        <button
          onClick={checkHealth}
          className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-900/70 px-2 py-0.5 text-[11px] text-slate-300 transition hover:border-slate-500 hover:text-white"
          title="Re-check API health"
        >
          <RefreshCw className="h-3 w-3" />
          Ping
        </button>
      </div>
    </div>
  );
}
