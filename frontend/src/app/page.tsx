"use client";

import { useCallback, useEffect, useState } from "react";
import {
  BarChart3,
  Database,
  ExternalLink,
  FileSearch,
  ShieldCheck,
} from "lucide-react";

import { AnalyzerWorkspace } from "@/components/AnalyzerWorkspace";
import { ChunkInspector } from "@/components/ChunkInspector";
import { EvalDashboard } from "@/components/EvalDashboard";
import { WakeUpBanner } from "@/components/WakeUpBanner";
import { api, API_BASE_URL } from "@/lib/api";
import type { DocumentSummary } from "@/lib/types";

type ActiveTab = "analyzer" | "inspector" | "evals";

export default function HomePage() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("analyzer");
  const [documents, setDocuments] = useState<DocumentSummary[]>([]);

  const refreshDocuments = useCallback(async () => {
    try {
      const docs = await api.listDocuments();
      setDocuments(docs);
    } catch {
      // Handled gracefully by WakeUpBanner retry flow
    }
  }, []);

  useEffect(() => {
    refreshDocuments();
  }, [refreshDocuments]);

  const tabs: {
    id: ActiveTab;
    label: string;
    subtitle: string;
    icon: typeof FileSearch;
  }[] = [
    {
      id: "analyzer",
      label: "Analyzer Workspace",
      subtitle: "Grounded Citations & Gap Analysis",
      icon: FileSearch,
    },
    {
      id: "inspector",
      label: "Chunk & Vector Inspector",
      subtitle: "pgvector + BM25 RRF Debugger",
      icon: Database,
    },
    {
      id: "evals",
      label: "Evaluation Lab",
      subtitle: "15-Case Golden Benchmarks",
      icon: BarChart3,
    },
  ];

  return (
    <div className="flex min-h-screen flex-col bg-[#090d16] text-slate-100">
      <WakeUpBanner onReady={refreshDocuments} />

      {/* Top Navigation Header */}
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-[#090d16]/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500 via-indigo-600 to-cyan-500 shadow-lg shadow-indigo-500/20">
              <ShieldCheck className="h-5 w-5 text-white" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-lg font-bold tracking-tight text-white">
                  VeriHire RAG
                </h1>
                <span className="rounded-full border border-indigo-400/30 bg-indigo-500/15 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-indigo-300">
                  $0 Free-Tier Stack
                </span>
              </div>
              <p className="text-xs text-slate-400">
                Hybrid pgvector + BM25 Resume Analyzer · Grounded [Chunk ID]
                Citations · Real-Time Eval Harness
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 text-xs">
            <a
              href={`${API_BASE_URL}/docs`}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 font-medium text-slate-200 transition hover:border-indigo-400 hover:text-white"
            >
              Swagger API Docs
              <ExternalLink className="h-3.5 w-3.5 text-slate-400" />
            </a>
          </div>
        </div>

        {/* 3-Tab Switcher */}
        <div className="mx-auto max-w-7xl px-4 sm:px-6">
          <nav className="-mb-px flex gap-2 overflow-x-auto" aria-label="Tabs">
            {tabs.map((tab) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`group flex items-center gap-2.5 whitespace-nowrap border-b-2 px-4 py-3 text-left transition ${
                    isActive
                      ? "border-indigo-400 text-white"
                      : "border-transparent text-slate-400 hover:border-slate-700 hover:text-slate-200"
                  }`}
                >
                  <Icon
                    className={`h-4 w-4 ${
                      isActive
                        ? "text-indigo-400"
                        : "text-slate-500 group-hover:text-slate-300"
                    }`}
                  />
                  <div>
                    <div className="text-xs font-semibold">{tab.label}</div>
                    <div className="hidden text-[10px] text-slate-500 sm:block">
                      {tab.subtitle}
                    </div>
                  </div>
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      {/* Active Workspace View */}
      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6">
        {activeTab === "analyzer" && (
          <AnalyzerWorkspace
            documents={documents}
            onDocumentsChanged={refreshDocuments}
          />
        )}
        {activeTab === "inspector" && (
          <ChunkInspector
            documents={documents}
            onDocumentsChanged={refreshDocuments}
          />
        )}
        {activeTab === "evals" && <EvalDashboard />}
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-800/80 bg-slate-950/60 py-4 text-center text-xs text-slate-500">
        VeriHire RAG · Built with Next.js 15, FastAPI, LangChain (Gemini), Neon
        Serverless Postgres + pgvector, and Recharts · 100% Free-to-Host
      </footer>
    </div>
  );
}
