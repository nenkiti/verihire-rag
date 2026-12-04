"use client";

import { FileText, Layers, Sparkles, X } from "lucide-react";

import type { RetrievedChunkDTO } from "@/lib/types";

interface CitationDrawerProps {
  open: boolean;
  selectedCode: string | null;
  citations: RetrievedChunkDTO[];
  onSelectCode: (code: string) => void;
  onClose: () => void;
}

export function CitationDrawer({
  open,
  selectedCode,
  citations,
  onSelectCode,
  onClose,
}: CitationDrawerProps) {
  if (!open) return null;

  const activeChunk =
    citations.find((c) => c.chunk_code === selectedCode) || citations[0];

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-slate-950/70 backdrop-blur-sm">
      <div
        className="fixed inset-0"
        onClick={onClose}
        aria-hidden="true"
      />
      <aside className="relative z-10 flex h-full w-full max-w-xl flex-col border-l border-slate-800 bg-[#0d1320] shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-800 px-5 py-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-500/20 text-indigo-300">
              <FileText className="h-4 w-4" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-white">
                Grounded Source Inspector
              </h3>
              <p className="text-xs text-slate-400">
                Verified retrieved chunk & Hybrid RRF scoring telemetry
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-white"
            aria-label="Close citation drawer"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Citation Switcher Pills */}
        <div className="border-b border-slate-800/80 bg-slate-900/50 px-5 py-3">
          <div className="mb-1.5 text-[11px] font-medium uppercase tracking-wider text-slate-400">
            Retrieved Context Chunks ({citations.length})
          </div>
          <div className="flex flex-wrap gap-1.5">
            {citations.map((chunk) => {
              const isSelected = activeChunk?.chunk_code === chunk.chunk_code;
              const isResume = chunk.doc_type === "resume";
              return (
                <button
                  key={chunk.chunk_id}
                  onClick={() => onSelectCode(chunk.chunk_code)}
                  className={`rounded-md border px-2 py-1 font-mono text-xs font-medium transition ${
                    isSelected
                      ? isResume
                        ? "border-indigo-400 bg-indigo-500/25 text-indigo-100 ring-1 ring-indigo-400/50"
                        : "border-emerald-400 bg-emerald-500/25 text-emerald-100 ring-1 ring-emerald-400/50"
                      : "border-slate-700/80 bg-slate-900 text-slate-300 hover:border-slate-500"
                  }`}
                >
                  [{chunk.chunk_code}]
                </button>
              );
            })}
          </div>
        </div>

        {activeChunk ? (
          <div className="flex-1 space-y-5 overflow-y-auto p-5">
            {/* Document & Section Metadata */}
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span
                  className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                    activeChunk.doc_type === "resume"
                      ? "bg-indigo-500/20 text-indigo-300"
                      : "bg-emerald-500/20 text-emerald-300"
                  }`}
                >
                  {activeChunk.doc_type === "resume"
                    ? "Candidate Resume"
                    : "Target Job Description"}
                </span>
                <span className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-800/80 px-2 py-0.5 text-xs text-slate-200">
                  <Layers className="h-3 w-3 text-cyan-400" />
                  Section: {activeChunk.section}
                </span>
              </div>
              <h4 className="mt-2.5 text-sm font-semibold text-white">
                {activeChunk.document_title}
              </h4>
              <div className="mt-1 font-mono text-[11px] text-slate-400">
                Chunk Code: [{activeChunk.chunk_code}] · Tokens:{" "}
                {activeChunk.token_count}
              </div>
            </div>

            {/* Hybrid RRF Retrieval Scores */}
            <div className="grid grid-cols-3 gap-3">
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-[11px] text-slate-400">Dense Cosine</div>
                <div className="mt-1 font-mono text-lg font-bold text-indigo-300">
                  {activeChunk.dense_score.toFixed(3)}
                </div>
                <div className="text-[11px] text-slate-500">
                  Rank #{activeChunk.dense_rank ?? "-"}
                </div>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-[11px] text-slate-400">BM25 Lexical</div>
                <div className="mt-1 font-mono text-lg font-bold text-cyan-300">
                  {activeChunk.bm25_score.toFixed(3)}
                </div>
                <div className="text-[11px] text-slate-500">
                  Rank #{activeChunk.bm25_rank ?? "-"}
                </div>
              </div>
              <div className="rounded-xl border border-indigo-500/30 bg-indigo-950/30 p-3">
                <div className="text-[11px] text-indigo-300">Hybrid RRF</div>
                <div className="mt-1 font-mono text-lg font-bold text-white">
                  {activeChunk.rrf_score.toFixed(4)}
                </div>
                <div className="text-[11px] text-indigo-300/70">k = 60 fusion</div>
              </div>
            </div>

            {/* Highlighted Verbatim Source Excerpt */}
            <div>
              <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-400">
                <Sparkles className="h-3.5 w-3.5 text-amber-400" />
                Exact Grounded Source Text
              </div>
              <div className="rounded-xl border border-amber-400/40 bg-amber-500/10 p-4 font-mono text-xs leading-relaxed text-amber-50 whitespace-pre-wrap shadow-inner">
                {activeChunk.content}
              </div>
            </div>
          </div>
        ) : (
          <div className="p-6 text-sm text-slate-400">
            No retrieved chunks available for inspection.
          </div>
        )}
      </aside>
    </div>
  );
}
