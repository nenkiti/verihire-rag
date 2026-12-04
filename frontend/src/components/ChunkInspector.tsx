"use client";

import { useEffect, useState } from "react";
import {
  Binary,
  FileCode2,
  Layers,
  Loader2,
  Search,
  Sparkles,
  Trash2,
} from "lucide-react";

import { api } from "@/lib/api";
import type {
  ChunkingStrategy,
  DocumentDetailResponse,
  DocumentSummary,
  HybridSearchResponse,
  RetrievalMode,
} from "@/lib/types";

interface ChunkInspectorProps {
  documents: DocumentSummary[];
  onDocumentsChanged: () => Promise<void>;
}

export function ChunkInspector({
  documents,
  onDocumentsChanged,
}: ChunkInspectorProps) {
  const [selectedDocId, setSelectedDocId] = useState<string>("");
  const [strategy, setStrategy] = useState<ChunkingStrategy>("hybrid_section_aware");
  const [detail, setDetail] = useState<DocumentDetailResponse | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);

  // Live Hybrid Search sandbox
  const [searchQuery, setSearchQuery] = useState(
    "pgvector HNSW BM25 Reciprocal Rank Fusion latency"
  );
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>("hybrid_rrf");
  const [searchResult, setSearchResult] = useState<HybridSearchResponse | null>(
    null
  );
  const [searching, setSearching] = useState(false);
  const [error, setError] = useState("");

  const activeDocId = selectedDocId || documents[0]?.id || "";

  useEffect(() => {
    if (!activeDocId) return;
    let cancelled = false;
    setLoadingDetail(true);
    setError("");
    api
      .getDocumentDetail(activeDocId, strategy)
      .then((res) => {
        if (!cancelled) setDetail(res);
      })
      .catch((err) => {
        if (!cancelled)
          setError(err instanceof Error ? err.message : "Failed to load chunks");
      })
      .finally(() => {
        if (!cancelled) setLoadingDetail(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeDocId, strategy]);

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!searchQuery.trim()) return;
    setSearching(true);
    setError("");
    try {
      const res = await api.hybridSearch({
        query: searchQuery.trim(),
        document_ids: activeDocId ? [activeDocId] : undefined,
        chunking_strategy: strategy,
        retrieval_mode: retrievalMode,
        top_k: 5,
      });
      setSearchResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Hybrid search failed");
    } finally {
      setSearching(false);
    }
  };

  const handleDelete = async (doc: DocumentSummary) => {
    if (doc.is_demo) return;
    try {
      await api.deleteDocument(doc.id);
      if (selectedDocId === doc.id) setSelectedDocId("");
      await onDocumentsChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Delete failed");
    }
  };

  return (
    <div className="grid gap-6 lg:grid-cols-12">
      {/* Document Sidebar */}
      <aside className="space-y-3 lg:col-span-4">
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
          <h2 className="flex items-center gap-2 text-sm font-semibold text-white">
            <FileCode2 className="h-4 w-4 text-indigo-400" />
            Indexed Vector Corpus ({documents.length})
          </h2>
          <p className="mt-1 text-xs text-slate-400">
            Select any document to inspect its section-aware chunks, lexical
            BM25 terms, and 768-d pgvector embeddings.
          </p>

          <div className="mt-3 space-y-2">
            {documents.map((doc) => {
              const isSelected = doc.id === activeDocId;
              return (
                <div
                  key={doc.id}
                  onClick={() => setSelectedDocId(doc.id)}
                  className={`cursor-pointer rounded-xl border p-3 transition ${
                    isSelected
                      ? "border-indigo-400/70 bg-indigo-500/15"
                      : "border-slate-800 bg-slate-950/60 hover:border-slate-700"
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span
                          className={`rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase ${
                            doc.doc_type === "resume"
                              ? "bg-indigo-500/20 text-indigo-300"
                              : "bg-emerald-500/20 text-emerald-300"
                          }`}
                        >
                          {doc.doc_type === "resume" ? "Resume" : "JD"}
                        </span>
                        {doc.is_demo && (
                          <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-300">
                            Demo
                          </span>
                        )}
                      </div>
                      <div className="mt-1.5 truncate text-xs font-semibold text-white">
                        {doc.title}
                      </div>
                      <div className="mt-1 font-mono text-[11px] text-slate-400">
                        {doc.metadata_json?.hybrid_chunk_count ?? doc.chunk_count}{" "}
                        hybrid chunks · {doc.char_count.toLocaleString()} chars
                      </div>
                    </div>
                    {!doc.is_demo && (
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          handleDelete(doc);
                        }}
                        className="rounded p-1 text-slate-500 hover:bg-rose-500/20 hover:text-rose-300"
                        title="Delete uploaded document"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Live Hybrid Search Tester */}
        <div className="rounded-2xl border border-cyan-500/25 bg-slate-900/70 p-4">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
            <Search className="h-4 w-4 text-cyan-400" />
            Live Hybrid Search Sandbox
          </h3>
          <p className="mt-1 text-xs text-slate-400">
            Test pgvector cosine similarity vs BM25 lexical scoring and
            Reciprocal Rank Fusion (RRF) on the selected document.
          </p>

          <form onSubmit={handleSearch} className="mt-3 space-y-2.5">
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Enter technical skill or metric query..."
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white focus:border-cyan-400 focus:outline-none"
            />
            <div className="flex gap-2">
              <select
                value={retrievalMode}
                onChange={(e) =>
                  setRetrievalMode(e.target.value as RetrievalMode)
                }
                className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white"
              >
                <option value="hybrid_rrf">Hybrid RRF</option>
                <option value="dense_only">Dense Only</option>
                <option value="bm25_only">BM25 Only</option>
              </select>
              <button
                type="submit"
                disabled={searching || !activeDocId}
                className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-600 px-3.5 py-1.5 text-xs font-semibold text-white transition hover:bg-cyan-500 disabled:opacity-50"
              >
                {searching ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Sparkles className="h-3.5 w-3.5" />
                )}
                Search
              </button>
            </div>
          </form>

          {searchResult && (
            <div className="mt-4 space-y-2">
              <div className="flex items-center justify-between text-[11px] text-slate-400">
                <span>
                  Top {searchResult.results.length} matches (
                  {searchResult.retrieval_mode})
                </span>
                <span className="font-mono text-cyan-300">
                  {searchResult.latency_ms} ms
                </span>
              </div>
              {searchResult.results.map((hit, idx) => (
                <div
                  key={hit.chunk_id}
                  className="rounded-lg border border-slate-800 bg-slate-950/80 p-2.5 text-xs"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono font-semibold text-indigo-300">
                      #{idx + 1} [{hit.chunk_code}] · {hit.section}
                    </span>
                    <span className="font-mono text-[10px] text-emerald-300">
                      RRF {hit.rrf_score.toFixed(4)}
                    </span>
                  </div>
                  <div className="mt-1 flex gap-3 font-mono text-[10px] text-slate-400">
                    <span>
                      Dense: {hit.dense_score.toFixed(3)} (#{hit.dense_rank})
                    </span>
                    <span>
                      BM25: {hit.bm25_score.toFixed(3)} (#{hit.bm25_rank})
                    </span>
                  </div>
                  <p className="mt-1.5 line-clamp-2 text-[11px] text-slate-300">
                    {hit.content}
                  </p>
                </div>
              ))}
            </div>
          )}
        </div>
      </aside>

      {/* Main Chunk & Vector Cards */}
      <section className="space-y-4 lg:col-span-8">
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
          <div>
            <h2 className="text-sm font-semibold text-white">
              {detail?.document.title || "Select a document"}
            </h2>
            <p className="mt-0.5 text-xs text-slate-400">
              Compare how section-aware chunking preserves semantic resume/JD
              boundaries vs. naive fixed 500-character windows.
            </p>
          </div>
          <div className="flex rounded-lg border border-slate-700 bg-slate-950 p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setStrategy("hybrid_section_aware")}
              className={`rounded-md px-3 py-1.5 font-medium transition ${
                strategy === "hybrid_section_aware"
                  ? "bg-indigo-600 text-white"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              Hybrid Section-Aware
            </button>
            <button
              type="button"
              onClick={() => setStrategy("fixed_500")}
              className={`rounded-md px-3 py-1.5 font-medium transition ${
                strategy === "fixed_500"
                  ? "bg-amber-600 text-white"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              Baseline Fixed 500-char
            </button>
          </div>
        </div>

        {error && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
            {error}
          </div>
        )}

        {loadingDetail ? (
          <div className="flex items-center justify-center rounded-2xl border border-slate-800 bg-slate-900/50 py-16 text-sm text-slate-400">
            <Loader2 className="mr-2 h-5 w-5 animate-spin text-indigo-400" />
            Loading pgvector chunks...
          </div>
        ) : (
          <div className="space-y-3">
            {detail?.chunks.map((chunk) => (
              <article
                key={chunk.id}
                className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 transition hover:border-slate-700"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-md border border-indigo-500/40 bg-indigo-500/20 px-2 py-0.5 font-mono text-xs font-semibold text-indigo-200">
                      [{chunk.chunk_code}]
                    </span>
                    <span className="inline-flex items-center gap-1 rounded-md border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 text-xs font-medium text-cyan-200">
                      <Layers className="h-3 w-3" />
                      {chunk.section}
                    </span>
                    <span className="font-mono text-[11px] text-slate-400">
                      {chunk.token_count} tokens · chars {chunk.char_start}–
                      {chunk.char_end}
                    </span>
                  </div>
                  <span className="inline-flex items-center gap-1 font-mono text-[11px] text-emerald-300">
                    <Binary className="h-3.5 w-3.5" />
                    {chunk.embedding_dims}d · L2={chunk.embedding_norm}
                  </span>
                </div>

                <pre className="mt-3 whitespace-pre-wrap rounded-xl border border-slate-800 bg-slate-950/90 p-3.5 font-mono text-xs leading-relaxed text-slate-200">
                  {chunk.content}
                </pre>

                <div className="mt-3 grid gap-3 sm:grid-cols-2">
                  <div>
                    <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                      BM25 Lexical Keywords
                    </div>
                    <div className="flex flex-wrap gap-1">
                      {chunk.lexical_keywords.slice(0, 8).map((kw) => (
                        <span
                          key={kw}
                          className="rounded bg-slate-800/90 px-1.5 py-0.5 font-mono text-[10px] text-slate-300"
                        >
                          {kw}
                        </span>
                      ))}
                    </div>
                  </div>
                  <div>
                    <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                      pgvector Embedding Preview (first 6 dims)
                    </div>
                    <div className="truncate rounded bg-slate-950 px-2 py-1 font-mono text-[10px] text-indigo-300">
                      [
                      {chunk.embedding_preview
                        .slice(0, 6)
                        .map((v) => v.toFixed(4))
                        .join(", ")}
                      , ...]
                    </div>
                  </div>
                </div>
              </article>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
