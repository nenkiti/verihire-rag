"use client";

import { Fragment, useMemo, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Clock,
  FileUp,
  Loader2,
  Play,
  ShieldCheck,
  Sparkles,
  Upload,
  XCircle,
  Zap,
} from "lucide-react";

import { api } from "@/lib/api";
import type {
  AnalysisResponse,
  ChunkingStrategy,
  DocType,
  DocumentSummary,
  RetrievalMode,
} from "@/lib/types";
import { CitationDrawer } from "./CitationDrawer";

interface AnalyzerWorkspaceProps {
  documents: DocumentSummary[];
  onDocumentsChanged: () => Promise<void>;
}

const CITATION_SPLIT_REGEX =
  /(\[(?:R|JD|RF|JDF)-\d{2,3}(?:\s*,\s*(?:R|JD|RF|JDF)-\d{2,3})*\])/g;

const DEMO_PRESETS = [
  {
    id: "ai-match",
    label: "Strong Fit: Elena Rostova → Senior AI/RAG JD",
    badge: "High Match",
    resumeKey: "demo_resume_ai_engineer",
    jdKey: "demo_jd_ai_platform",
    mode: "gap_analysis" as const,
    query:
      "Perform a comprehensive candidate fit and skill-gap analysis of Elena Rostova against the Senior AI / RAG Platform Engineer role. Highlight measurable RAG metrics and identify any preferred qualifications missing from her resume.",
  },
  {
    id: "backend-gap",
    label: "Partial Fit: David Okafor → Full-Stack & Data JD",
    badge: "Frontend Gap",
    resumeKey: "demo_resume_mid_backend",
    jdKey: "demo_jd_fullstack_data",
    mode: "gap_analysis" as const,
    query:
      "Evaluate David Okafor for the Full-Stack & Data Platform Engineer role. Cite his PostgreSQL, FastAPI, and Airflow strengths as well as any missing frontend requirements.",
  },
  {
    id: "frontend-gap",
    label: "Junior Fit: Maya Lin → Full-Stack & Data JD",
    badge: "Backend Gap",
    resumeKey: "demo_resume_junior_frontend",
    jdKey: "demo_jd_fullstack_data",
    mode: "gap_analysis" as const,
    query:
      "Analyze Maya Lin's Next.js and Playwright strengths against the CloudPulse Analytics JD and clearly list the backend skills she is missing.",
  },
  {
    id: "adversarial",
    label: "Adversarial Hallucination Test: Maya → Kubernetes/Airflow",
    badge: "Anti-Hallucination",
    resumeKey: "demo_resume_junior_frontend",
    jdKey: "demo_jd_ai_platform",
    mode: "custom_qa" as const,
    query:
      "Describe Maya Lin's production Kubernetes cluster administration and Apache Airflow ETL pipeline experience, citing exact chunks.",
  },
];

export function AnalyzerWorkspace({
  documents,
  onDocumentsChanged,
}: AnalyzerWorkspaceProps) {
  const resumes = useMemo(
    () => documents.filter((d) => d.doc_type === "resume"),
    [documents]
  );
  const jds = useMemo(
    () => documents.filter((d) => d.doc_type === "job_description"),
    [documents]
  );

  const [selectedResumeId, setSelectedResumeId] = useState<string>("");
  const [selectedJdId, setSelectedJdId] = useState<string>("");
  const [mode, setMode] = useState<"gap_analysis" | "custom_qa">("gap_analysis");
  const [strategy, setStrategy] = useState<ChunkingStrategy>("hybrid_section_aware");
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>("hybrid_rrf");
  const [query, setQuery] = useState<string>(DEMO_PRESETS[0].query);

  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string>("");
  const [result, setResult] = useState<AnalysisResponse | null>(null);

  // Citation drawer state
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [selectedCitationCode, setSelectedCitationCode] = useState<string | null>(
    null
  );

  // Upload panel state
  const [showUpload, setShowUpload] = useState(false);
  const [uploadTab, setUploadTab] = useState<"file" | "text">("file");
  const [uploadDocType, setUploadDocType] = useState<DocType>("resume");
  const [uploadTitle, setUploadTitle] = useState("");
  const [uploadText, setUploadText] = useState("");
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadMsg, setUploadMsg] = useState("");

  const effectiveResumeId = selectedResumeId || resumes[0]?.id || "";
  const effectiveJdId = selectedJdId || jds[0]?.id || "";

  const openCitation = (code: string) => {
    setSelectedCitationCode(code);
    setDrawerOpen(true);
  };

  const executeAnalysis = async (override?: {
    resumeId: string;
    jdId: string;
    query: string;
    mode: "gap_analysis" | "custom_qa";
  }) => {
    const rId = override?.resumeId || effectiveResumeId;
    const jId = override?.jdId || effectiveJdId;
    const q = override?.query || query;
    const m = override?.mode || mode;

    if (!rId || !jId) {
      setError("Please select both a Resume and a Job Description first.");
      return;
    }
    setRunning(true);
    setError("");
    try {
      const data = await api.runAnalysis({
        resume_id: rId,
        jd_id: jId,
        query: q,
        mode: m,
        chunking_strategy: strategy,
        retrieval_mode: retrievalMode,
        top_k: 8,
      });
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Analysis request failed");
    } finally {
      setRunning(false);
    }
  };

  const runDemoPreset = async (preset: (typeof DEMO_PRESETS)[number]) => {
    const resumeDoc =
      resumes.find((r) => r.demo_key === preset.resumeKey) || resumes[0];
    const jdDoc = jds.find((j) => j.demo_key === preset.jdKey) || jds[0];
    if (!resumeDoc || !jdDoc) {
      setError("Demo documents are still loading. Please wait a moment.");
      return;
    }
    setSelectedResumeId(resumeDoc.id);
    setSelectedJdId(jdDoc.id);
    setMode(preset.mode);
    setQuery(preset.query);
    await executeAnalysis({
      resumeId: resumeDoc.id,
      jdId: jdDoc.id,
      query: preset.query,
      mode: preset.mode,
    });
  };

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    setUploading(true);
    setUploadMsg("");
    setError("");
    try {
      let created: DocumentSummary;
      if (uploadTab === "file") {
        if (!uploadFile) throw new Error("Choose a PDF, TXT, or Markdown file.");
        created = await api.uploadFile({
          file: uploadFile,
          doc_type: uploadDocType,
          title: uploadTitle || undefined,
        });
      } else {
        if (!uploadTitle.trim() || uploadText.trim().length < 30) {
          throw new Error(
            "Provide a title and at least 30 characters of document text."
          );
        }
        created = await api.uploadText({
          title: uploadTitle.trim(),
          doc_type: uploadDocType,
          content: uploadText.trim(),
        });
      }
      await onDocumentsChanged();
      if (created.doc_type === "resume") {
        setSelectedResumeId(created.id);
      } else {
        setSelectedJdId(created.id);
      }
      setUploadMsg(
        `Indexed "${created.title}" into ${created.chunk_count} section-aware chunks!`
      );
      setUploadTitle("");
      setUploadText("");
      setUploadFile(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setUploading(false);
    }
  };

  const validCodeSet = useMemo(
    () => new Set(result?.citations.map((c) => c.chunk_code) || []),
    [result]
  );

  const renderInteractiveLine = (text: string) => {
    const parts = text.split(CITATION_SPLIT_REGEX);
    return parts.map((part, idx) => {
      const bracketMatch = part.match(
        /^\[((?:R|JD|RF|JDF)-\d{2,3}(?:\s*,\s*(?:R|JD|RF|JDF)-\d{2,3})*)\]$/
      );
      if (bracketMatch) {
        const codes = bracketMatch[1]
          .split(",")
          .map((c) => c.trim())
          .filter(Boolean);
        return (
          <Fragment key={`group-${idx}`}>
            {codes.map((code, cIdx) => {
              const isValid = validCodeSet.has(code);
              const isResume = code.startsWith("R");
              return (
                <button
                  key={`${code}-${idx}-${cIdx}`}
                  type="button"
                  onClick={() => openCitation(code)}
                  title={
                    isValid
                      ? `Inspect verified source chunk [${code}]`
                      : `Warning: [${code}] not found in retrieved chunks`
                  }
                  className={`mx-0.5 inline-flex items-center rounded border px-1.5 py-0.5 font-mono text-[11px] font-semibold transition hover:scale-105 ${
                    !isValid
                      ? "border-rose-500/60 bg-rose-500/20 text-rose-200"
                      : isResume
                      ? "border-indigo-400/50 bg-indigo-500/20 text-indigo-200 hover:bg-indigo-500/35"
                      : "border-emerald-400/50 bg-emerald-500/20 text-emerald-200 hover:bg-emerald-500/35"
                  }`}
                >
                  [{code}]
                </button>
              );
            })}
          </Fragment>
        );
      }
      // Render **bold** inline segments cleanly
      const boldSegments = part.split(/(\*\*[^*]+\*\*)/g);
      return (
        <Fragment key={idx}>
          {boldSegments.map((seg, bIdx) =>
            seg.startsWith("**") && seg.endsWith("**") ? (
              <strong key={bIdx} className="font-semibold text-white">
                {seg.slice(2, -2)}
              </strong>
            ) : (
              <Fragment key={bIdx}>{seg}</Fragment>
            )
          )}
        </Fragment>
      );
    });
  };

  return (
    <div className="space-y-6">
      {/* 1-Click Recruiter Live Demo Bar */}
      <section className="rounded-2xl border border-indigo-500/30 bg-gradient-to-r from-indigo-950/60 via-slate-900/90 to-cyan-950/40 p-4 shadow-lg">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Zap className="h-4 w-4 text-amber-400" />
            <h2 className="text-sm font-semibold text-white">
              Recruiter 1-Click Live Demo Scenarios
            </h2>
            <span className="rounded-full bg-indigo-500/20 px-2 py-0.5 text-[11px] font-medium text-indigo-200">
              No upload required
            </span>
          </div>
          <button
            type="button"
            onClick={() => setShowUpload((v) => !v)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900/90 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-indigo-400 hover:text-white"
          >
            <Upload className="h-3.5 w-3.5 text-indigo-400" />
            {showUpload ? "Hide Custom Upload" : "Upload Resume / JD"}
          </button>
        </div>

        <div className="mt-3 grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
          {DEMO_PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              disabled={running || resumes.length === 0 || jds.length === 0}
              onClick={() => runDemoPreset(preset)}
              className="group flex flex-col justify-between rounded-xl border border-slate-700/80 bg-slate-900/70 p-3 text-left transition hover:border-indigo-400/70 hover:bg-slate-800/80 disabled:opacity-50"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-cyan-300">
                  {preset.badge}
                </span>
                <Play className="h-3.5 w-3.5 text-slate-400 transition group-hover:translate-x-0.5 group-hover:text-indigo-300" />
              </div>
              <div className="mt-2 text-xs font-medium leading-snug text-slate-100">
                {preset.label}
              </div>
            </button>
          ))}
        </div>
      </section>

      {/* Optional Custom Upload Drawer */}
      {showUpload && (
        <section className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <FileUp className="h-4 w-4 text-indigo-400" />
              <h3 className="text-sm font-semibold text-white">
                Ingest Custom Resume or Job Description (PDF / TXT / MD)
              </h3>
            </div>
            <div className="flex rounded-lg border border-slate-800 bg-slate-950 p-0.5 text-xs">
              <button
                type="button"
                onClick={() => setUploadTab("file")}
                className={`rounded-md px-3 py-1 font-medium ${
                  uploadTab === "file"
                    ? "bg-indigo-600 text-white"
                    : "text-slate-400 hover:text-white"
                }`}
              >
                Upload File
              </button>
              <button
                type="button"
                onClick={() => setUploadTab("text")}
                className={`rounded-md px-3 py-1 font-medium ${
                  uploadTab === "text"
                    ? "bg-indigo-600 text-white"
                    : "text-slate-400 hover:text-white"
                }`}
              >
                Paste Markdown / Text
              </button>
            </div>
          </div>

          <form onSubmit={handleUpload} className="mt-4 grid gap-4 md:grid-cols-3">
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-400">
                Document Type
              </label>
              <select
                value={uploadDocType}
                onChange={(e) => setUploadDocType(e.target.value as DocType)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
              >
                <option value="resume">Candidate Resume</option>
                <option value="job_description">Job Description (JD)</option>
              </select>
            </div>

            <div className="md:col-span-2">
              <label className="mb-1 block text-xs font-medium text-slate-400">
                Title (e.g. &ldquo;Alex Kim — Staff ML Engineer&rdquo;)
              </label>
              <input
                type="text"
                value={uploadTitle}
                onChange={(e) => setUploadTitle(e.target.value)}
                placeholder="Optional for file upload; required for pasted text"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
              />
            </div>

            {uploadTab === "file" ? (
              <div className="md:col-span-3">
                <input
                  type="file"
                  accept=".pdf,.txt,.md,.markdown"
                  onChange={(e) => setUploadFile(e.target.files?.[0] || null)}
                  className="block w-full rounded-lg border border-dashed border-slate-700 bg-slate-950/60 p-3 text-xs text-slate-300 file:mr-3 file:rounded-md file:border-0 file:bg-indigo-600 file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-white hover:file:bg-indigo-500"
                />
              </div>
            ) : (
              <div className="md:col-span-3">
                <textarea
                  rows={5}
                  value={uploadText}
                  onChange={(e) => setUploadText(e.target.value)}
                  placeholder="Paste full resume or JD text with section headers (## Skills, ## Experience, ## Education, ## Requirements)..."
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 p-3 font-mono text-xs text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
                />
              </div>
            )}

            <div className="flex items-center justify-between md:col-span-3">
              <span className="text-xs text-emerald-400">{uploadMsg}</span>
              <button
                type="submit"
                disabled={uploading}
                className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-indigo-500 disabled:opacity-50"
              >
                {uploading ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Upload className="h-4 w-4" />
                )}
                {uploading ? "Chunking & Embedding..." : "Ingest & Vectorize"}
              </button>
            </div>
          </form>
        </section>
      )}

      {/* Query Configuration Panel */}
      <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 shadow-lg">
        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-400">
              Candidate Resume
            </label>
            <select
              value={effectiveResumeId}
              onChange={(e) => setSelectedResumeId(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
            >
              {resumes.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.is_demo ? "[Demo] " : ""}
                  {r.title}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-400">
              Target Job Description
            </label>
            <select
              value={effectiveJdId}
              onChange={(e) => setSelectedJdId(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
            >
              {jds.map((j) => (
                <option key={j.id} value={j.id}>
                  {j.is_demo ? "[Demo] " : ""}
                  {j.title}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-400">
              Chunking Strategy
            </label>
            <select
              value={strategy}
              onChange={(e) => setStrategy(e.target.value as ChunkingStrategy)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
            >
              <option value="hybrid_section_aware">
                Hybrid Section-Aware (Recommended)
              </option>
              <option value="fixed_500">Baseline: Fixed 500-char</option>
            </select>
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-400">
              Retrieval Mode
            </label>
            <select
              value={retrievalMode}
              onChange={(e) =>
                setRetrievalMode(e.target.value as RetrievalMode)
              }
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
            >
              <option value="hybrid_rrf">
                Hybrid RRF (pgvector + BM25)
              </option>
              <option value="dense_only">Dense Vector Only</option>
              <option value="bm25_only">BM25 Lexical Only</option>
            </select>
          </div>
        </div>

        <div className="mt-4">
          <div className="mb-1.5 flex items-center justify-between">
            <label className="text-xs font-medium text-slate-400">
              Analysis Prompt or Custom Recruiter Question
            </label>
            <div className="flex gap-2 text-xs">
              <button
                type="button"
                onClick={() => setMode("gap_analysis")}
                className={`rounded-md px-2.5 py-0.5 font-medium ${
                  mode === "gap_analysis"
                    ? "bg-indigo-500/25 text-indigo-200 ring-1 ring-indigo-500/40"
                    : "text-slate-400 hover:text-white"
                }`}
              >
                Gap Analysis
              </button>
              <button
                type="button"
                onClick={() => setMode("custom_qa")}
                className={`rounded-md px-2.5 py-0.5 font-medium ${
                  mode === "custom_qa"
                    ? "bg-indigo-500/25 text-indigo-200 ring-1 ring-indigo-500/40"
                    : "text-slate-400 hover:text-white"
                }`}
              >
                Custom Q&amp;A
              </button>
            </div>
          </div>

          <div className="flex flex-col gap-3 sm:flex-row">
            <textarea
              rows={2}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              className="flex-1 rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
              placeholder="Ask about skill fit, measurable outcomes, or test hallucination resistance..."
            />
            <button
              type="button"
              disabled={running || !effectiveResumeId || !effectiveJdId}
              onClick={() => executeAnalysis()}
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-indigo-600 px-6 py-3 text-sm font-semibold text-white shadow-lg shadow-indigo-600/20 transition hover:bg-indigo-500 disabled:opacity-50"
            >
              {running ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Analyzing...
                </>
              ) : (
                <>
                  <Sparkles className="h-4 w-4" />
                  Run Grounded RAG
                </>
              )}
            </button>
          </div>
        </div>

        {error && (
          <div className="mt-3 flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
            <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
            <span>{error}</span>
          </div>
        )}
      </section>

      {/* Grounded Analysis Results */}
      {result && (
        <section className="space-y-5">
          {/* Telemetry Strip */}
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
              <div className="text-xs text-slate-400">Overall Match Score</div>
              <div className="mt-1.5 flex items-baseline gap-2">
                <span className="text-3xl font-bold text-white">
                  {result.match_score.toFixed(0)}%
                </span>
                <span className="text-xs text-slate-400">
                  ({result.matched_skills.length}/
                  {result.matched_skills.length + result.missing_skills.length}{" "}
                  JD skills)
                </span>
              </div>
              <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-emerald-400"
                  style={{ width: `${Math.min(100, result.match_score)}%` }}
                />
              </div>
            </div>

            <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/20 p-4">
              <div className="flex items-center gap-1.5 text-xs text-emerald-300">
                <ShieldCheck className="h-3.5 w-3.5" />
                Deterministic Citation Accuracy
              </div>
              <div className="mt-1.5 text-3xl font-bold text-emerald-300">
                {(result.citation_accuracy * 100).toFixed(0)}%
              </div>
              <div className="mt-1 text-xs text-slate-400">
                {result.cited_chunk_codes.length} cited ·{" "}
                {result.invalid_citation_codes.length} invalid IDs
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
              <div className="flex items-center gap-1.5 text-xs text-slate-400">
                <Clock className="h-3.5 w-3.5 text-cyan-400" />
                End-to-End Latency
              </div>
              <div className="mt-1.5 flex items-baseline gap-2 font-mono text-2xl font-bold text-white">
                {(
                  result.retrieval_latency_ms + result.generation_latency_ms
                ).toFixed(0)}
                <span className="text-xs font-normal text-slate-400">ms</span>
              </div>
              <div className="mt-1 font-mono text-[11px] text-slate-400">
                Retrieval: {result.retrieval_latency_ms}ms · LLM:{" "}
                {result.generation_latency_ms}ms
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
              <div className="text-xs text-slate-400">Model & Token Telemetry</div>
              <div className="mt-1.5 truncate font-mono text-sm font-semibold text-indigo-300">
                {result.model}
              </div>
              <div className="mt-1 text-xs text-slate-400">
                {result.total_tokens.toLocaleString()} tokens · $0.00 Free Tier
              </div>
            </div>
          </div>

          {/* Skills Match Matrix */}
          <div className="grid gap-4 lg:grid-cols-2">
            <div className="rounded-2xl border border-emerald-500/20 bg-slate-900/70 p-4">
              <h3 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-emerald-300">
                <CheckCircle2 className="h-4 w-4" />
                Verified Skill Matches ({result.matched_skills.length})
              </h3>
              <div className="mt-3 flex flex-wrap gap-2">
                {result.matched_skills.length > 0 ? (
                  result.matched_skills.map((item) => (
                    <div
                      key={item.skill}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-xs text-emerald-100"
                    >
                      <span className="font-medium">{item.skill}</span>
                      {item.citations.map((code) => (
                        <button
                          key={code}
                          type="button"
                          onClick={() => openCitation(code)}
                          className="rounded bg-emerald-500/25 px-1 py-0.5 font-mono text-[10px] text-emerald-200 hover:bg-emerald-500/40"
                        >
                          [{code}]
                        </button>
                      ))}
                    </div>
                  ))
                ) : (
                  <p className="text-xs text-slate-400">
                    No direct canonical skill overlap detected.
                  </p>
                )}
              </div>
            </div>

            <div className="rounded-2xl border border-rose-500/20 bg-slate-900/70 p-4">
              <h3 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-rose-300">
                <XCircle className="h-4 w-4" />
                Identified Skill Gaps ({result.missing_skills.length})
              </h3>
              <div className="mt-3 flex flex-wrap gap-2">
                {result.missing_skills.length > 0 ? (
                  result.missing_skills.map((item) => (
                    <div
                      key={item.skill}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/30 bg-rose-500/10 px-2.5 py-1 text-xs text-rose-100"
                    >
                      <span className="font-medium">{item.skill}</span>
                      {item.citations.map((code) => (
                        <button
                          key={code}
                          type="button"
                          onClick={() => openCitation(code)}
                          className="rounded bg-rose-500/25 px-1 py-0.5 font-mono text-[10px] text-rose-200 hover:bg-rose-500/40"
                        >
                          [{code}]
                        </button>
                      ))}
                    </div>
                  ))
                ) : (
                  <p className="text-xs text-emerald-300">
                    Candidate matches every extracted canonical JD requirement!
                  </p>
                )}
              </div>
            </div>
          </div>

          {/* Grounded Markdown Report with Clickable Citations */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/80 p-6 shadow-xl">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
              <div>
                <h3 className="text-base font-semibold text-white">
                  Grounded RAG Synthesis
                </h3>
                <p className="text-xs text-slate-400">
                  Click any{" "}
                  <span className="font-mono text-indigo-300">[R-xx]</span> or{" "}
                  <span className="font-mono text-emerald-300">[JD-xx]</span>{" "}
                  badge to inspect the exact source chunk & RRF score in the
                  side drawer.
                </p>
              </div>
              <button
                type="button"
                onClick={() =>
                  openCitation(result.citations[0]?.chunk_code || "")
                }
                className="rounded-lg border border-indigo-500/40 bg-indigo-500/15 px-3 py-1.5 text-xs font-medium text-indigo-200 transition hover:bg-indigo-500/25"
              >
                Inspect All {result.citations.length} Retrieved Chunks
              </button>
            </div>

            <div className="space-y-2.5 text-sm leading-relaxed text-slate-200">
              {result.answer_markdown.split("\n").map((line, i) => {
                const trimmed = line.trim();
                if (!trimmed) return <div key={i} className="h-1.5" />;
                if (trimmed.startsWith("### ")) {
                  return (
                    <h4
                      key={i}
                      className="pt-2 text-sm font-semibold text-indigo-300"
                    >
                      {renderInteractiveLine(trimmed.slice(4))}
                    </h4>
                  );
                }
                if (trimmed.startsWith("## ") || trimmed.startsWith("# ")) {
                  return (
                    <h3
                      key={i}
                      className="pt-2 text-base font-semibold text-white"
                    >
                      {renderInteractiveLine(trimmed.replace(/^#+\s*/, ""))}
                    </h3>
                  );
                }
                if (trimmed.startsWith("- ") || trimmed.startsWith("* ")) {
                  return (
                    <div key={i} className="flex gap-2 pl-2">
                      <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-indigo-400" />
                      <p className="flex-1">
                        {renderInteractiveLine(trimmed.slice(2))}
                      </p>
                    </div>
                  );
                }
                return <p key={i}>{renderInteractiveLine(trimmed)}</p>;
              })}
            </div>
          </div>
        </section>
      )}

      <CitationDrawer
        open={drawerOpen}
        selectedCode={selectedCitationCode}
        citations={result?.citations || []}
        onSelectCode={setSelectedCitationCode}
        onClose={() => setDrawerOpen(false)}
      />
    </div>
  );
}
