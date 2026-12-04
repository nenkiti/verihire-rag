import type {
  AnalysisResponse,
  ChunkingStrategy,
  DocType,
  DocumentDetailResponse,
  DocumentSummary,
  EvalRunResponse,
  HealthResponse,
  HybridSearchResponse,
  JudgeMode,
  RetrievalMode,
} from "./types";

const RAW_BASE =
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export const API_BASE_URL = RAW_BASE.replace(/\/+$/, "");

async function requestJSON<T>(
  path: string,
  init?: RequestInit,
  timeoutMs = 60000
): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const res = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      signal: controller.signal,
      headers: {
        ...(init?.body instanceof FormData
          ? {}
          : { "Content-Type": "application/json" }),
        ...(init?.headers || {}),
      },
    });

    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const errBody = await res.json();
        detail = errBody.detail || JSON.stringify(errBody);
      } catch {
        detail = await res.text();
      }
      throw new Error(detail || `Request failed with status ${res.status}`);
    }

    if (res.status === 204) {
      return undefined as T;
    }
    return (await res.json()) as T;
  } finally {
    clearTimeout(timer);
  }
}

export const api = {
  getHealth: () => requestJSON<HealthResponse>("/api/health", undefined, 45000),

  listDocuments: (docType?: DocType) =>
    requestJSON<DocumentSummary[]>(
      docType ? `/api/documents?doc_type=${docType}` : "/api/documents"
    ),

  getDocumentDetail: (
    documentId: string,
    strategy: ChunkingStrategy = "hybrid_section_aware"
  ) =>
    requestJSON<DocumentDetailResponse>(
      `/api/documents/${documentId}?strategy=${strategy}`
    ),

  uploadFile: async (params: {
    file: File;
    doc_type: DocType;
    title?: string;
    candidate_or_role?: string;
    chunking_strategy?: ChunkingStrategy;
  }) => {
    const form = new FormData();
    form.append("file", params.file);
    form.append("doc_type", params.doc_type);
    if (params.title) form.append("title", params.title);
    if (params.candidate_or_role)
      form.append("candidate_or_role", params.candidate_or_role);
    form.append(
      "chunking_strategy",
      params.chunking_strategy || "hybrid_section_aware"
    );
    return requestJSON<DocumentSummary>("/api/documents/upload", {
      method: "POST",
      body: form,
    });
  },

  uploadText: (payload: {
    title: string;
    doc_type: DocType;
    content: string;
    candidate_or_role?: string;
    chunking_strategy?: ChunkingStrategy;
  }) =>
    requestJSON<DocumentSummary>("/api/documents/text", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  deleteDocument: (documentId: string) =>
    requestJSON<void>(`/api/documents/${documentId}`, { method: "DELETE" }),

  seedDemo: () =>
    requestJSON<Record<string, number>>("/api/documents/seed-demo", {
      method: "POST",
    }),

  hybridSearch: (payload: {
    query: string;
    document_ids?: string[];
    chunking_strategy: ChunkingStrategy;
    retrieval_mode: RetrievalMode;
    top_k?: number;
  }) =>
    requestJSON<HybridSearchResponse>("/api/documents/search", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  runAnalysis: (payload: {
    resume_id: string;
    jd_id: string;
    query: string;
    mode: "gap_analysis" | "custom_qa";
    chunking_strategy: ChunkingStrategy;
    retrieval_mode: RetrievalMode;
    top_k?: number;
  }) =>
    requestJSON<AnalysisResponse>(
      "/api/analysis/run",
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
      90000
    ),

  listEvalRuns: () => requestJSON<EvalRunResponse[]>("/api/evals/runs"),

  triggerEvalRun: (payload: {
    run_name?: string;
    strategy: ChunkingStrategy;
    retrieval_mode: RetrievalMode;
    judge_mode: JudgeMode;
    max_cases: number;
  }) =>
    requestJSON<EvalRunResponse>(
      "/api/evals/run",
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
      180000
    ),
};
