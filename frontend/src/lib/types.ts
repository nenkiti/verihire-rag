export type DocType = "resume" | "job_description";
export type ChunkingStrategy = "hybrid_section_aware" | "fixed_500";
export type RetrievalMode = "hybrid_rrf" | "dense_only" | "bm25_only";
export type JudgeMode = "llm_judge" | "deterministic";

export interface HealthResponse {
  status: "ok" | "degraded";
  service: string;
  version: string;
  environment: string;
  db_connected: boolean;
  pgvector_enabled: boolean;
  ai_provider: string;
  chat_model: string;
  embedding_model: string;
  demo_resumes: number;
  demo_jds: number;
  eval_runs: number;
  timestamp: string;
}

export interface DocumentSummary {
  id: string;
  title: string;
  filename: string;
  doc_type: DocType;
  demo_key?: string | null;
  candidate_or_role: string;
  chunking_strategy: ChunkingStrategy;
  char_count: number;
  chunk_count: number;
  metadata_json: {
    file_format?: string;
    detected_sections?: string[];
    extracted_skills?: string[];
    hybrid_chunk_count?: number;
    fixed_500_chunk_count?: number;
    embedding_model?: string;
  };
  is_demo: boolean;
  created_at: string;
}

export interface ChunkInspectorItem {
  id: string;
  document_id: string;
  chunk_code: string;
  chunk_index: number;
  section: string;
  chunking_strategy: ChunkingStrategy;
  content: string;
  token_count: number;
  char_start: number;
  char_end: number;
  lexical_keywords: string[];
  metadata_json: {
    section?: string;
    skills?: string[];
    doc_type?: string;
    strategy?: string;
  };
  embedding_preview: number[];
  embedding_dims: number;
  embedding_norm: number;
}

export interface DocumentDetailResponse {
  document: DocumentSummary;
  raw_text: string;
  chunks: ChunkInspectorItem[];
}

export interface RetrievedChunkDTO {
  chunk_id: string;
  document_id: string;
  document_title: string;
  doc_type: DocType;
  chunk_code: string;
  section: string;
  content: string;
  token_count: number;
  dense_score: number;
  bm25_score: number;
  rrf_score: number;
  dense_rank?: number | null;
  bm25_rank?: number | null;
  metadata_json: Record<string, unknown>;
}

export interface HybridSearchResponse {
  query: string;
  retrieval_mode: RetrievalMode;
  chunking_strategy: ChunkingStrategy;
  latency_ms: number;
  results: RetrievedChunkDTO[];
}

export interface CitedSkillItem {
  skill: string;
  evidence: string;
  citations: string[];
}

export interface AnalysisResponse {
  session_id: string;
  resume_id: string;
  jd_id: string;
  resume_title: string;
  jd_title: string;
  query: string;
  mode: "gap_analysis" | "custom_qa";
  chunking_strategy: ChunkingStrategy;
  retrieval_mode: RetrievalMode;
  answer_markdown: string;
  match_score: number;
  matched_skills: CitedSkillItem[];
  missing_skills: CitedSkillItem[];
  citations: RetrievedChunkDTO[];
  cited_chunk_codes: string[];
  invalid_citation_codes: string[];
  citation_accuracy: number;
  retrieval_latency_ms: number;
  generation_latency_ms: number;
  total_tokens: number;
  provider: string;
  model: string;
  created_at: string;
}

export interface EvalCaseResultDTO {
  case_id: string;
  category: string;
  is_adversarial: boolean;
  query: string;
  resume_key: string;
  jd_key: string;
  faithfulness: number;
  answer_relevancy: number;
  context_precision: number;
  context_recall: number;
  citation_accuracy: number;
  hallucination_passed: boolean;
  retrieval_latency_ms: number;
  generation_latency_ms: number;
  tokens: number;
  retrieved_sections: string[];
  cited_codes: string[];
  answer_preview: string;
}

export interface EvalRunResponse {
  id: string;
  run_name: string;
  strategy: ChunkingStrategy;
  retrieval_mode: RetrievalMode;
  judge_mode: JudgeMode;
  dataset_size: number;
  avg_faithfulness: number;
  avg_answer_relevancy: number;
  avg_context_precision: number;
  avg_context_recall: number;
  avg_citation_accuracy: number;
  hallucination_resistance: number;
  avg_retrieval_latency_ms: number;
  avg_generation_latency_ms: number;
  total_tokens: number;
  estimated_cost_usd: number;
  results: EvalCaseResultDTO[];
  created_at: string;
}
