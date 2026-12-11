export type ApiMode = "server" | "static" | "hybrid";

export type JobExecutionStatus =
  | "queued"
  | "running"
  | "done"
  | "failed"
  | "cancelled";

export type JobStage =
  | "queued"
  | "cloning"
  | "checking_history"
  | "building_dataset"
  | "training"
  | "ranking"
  | "done";

export type RiskLevel = "high" | "medium" | "low";

export interface JobCreated {
  job_id: string;
  queue_position?: number | null;
  mode?: "model" | "heuristic" | string;
  mode_reason?: string | null;
}

export interface JobStatus {
  job_id: string;
  repo_id: number;
  status: JobExecutionStatus;
  stage: JobStage;
  error: string | null;
  model_name: string | null;
  features: string[] | null;
  trained_at: string | null;
  created_at: string;
  finished_at: string | null;
  queue_position?: number | null;
  mode?: "model" | "heuristic" | string;
  mode_reason?: string | null;
}

export interface RepoSummary {
  id: number;
  url: string;
  owner: string;
  name: string;
  latest_job_id: string | null;
  created_at: string;
  date?: string | null;
  file_count?: number;
  is_seeded?: boolean;
}

export interface Reason {
  feature: string;
  value: number;
  shap_value: number;
  direction: "increases" | "decreases";
  percentile: number;
  text: string;
}

export interface FunctionRisk {
  name: string;
  start_line: number;
  end_line: number;
  ccn: number;
  nloc: number;
  parameter_count: number;
  flags: string[];
}

export interface FileRisk {
  file_path: string;
  risk_score: number;
  risk_percentile: number;
  risk_level: RiskLevel;
  rank: number;
  nloc?: number | null;
  previous_percentile?: number | null;
  previous_rank?: number | null;
  reasons: Reason[];
  functions: FunctionRisk[];
}

export interface RiskResponse {
  repo_id: number;
  owner: string;
  name: string;
  url: string;
  job_id: string;
  model_name: string | null;
  trained_at: string | null;
  previous_run_at?: string | null;
  mode?: "model" | "heuristic" | string;
  mode_reason?: string | null;
  analysis_date?: string | null;
  is_seeded?: boolean;
  truncated?: boolean;
  total_files?: number;
  files: FileRisk[];
}

export interface PrecheckResult {
  tier: "model" | "heuristic" | "unsupported";
  codes: string[];
  messages: string[];
  stats: Record<string, unknown>;
}

export interface SeedIndexEntry {
  repo: string;
  date: string | null;
  file_count: number;
}

export interface SeedFileRow {
  rank: number;
  path: string;
  percentile: number;
  level: RiskLevel;
  nloc?: number | null;
  reasons: Reason[];
  functions: FunctionRisk[];
}

export interface SeedRepoPayload {
  repo: string;
  url: string;
  analysis_date: string | null;
  model_name: string | null;
  trained_at: string | null;
  truncated?: boolean;
  total_files?: number;
  files: SeedFileRow[];
}
