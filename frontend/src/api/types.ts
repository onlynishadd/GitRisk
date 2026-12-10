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
}

export interface RepoSummary {
  id: number;
  url: string;
  owner: string;
  name: string;
  latest_job_id: string | null;
  created_at: string;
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
  files: FileRisk[];
}
