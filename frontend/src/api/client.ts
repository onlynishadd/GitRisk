import type { JobCreated, JobStatus, RepoSummary, RiskResponse } from "./types";

const BASE = import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000";

export class ApiError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

function extractErrorMessage(body: unknown, fallback: string): string {
  if (typeof body !== "object" || body === null || !("detail" in body)) {
    return fallback;
  }
  const detail = (body as { detail?: unknown }).detail;
  if (typeof detail === "string" && detail.trim().length > 0) {
    return detail;
  }
  if (Array.isArray(detail) && detail.length > 0) {
    const messages = detail
      .map((item) =>
        typeof item === "object" && item !== null && "msg" in item
          ? String((item as { msg: unknown }).msg)
          : "",
      )
      .filter((msg) => msg.length > 0);
    if (messages.length > 0) {
      return messages.join("; ");
    }
  }
  return fallback;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    const body: unknown = await res.json().catch(() => ({}));
    const message = extractErrorMessage(body, res.statusText || "Request failed");
    throw new ApiError(res.status, message);
  }
  return res.json() as Promise<T>;
}

export const analyzeRepo = (
  repo_url: string,
  force = false,
): Promise<JobCreated> =>
  request<JobCreated>("/analyze", {
    method: "POST",
    body: JSON.stringify(force ? { repo_url, force } : { repo_url }),
  });

export const getJob = (jobId: string): Promise<JobStatus> =>
  request<JobStatus>(`/jobs/${encodeURIComponent(jobId)}`);

export const cancelJob = (jobId: string): Promise<JobStatus> =>
  request<JobStatus>(`/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: "POST",
  });

export const listRepos = (): Promise<RepoSummary[]> =>
  request<RepoSummary[]>("/repos");

export const getRisk = (
  repoId: number,
  top = 50,
  compare?: "previous",
): Promise<RiskResponse> => {
  const qs = new URLSearchParams({ top: String(top) });
  if (compare) {
    qs.set("compare", compare);
  }
  return request<RiskResponse>(`/repos/${repoId}/risk?${qs.toString()}`);
};
