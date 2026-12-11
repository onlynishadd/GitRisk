import {
  formatClientError,
  formatHttpErrorMessage,
  parseRetryAfterSeconds,
} from "../lib/errors";
import type {
  ApiMode,
  FileRisk,
  JobCreated,
  JobStatus,
  PrecheckResult,
  RepoSummary,
  RiskResponse,
  SeedIndexEntry,
  SeedRepoPayload,
} from "./types";

export function resolveApiMode(raw: string | undefined): ApiMode {
  const normalized = (raw ?? "").trim().toLowerCase();
  if (normalized === "static" || normalized === "hybrid" || normalized === "server") {
    return normalized;
  }
  return "server";
}

export function resolveApiBase(raw: string | undefined): string {
  const trimmed = (raw ?? "").trim();
  return trimmed.replace(/\/+$/, "");
}

export const API_MODE: ApiMode = resolveApiMode(import.meta.env.VITE_API_MODE);
export const API_BASE: string = resolveApiBase(import.meta.env.VITE_API_URL);

export class ApiError extends Error {
  status: number;
  retryAfterSeconds: number | null;
  code: string | null;

  constructor(
    status: number,
    message: string,
    retryAfterSeconds: number | null = null,
    code: string | null = null,
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.retryAfterSeconds = retryAfterSeconds;
    this.code = code;
  }
}

export interface ClientConfig {
  mode: ApiMode;
  baseUrl: string;
  fetchFn: typeof fetch;
}

function getSafeFetch(override?: typeof fetch): typeof fetch {
  if (override && override !== globalThis.fetch) {
    return override;
  }
  return globalThis.fetch.bind(globalThis);
}

function defaultConfig(overrides?: Partial<ClientConfig>): ClientConfig {
  return {
    mode: overrides?.mode ?? API_MODE,
    baseUrl: overrides?.baseUrl !== undefined ? resolveApiBase(overrides.baseUrl) : API_BASE,
    fetchFn: getSafeFetch(overrides?.fetchFn),
  };
}

function extractErrorCode(body: unknown): string | null {
  if (typeof body !== "object" || body === null || !("code" in body)) {
    return null;
  }
  const code = (body as { code?: unknown }).code;
  return typeof code === "string" && code.trim().length > 0 ? code.trim() : null;
}

function extractErrorMessage(body: unknown, fallback: string): string {
  if (typeof body !== "object" || body === null) {
    return fallback;
  }
  if ("message" in body) {
    const msg = (body as { message?: unknown }).message;
    if (typeof msg === "string" && msg.trim().length > 0) {
      return msg;
    }
  }
  if (!("detail" in body)) {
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

async function request<T>(
  path: string,
  init?: RequestInit,
  cfgOverrides?: Partial<ClientConfig>,
): Promise<T> {
  const cfg = defaultConfig(cfgOverrides);
  if (cfg.mode === "static") {
    throw new ApiError(503, "Analysis server requests are disabled in static mode.");
  }

  const doFetch = cfg.fetchFn;
  let res: Response;
  try {
    res = await doFetch(`${cfg.baseUrl}${path}`, {
      credentials: "omit",
      headers: { "Content-Type": "application/json" },
      ...init,
    });
  } catch (err) {
    if (err instanceof Error && err.name === "AbortError") {
      throw err;
    }
    throw new ApiError(0, formatClientError(err));
  }
  if (!res.ok) {
    const body: unknown = await res.json().catch(() => ({}));
    const rawMessage = extractErrorMessage(
      body,
      res.statusText || "Request failed",
    );
    const code = extractErrorCode(body);
    const retryAfter = parseRetryAfterSeconds(res.headers.get("Retry-After"));
    const friendlyMessage = formatHttpErrorMessage(
      res.status,
      rawMessage,
      retryAfter,
    );
    throw new ApiError(res.status, friendlyMessage, retryAfter, code);
  }
  return res.json() as Promise<T>;
}

export function normalizeSeedIndex(raw: unknown): RepoSummary[] {
  const list = Array.isArray(raw)
    ? raw
    : typeof raw === "object" &&
        raw !== null &&
        "repos" in raw &&
        Array.isArray((raw as { repos: unknown }).repos)
      ? (raw as { repos: unknown[] }).repos
      : [];

  const summaries: RepoSummary[] = [];
  list.forEach((entry, idx) => {
    if (typeof entry !== "object" || entry === null) {
      return;
    }
    const item = entry as Partial<SeedIndexEntry>;
    if (typeof item.repo !== "string") {
      return;
    }
    const parts = item.repo.split("/");
    if (parts.length !== 2 || !parts[0] || !parts[1]) {
      return;
    }
    const [owner, name] = parts;
    summaries.push({
      id: -(idx + 1),
      url: `https://github.com/${owner}/${name}`,
      owner,
      name,
      latest_job_id: `seed:${owner}/${name}`,
      created_at: item.date ?? "",
      date: item.date ?? null,
      file_count: typeof item.file_count === "number" ? item.file_count : 0,
      is_seeded: true,
    });
  });
  return summaries;
}

export function seedPayloadToRiskResponse(payload: SeedRepoPayload): RiskResponse {
  const parts = payload.repo.split("/");
  const owner = parts[0] ?? "";
  const name = parts[1] ?? "";
  const files: FileRisk[] = payload.files.map((row) => ({
    file_path: row.path,
    risk_score: 0,
    risk_percentile: row.percentile,
    risk_level: row.level,
    rank: row.rank,
    nloc: row.nloc ?? null,
    reasons: row.reasons ?? [],
    functions: row.functions ?? [],
  }));

  return {
    repo_id: -1,
    owner,
    name,
    url: payload.url || `https://github.com/${owner}/${name}`,
    job_id: `seed:${owner}/${name}`,
    model_name: payload.model_name,
    trained_at: payload.trained_at,
    analysis_date: payload.analysis_date,
    is_seeded: true,
    truncated: Boolean(payload.truncated),
    total_files: payload.total_files ?? files.length,
    files,
  };
}

export async function listSeedRepos(
  fetchFn: typeof fetch = fetch,
): Promise<RepoSummary[]> {
  try {
    const res = await fetchFn("/seed/index.json", {
      method: "GET",
      credentials: "omit",
    });
    if (!res.ok) {
      return [];
    }
    const data: unknown = await res.json();
    return normalizeSeedIndex(data);
  } catch {
    return [];
  }
}

export async function getSeedRisk(
  owner: string,
  name: string,
  fetchFn: typeof fetch = fetch,
): Promise<RiskResponse | null> {
  try {
    const fileName = `${encodeURIComponent(owner)}__${encodeURIComponent(name)}.json`;
    const res = await fetchFn(`/seed/${fileName}`, {
      method: "GET",
      credentials: "omit",
    });
    if (!res.ok) {
      return null;
    }
    const data: unknown = await res.json();
    if (
      typeof data !== "object" ||
      data === null ||
      !("files" in data) ||
      !Array.isArray((data as { files: unknown }).files) ||
      !("repo" in data)
    ) {
      return null;
    }
    return seedPayloadToRiskResponse(data as SeedRepoPayload);
  } catch {
    return null;
  }
}

export function pingHealth(cfgOverrides?: Partial<ClientConfig>): void {
  const cfg = defaultConfig(cfgOverrides);
  if (cfg.mode !== "hybrid") {
    return;
  }
  const doFetch = cfg.fetchFn;
  void doFetch(`${cfg.baseUrl}/health`, {
    method: "GET",
    credentials: "omit",
  }).catch(() => undefined);
}

export const precheckRepo = (
  repoSlug: string,
  signal?: AbortSignal,
  cfgOverrides?: Partial<ClientConfig>,
): Promise<PrecheckResult> =>
  request<PrecheckResult>(
    `/precheck?repo=${encodeURIComponent(repoSlug)}`,
    { signal },
    cfgOverrides,
  );

export const analyzeRepo = (
  repo_url: string,
  force = false,
  signal?: AbortSignal,
  cfgOverrides?: Partial<ClientConfig>,
): Promise<JobCreated> =>
  request<JobCreated>(
    "/analyze",
    {
      method: "POST",
      body: JSON.stringify(force ? { repo_url, force } : { repo_url }),
      signal,
    },
    cfgOverrides,
  );

export const getJob = (
  jobId: string,
  signal?: AbortSignal,
  cfgOverrides?: Partial<ClientConfig>,
): Promise<JobStatus> =>
  request<JobStatus>(
    `/jobs/${encodeURIComponent(jobId)}`,
    { signal },
    cfgOverrides,
  );

export const cancelJob = (
  jobId: string,
  cfgOverrides?: Partial<ClientConfig>,
): Promise<JobStatus> =>
  request<JobStatus>(
    `/jobs/${encodeURIComponent(jobId)}/cancel`,
    { method: "POST" },
    cfgOverrides,
  );

export const listRepos = async (
  cfgOverrides?: Partial<ClientConfig>,
): Promise<RepoSummary[]> => {
  const cfg = defaultConfig(cfgOverrides);
  if (cfg.mode === "static" || cfg.mode === "hybrid") {
    return listSeedRepos(cfg.fetchFn);
  }
  return request<RepoSummary[]>("/repos", undefined, cfg);
};

export const getRisk = (
  repoId: number,
  top = 50,
  compare?: "previous",
  cfgOverrides?: Partial<ClientConfig>,
): Promise<RiskResponse> => {
  const qs = new URLSearchParams({ top: String(top) });
  if (compare) {
    qs.set("compare", compare);
  }
  return request<RiskResponse>(
    `/repos/${repoId}/risk?${qs.toString()}`,
    undefined,
    cfgOverrides,
  );
};
