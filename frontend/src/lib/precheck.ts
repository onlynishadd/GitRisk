import type { ApiMode, PrecheckResult, RepoSummary } from "../api/types";
import { parseGitHubRepoUrl } from "./paths";

export const PRECHECK_DEBOUNCE_MS = 600;
export const PRECHECK_WAKE_DELAY_MS = 3000;

export interface PrecheckDisplay {
  tier: PrecheckResult["tier"];
  code: string | null;
  text: string;
  disableAnalyze: boolean;
  showRunItYourself: boolean;
}

export function isRepoSeeded(
  owner: string,
  name: string,
  repos: readonly RepoSummary[],
): boolean {
  return repos.some(
    (repo) =>
      Boolean(repo.is_seeded) &&
      repo.owner.toLowerCase() === owner.toLowerCase() &&
      repo.name.toLowerCase() === name.toLowerCase(),
  );
}

export function formatPrecheckOutcome(result: PrecheckResult): PrecheckDisplay {
  const code = result.codes[0] ?? null;
  const serverMsg = result.messages[0] ?? "";

  if (result.tier === "model") {
    return {
      tier: "model",
      code,
      text: "Eligible: a trained model will rank this repository.",
      disableAnalyze: false,
      showRunItYourself: false,
    };
  }

  if (result.tier === "heuristic") {
    const cleanMsg = serverMsg.trim() || "Short repository history.";
    return {
      tier: "heuristic",
      code,
      text: `Model-free ranking: ${cleanMsg}`,
      disableAnalyze: false,
      showRunItYourself: false,
    };
  }

  return {
    tier: "unsupported",
    code,
    text: serverMsg.trim() || "This repository cannot be analyzed.",
    disableAnalyze: true,
    showRunItYourself: code === "too_large" || code === "clone_timeout",
  };
}

export interface DebouncedPrecheckHandlers {
  onWaking: (isWaking: boolean) => void;
  onResult: (slug: string, result: PrecheckResult) => void;
  onError: (slug: string, err: unknown) => void;
}

export interface PrecheckScheduler {
  schedule: (
    rawUrl: string,
    apiMode: ApiMode,
    repos: readonly RepoSummary[],
  ) => void;
  cancel: () => void;
}

/**
 * Manage debounced (600 ms) repository precheck requests with wake-notice timing and cancellation.
 */
export function createPrecheckScheduler(
  fetcher: (slug: string, signal: AbortSignal) => Promise<PrecheckResult>,
  handlers: DebouncedPrecheckHandlers,
  debounceMs = PRECHECK_DEBOUNCE_MS,
  wakeDelayMs = PRECHECK_WAKE_DELAY_MS,
): PrecheckScheduler {
  let debounceTimer: ReturnType<typeof setTimeout> | null = null;
  let wakeTimer: ReturnType<typeof setTimeout> | null = null;
  let activeAbort: AbortController | null = null;

  const cancel = (): void => {
    if (debounceTimer !== null) {
      clearTimeout(debounceTimer);
      debounceTimer = null;
    }
    if (wakeTimer !== null) {
      clearTimeout(wakeTimer);
      wakeTimer = null;
    }
    activeAbort?.abort();
    activeAbort = null;
  };

  const schedule = (
    rawUrl: string,
    apiMode: ApiMode,
    repos: readonly RepoSummary[],
  ): void => {
    cancel();
    if (apiMode === "static") {
      return;
    }
    const parsed = parseGitHubRepoUrl(rawUrl);
    if (!parsed) {
      return;
    }
    if (isRepoSeeded(parsed.owner, parsed.name, repos)) {
      return;
    }

    const slug = `${parsed.owner}/${parsed.name}`;
    debounceTimer = setTimeout(() => {
      debounceTimer = null;
      const controller = new AbortController();
      activeAbort = controller;

      wakeTimer = setTimeout(() => {
        if (!controller.signal.aborted) {
          handlers.onWaking(true);
        }
      }, wakeDelayMs);

      void fetcher(slug, controller.signal)
        .then((res) => {
          if (wakeTimer !== null) {
            clearTimeout(wakeTimer);
            wakeTimer = null;
          }
          handlers.onWaking(false);
          if (!controller.signal.aborted) {
            handlers.onResult(slug, res);
          }
        })
        .catch((err: unknown) => {
          if (wakeTimer !== null) {
            clearTimeout(wakeTimer);
            wakeTimer = null;
          }
          handlers.onWaking(false);
          if (err instanceof Error && err.name === "AbortError") {
            return;
          }
          if (!controller.signal.aborted) {
            handlers.onError(slug, err);
          }
        });
    }, debounceMs);
  };

  return { schedule, cancel };
}
