import { useEffect, useState } from "react";
import { API_MODE, ApiError, getJob } from "../api/client";
import type { ApiMode, JobStatus } from "../api/types";
import {
  SERVER_UNREACHABLE_MS,
  WAKE_NOTICE_DELAY_MS,
  type WakeController,
  startWakeMonitor,
} from "../lib/wake";

export const POLL_INTERVAL_MS = 2000;
export const POLL_TIMEOUT_MS = 15 * 60_000;
export { SERVER_UNREACHABLE_MS, WAKE_NOTICE_DELAY_MS };

export const SERVER_RESTARTED_MESSAGE =
  "The server restarted and lost this analysis.";
export const SERVER_UNREACHABLE_MESSAGE =
  "The analysis server isn't responding. Try again in a minute, or run GitRisk yourself";

interface PollState {
  targetJobId: string | null;
  job: JobStatus | null;
  error: string | null;
  isWaking: boolean;
  isUnreachable: boolean;
  isLostJob: boolean;
}

export function useJobPolling(
  jobId: string | null,
  apiMode: ApiMode = API_MODE,
): {
  job: JobStatus | null;
  error: string | null;
  isWaking: boolean;
  isUnreachable: boolean;
  isLostJob: boolean;
} {
  const [state, setState] = useState<PollState>({
    targetJobId: null,
    job: null,
    error: null,
    isWaking: false,
    isUnreachable: false,
    isLostJob: false,
  });

  useEffect(() => {
    if (!jobId || apiMode === "static") {
      return;
    }

    let cancelled = false;
    let isFirstPoll = true;
    const started = Date.now();
    let timerId: number | undefined;
    let wakeController: WakeController | null = null;
    let activeAbort: AbortController | null = null;

    const clearWakeTimers = (): void => {
      wakeController?.cancel();
      wakeController = null;
    };

    const poll = async (): Promise<void> => {
      if (Date.now() - started > POLL_TIMEOUT_MS) {
        clearWakeTimers();
        if (timerId !== undefined) {
          window.clearInterval(timerId);
        }
        if (!cancelled) {
          setState({
            targetJobId: jobId,
            job: null,
            error: "Timed out waiting for the analysis.",
            isWaking: false,
            isUnreachable: false,
            isLostJob: false,
          });
        }
        return;
      }

      const pollAbort = new AbortController();
      activeAbort = pollAbort;
      const watchingFirstHybridPoll = isFirstPoll && apiMode === "hybrid";

      if (watchingFirstHybridPoll) {
        wakeController = startWakeMonitor({
          onWaking: () => {
            if (!cancelled) {
              setState((prev) => ({
                ...prev,
                targetJobId: jobId,
                isWaking: true,
              }));
            }
          },
          onAbort: () => pollAbort.abort(),
          onUnreachable: () => {
            if (timerId !== undefined) {
              window.clearInterval(timerId);
            }
            if (!cancelled) {
              setState({
                targetJobId: jobId,
                job: null,
                error: SERVER_UNREACHABLE_MESSAGE,
                isWaking: false,
                isUnreachable: true,
                isLostJob: false,
              });
            }
          },
        });
      }

      try {
        const next = await getJob(jobId, pollAbort.signal, { mode: apiMode });
        clearWakeTimers();
        isFirstPoll = false;
        if (cancelled) {
          return;
        }
        setState({
          targetJobId: jobId,
          job: next,
          error: null,
          isWaking: false,
          isUnreachable: false,
          isLostJob: false,
        });
        if (
          next.status === "done" ||
          next.status === "failed" ||
          next.status === "cancelled"
        ) {
          if (timerId !== undefined) {
            window.clearInterval(timerId);
          }
        }
      } catch (err) {
        clearWakeTimers();
        isFirstPoll = false;
        if (timerId !== undefined) {
          window.clearInterval(timerId);
        }
        if (cancelled) {
          return;
        }
        if (err instanceof Error && err.name === "AbortError") {
          setState({
            targetJobId: jobId,
            job: null,
            error: SERVER_UNREACHABLE_MESSAGE,
            isWaking: false,
            isUnreachable: true,
            isLostJob: false,
          });
          return;
        }
        if (err instanceof ApiError && err.status === 404) {
          setState({
            targetJobId: jobId,
            job: null,
            error: SERVER_RESTARTED_MESSAGE,
            isWaking: false,
            isUnreachable: false,
            isLostJob: true,
          });
          return;
        }
        const message =
          err instanceof Error ? err.message : "Failed to reach analysis backend.";
        setState({
          targetJobId: jobId,
          job: null,
          error: message,
          isWaking: false,
          isUnreachable: false,
          isLostJob: false,
        });
      }
    };

    void poll();
    timerId = window.setInterval(() => {
      void poll();
    }, POLL_INTERVAL_MS);

    return () => {
      cancelled = true;
      clearWakeTimers();
      activeAbort?.abort();
      if (timerId !== undefined) {
        window.clearInterval(timerId);
      }
    };
  }, [apiMode, jobId]);

  if (!jobId || apiMode === "static" || state.targetJobId !== jobId) {
    return {
      job: null,
      error: null,
      isWaking: false,
      isUnreachable: false,
      isLostJob: false,
    };
  }
  return {
    job: state.job,
    error: state.error,
    isWaking: state.isWaking,
    isUnreachable: state.isUnreachable,
    isLostJob: state.isLostJob,
  };
}
