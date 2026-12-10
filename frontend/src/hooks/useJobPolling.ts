import { useEffect, useState } from "react";
import { getJob } from "../api/client";
import type { JobStatus } from "../api/types";

const POLL_INTERVAL_MS = 2000;
const POLL_TIMEOUT_MS = 15 * 60_000;

interface PollState {
  targetJobId: string | null;
  job: JobStatus | null;
  error: string | null;
}

export function useJobPolling(jobId: string | null): {
  job: JobStatus | null;
  error: string | null;
} {
  const [state, setState] = useState<PollState>({
    targetJobId: null,
    job: null,
    error: null,
  });

  useEffect(() => {
    if (!jobId) {
      return;
    }

    let cancelled = false;
    const started = Date.now();
    let timerId: number | undefined;

    const poll = async (): Promise<void> => {
      if (Date.now() - started > POLL_TIMEOUT_MS) {
        if (timerId !== undefined) {
          window.clearInterval(timerId);
        }
        if (!cancelled) {
          setState({
            targetJobId: jobId,
            job: null,
            error: "Timed out waiting for the analysis.",
          });
        }
        return;
      }

      try {
        const next = await getJob(jobId);
        if (cancelled) {
          return;
        }
        setState({ targetJobId: jobId, job: next, error: null });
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
        if (timerId !== undefined) {
          window.clearInterval(timerId);
        }
        if (!cancelled) {
          const message =
            err instanceof Error ? err.message : "Failed to reach analysis backend.";
          setState({ targetJobId: jobId, job: null, error: message });
        }
      }
    };

    void poll();
    timerId = window.setInterval(() => {
      void poll();
    }, POLL_INTERVAL_MS);

    return () => {
      cancelled = true;
      if (timerId !== undefined) {
        window.clearInterval(timerId);
      }
    };
  }, [jobId]);

  if (!jobId || state.targetJobId !== jobId) {
    return { job: null, error: null };
  }
  return { job: state.job, error: state.error };
}
