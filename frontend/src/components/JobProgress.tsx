import { useEffect, useMemo, useRef, useState } from "react";
import type { JobStage, JobStatus } from "../api/types";
import { README_URL, RUN_IT_YOURSELF_URL } from "../lib/constants";
import {
  SERVER_RESTARTED_MESSAGE,
  SERVER_UNREACHABLE_MESSAGE,
} from "../hooks/useJobPolling";
import { formatQueuedMessage } from "../lib/errors";
import {
  PIPELINE_STAGES,
  type PipelineStage,
  STAGE_LABELS,
  STAGE_SHORT_LABELS,
  STAGE_WEIGHTS,
  computeProgressState,
  formatProgressTiming,
  isPipelineStage,
  loadStageEstimates,
  recordStageDurations,
} from "../lib/progress";

interface JobProgressProps {
  job: JobStatus | null;
  error: string | null;
  errorCode?: string | null;
  startingLabel?: string | null;
  isCancelling?: boolean;
  isWaking?: boolean;
  isUnreachable?: boolean;
  isLostJob?: boolean;
  onCancel?: () => void;
  onRevealReady: (job: JobStatus) => void;
  onRetry: () => void;
}

function getPrefersReducedMotion(): boolean {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return false;
  }
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

interface ProgressDisplayState {
  overall: number;
  currentStageFraction: number;
  activeIndex: number;
  remainingSeconds: number;
  totalExpectedSeconds: number;
  totalElapsedSec: number;
}

export function JobProgress({
  job,
  error,
  errorCode = null,
  startingLabel = null,
  isCancelling = false,
  isWaking = false,
  isUnreachable = false,
  isLostJob = false,
  onCancel,
  onRevealReady,
  onRetry,
}: JobProgressProps) {
  const estimates = useMemo(() => loadStageEstimates(), []);
  const totalExpectedDefault = useMemo(
    () =>
      PIPELINE_STAGES.reduce(
        (sum, key) => sum + Math.max(0.5, estimates[key]),
        0,
      ),
    [estimates],
  );

  const [display, setDisplay] = useState<ProgressDisplayState>(() => ({
    overall: 0,
    currentStageFraction: 0,
    activeIndex: -1,
    remainingSeconds: totalExpectedDefault,
    totalExpectedSeconds: totalExpectedDefault,
    totalElapsedSec: 0,
  }));

  const startedAtRef = useRef<number | null>(null);
  const stageEnteredAtRef = useRef<number | null>(null);
  const lastStageRef = useRef<JobStage>("queued");
  const maxOverallRef = useRef<number>(0);
  const measuredDurationsRef = useRef<Partial<Record<PipelineStage, number>>>({});
  const recordedJobIdRef = useRef<string | null>(null);
  const revealedJobIdRef = useRef<string | null>(null);

  const activeStage: JobStage = job?.stage ?? "queued";
  const isCancelled = job?.status === "cancelled";
  const isFailed =
    !isCancelled && (job?.status === "failed" || error !== null || isUnreachable || isLostJob);
  const isDone = job?.status === "done";
  const displayError = isUnreachable
    ? SERVER_UNREACHABLE_MESSAGE
    : isLostJob
      ? SERVER_RESTARTED_MESSAGE
      : (job?.error ?? error);
  const reducedMotion = getPrefersReducedMotion();

  useEffect(() => {
    const now = Date.now();
    if (startedAtRef.current === null) {
      startedAtRef.current = now;
    }
    if (stageEnteredAtRef.current === null) {
      stageEnteredAtRef.current = now;
    }

    const prevStage = lastStageRef.current;
    if (activeStage !== prevStage) {
      if (isPipelineStage(prevStage)) {
        measuredDurationsRef.current[prevStage] =
          (now - stageEnteredAtRef.current) / 1000;
      }
      stageEnteredAtRef.current = now;
      lastStageRef.current = activeStage;
    }

    const updateProgressSnapshot = (): void => {
      const currentNow = Date.now();
      const stageStart = stageEnteredAtRef.current ?? currentNow;
      const runStart = startedAtRef.current ?? currentNow;
      const elapsedInStageSec = Math.max(0, (currentNow - stageStart) / 1000);
      const totalElapsedSec = Math.max(0, (currentNow - runStart) / 1000);
      const nextCalc = computeProgressState(
        activeStage,
        elapsedInStageSec,
        estimates,
        maxOverallRef.current,
        isDone,
      );
      if (nextCalc.overall > maxOverallRef.current) {
        maxOverallRef.current = nextCalc.overall;
      }
      setDisplay({
        ...nextCalc,
        totalElapsedSec,
      });
    };

    updateProgressSnapshot();

    if (isDone && job) {
      if (isPipelineStage(lastStageRef.current)) {
        measuredDurationsRef.current[lastStageRef.current] =
          (now - stageEnteredAtRef.current) / 1000;
      }
      if (recordedJobIdRef.current !== job.job_id) {
        recordedJobIdRef.current = job.job_id;
        recordStageDurations(measuredDurationsRef.current);
      }
      if (revealedJobIdRef.current !== job.job_id) {
        const delayMs = reducedMotion ? 0 : 300;
        const timeoutId = window.setTimeout(() => {
          revealedJobIdRef.current = job.job_id;
          onRevealReady(job);
        }, delayMs);
        return () => window.clearTimeout(timeoutId);
      }
      return;
    }

    if (isFailed || isCancelled) {
      return;
    }

    const tickMs = reducedMotion ? 1000 : 200;
    const intervalId = window.setInterval(updateProgressSnapshot, tickMs);
    return () => window.clearInterval(intervalId);
  }, [activeStage, estimates, isCancelled, isDone, isFailed, job, onRevealReady, reducedMotion]);

  const stageLabel = isFailed
    ? "Analysis failed"
    : isCancelled
      ? "Analysis cancelled"
      : isDone
        ? "Analysis complete"
        : isPipelineStage(activeStage)
          ? STAGE_LABELS[activeStage]
          : (startingLabel ?? formatQueuedMessage(job?.queue_position));

  const timingText =
    isFailed || isCancelled
      ? ""
      : formatProgressTiming(
          display.totalElapsedSec,
          display.remainingSeconds,
          display.totalExpectedSeconds,
        );

  const canCancel = Boolean(onCancel && job && !isDone && !isFailed && !isCancelled);

  const activeSegIdx =
    display.activeIndex >= 0
      ? Math.min(display.activeIndex, PIPELINE_STAGES.length - 1)
      : 0;

  return (
    <section
      className={`progress-section${isFailed ? " is-failed" : ""}`}
      aria-label="Analysis progress"
    >
      <div className="progress-meta">
        <span className="progress-stage-label" aria-live="polite">
          {stageLabel}
        </span>
        <div className="progress-meta-right">
          {timingText && <span className="progress-timing">{timingText}</span>}
          {canCancel && onCancel && (
            <button
              type="button"
              className="cancel-btn"
              disabled={isCancelling}
              onClick={onCancel}
            >
              {isCancelling ? "Cancelling..." : "Cancel"}
            </button>
          )}
        </div>
      </div>

      {isWaking && !isFailed && !isCancelled && !isDone && (
        <p className="waking-notice" role="status" aria-live="polite">
          Waking the analysis server, this can take about a minute.
        </p>
      )}

      <div
        className="progress-bar-wrap"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(display.overall)}
        aria-valuetext={stageLabel}
      >
        <div className="progress-segments">
          {PIPELINE_STAGES.map((stage, idx) => {
            let scaleX = 0;
            let stateClass = "seg-pending";

            if (isDone || display.activeIndex > idx) {
              scaleX = 1;
              stateClass = "seg-done";
            } else if (
              display.activeIndex === idx ||
              ((isFailed || isCancelled) && idx === activeSegIdx)
            ) {
              scaleX =
                isFailed || isCancelled
                  ? Math.max(0.08, display.currentStageFraction)
                  : display.currentStageFraction;
              stateClass = isFailed
                ? "seg-failed"
                : isCancelled
                  ? "seg-cancelled"
                  : "seg-active";
            }

            return (
              <div
                key={stage}
                className="progress-segment"
                style={{ flex: `${STAGE_WEIGHTS[stage]} 1 0%` }}
              >
                <div className="progress-track">
                  <div
                    className={`progress-fill ${stateClass}${isDone ? " is-completing" : ""}`}
                    style={{ transform: `scaleX(${scaleX})` }}
                  />
                </div>
                <span
                  className={`segment-short-label${
                    display.activeIndex === idx || isDone ? " is-current" : ""
                  }`}
                >
                  {STAGE_SHORT_LABELS[stage]}
                </span>
              </div>
            );
          })}
        </div>
      </div>

      {isFailed && displayError && (
        <div className="failure-panel" role="alert">
          <p className="failure-message">{displayError}</p>
          {isUnreachable ? (
            <p className="failure-hint">
              Setup instructions are in the{" "}
              <a
                href={README_URL}
                target="_blank"
                rel="noreferrer"
                className="header-link"
              >
                GitRisk README
              </a>
              .
            </p>
          ) : errorCode === "too_large" ||
            errorCode === "clone_timeout" ||
            /Cloning took (?:longer|too long)/i.test(displayError) ? (
            <p className="failure-hint">
              <a
                href={RUN_IT_YOURSELF_URL}
                target="_blank"
                rel="noreferrer"
                className="header-link"
              >
                Run it yourself
              </a>
            </p>
          ) : errorCode === "not_found" ||
            /not found or not public/i.test(displayError) ? (
            <p className="failure-hint">
              Check the URL is a public GitHub repository and try again.
            </p>
          ) : null}
          <button type="button" className="retry-btn" onClick={onRetry}>
            {isLostJob ? "Start again" : "Try again"}
          </button>
        </div>
      )}

      {isCancelled && (
        <div className="cancelled-panel" role="status">
          <p className="cancelled-message">
            Analysis cancelled. Partial clone and temporary files were removed.
          </p>
          <button type="button" className="retry-btn" onClick={onRetry}>
            Start again
          </button>
        </div>
      )}
    </section>
  );
}
