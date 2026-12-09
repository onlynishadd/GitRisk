import type { JobStage, JobStatus } from "../api/types";

interface StageDef {
  key: Exclude<JobStage, "queued" | "done">;
  label: string;
}

const PIPELINE_STAGES: StageDef[] = [
  { key: "cloning", label: "Cloning repository" },
  { key: "checking_history", label: "Checking history" },
  { key: "building_dataset", label: "Building dataset" },
  { key: "training", label: "Training model" },
  { key: "ranking", label: "Ranking files" },
];

const STAGE_ORDER: Record<JobStage, number> = {
  queued: -1,
  cloning: 0,
  checking_history: 1,
  building_dataset: 2,
  training: 3,
  ranking: 4,
  done: 5,
};

interface JobProgressProps {
  job: JobStatus | null;
  error: string | null;
}

export function JobProgress({ job, error }: JobProgressProps) {
  const activeStage: JobStage = job?.stage ?? "queued";
  const currentIdx = STAGE_ORDER[activeStage];
  const isFailed = job?.status === "failed" || error !== null;
  const displayError = job?.error ?? error;

  return (
    <section className="card progress-card" aria-label="Analysis progress">
      <div className="progress-header">
        <h2 className="section-title">
          {isFailed ? "Analysis failed" : "Analyzing repository"}
        </h2>
        <span className={`stage-pill${isFailed ? " stage-pill-failed" : ""}`}>
          {job ? `${job.status} · ${job.stage}` : "starting"}
        </span>
      </div>

      <ol className="stage-list">
        {PIPELINE_STAGES.map((step, index) => {
          let stateClass = "pending";
          let statusSymbol = String(index + 1);

          if (job?.status === "done" || currentIdx > index) {
            stateClass = "done";
            statusSymbol = "✓";
          } else if (currentIdx === index) {
            stateClass = isFailed ? "failed" : "active";
            statusSymbol = isFailed ? "!" : "●";
          }

          return (
            <li
              key={step.key}
              className={`stage-item stage-${stateClass}`}
              aria-current={currentIdx === index && !isFailed ? "step" : undefined}
            >
              <span className="stage-badge" aria-hidden="true">
                {statusSymbol}
              </span>
              <span className="stage-name">{step.label}</span>
            </li>
          );
        })}
      </ol>

      {isFailed && displayError && (
        <div className="error-banner" role="alert">
          <strong>Error:</strong> {displayError}
        </div>
      )}
    </section>
  );
}
