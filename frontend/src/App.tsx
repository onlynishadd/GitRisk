import { useCallback, useEffect, useRef, useState } from "react";
import { analyzeRepo, getRisk, listRepos } from "./api/client";
import type { JobStatus, RepoSummary, RiskResponse } from "./api/types";
import { JobProgress } from "./components/JobProgress";
import { RepoForm } from "./components/RepoForm";
import { RiskTable } from "./components/RiskTable";
import { useJobPolling } from "./hooks/useJobPolling";
import { APP_NAME, EVALUATION_GUIDE_URL } from "./lib/constants";

type AppPhase = "idle" | "analyzing" | "results" | "error";
type ResultsSource = "job" | "saved" | null;

function formatTrainedDate(iso: string | null): string | null {
  if (!iso) {
    return null;
  }
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) {
    return null;
  }
  return parsed.toLocaleDateString("en-US", {
    year: "numeric",
    month: "short",
    day: "numeric",
  });
}

export function App() {
  const [urlInput, setUrlInput] = useState("");
  const [phase, setPhase] = useState<AppPhase>("idle");
  const [resultsSource, setResultsSource] = useState<ResultsSource>(null);
  const [repos, setRepos] = useState<RepoSummary[]>([]);
  const [selectedRepoId, setSelectedRepoId] = useState<number | null>(null);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [jobSessionKey, setJobSessionKey] = useState(0);
  const [riskData, setRiskData] = useState<RiskResponse | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [lastSubmittedUrl, setLastSubmittedUrl] = useState<string | null>(null);

  const pendingRiskRef = useRef<RiskResponse | null>(null);
  const revealReadyRef = useRef<boolean>(false);

  const { job, error: pollError } = useJobPolling(activeJobId);

  const commitJobResultsIfReady = useCallback((): void => {
    const fetched = pendingRiskRef.current;
    if (!fetched || !revealReadyRef.current) {
      return;
    }
    setRiskData(fetched);
    setSelectedRepoId(fetched.repo_id);
    setResultsSource("job");
    setPhase("results");
    setActiveJobId(null);
    pendingRiskRef.current = null;
    revealReadyRef.current = false;
  }, []);

  const refreshRepos = useCallback(async (): Promise<void> => {
    try {
      const items = await listRepos();
      setRepos(items);
    } catch {
      // Ignore transient startup list failures; user can still submit a URL.
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    listRepos()
      .then((items) => {
        if (!cancelled) {
          setRepos(items);
        }
      })
      .catch(() => {
        // Ignore transient startup list failures.
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!activeJobId || !job || job.status !== "done") {
      return;
    }

    let cancelled = false;
    void (async () => {
      try {
        const [risk] = await Promise.all([getRisk(job.repo_id, 500), refreshRepos()]);
        if (cancelled) return;
        pendingRiskRef.current = risk;
        commitJobResultsIfReady();
      } catch (err) {
        if (cancelled) return;
        setErrorMessage(
          err instanceof Error ? err.message : "Failed to load risk results.",
        );
        setPhase("error");
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [activeJobId, commitJobResultsIfReady, job, refreshRepos]);

  const handleRevealReady = useCallback(
    (_completedJob: JobStatus): void => {
      revealReadyRef.current = true;
      commitJobResultsIfReady();
    },
    [commitJobResultsIfReady],
  );

  const hasJobFailure =
    activeJobId !== null && (pollError !== null || job?.status === "failed");
  const effectivePhase: AppPhase = hasJobFailure ? "error" : phase;
  const effectiveError: string | null = hasJobFailure
    ? (pollError ?? job?.error ?? "Analysis failed.")
    : errorMessage;

  const isRunning = effectivePhase === "analyzing";

  const clearOldErrors = (clearSavedResults: boolean): void => {
    setActiveJobId(null);
    pendingRiskRef.current = null;
    revealReadyRef.current = false;
    setErrorMessage(null);
    if (clearSavedResults || resultsSource === "job") {
      setRiskData(null);
      setSelectedRepoId(null);
      setResultsSource(null);
      setPhase("idle");
    } else if (resultsSource === "saved") {
      setPhase("results");
    } else {
      setPhase("idle");
    }
  };

  const handleUrlChange = (value: string): void => {
    setUrlInput(value);
    if (effectivePhase === "error" || activeJobId !== null || resultsSource === "job") {
      clearOldErrors(false);
    }
  };

  const handleValidationFail = (): void => {
    clearOldErrors(false);
  };

  const startAnalysis = async (repoUrl: string): Promise<void> => {
    setLastSubmittedUrl(repoUrl);
    setErrorMessage(null);
    setRiskData(null);
    pendingRiskRef.current = null;
    revealReadyRef.current = false;
    setSelectedRepoId(null);
    setResultsSource(null);
    setActiveJobId(null);
    setJobSessionKey((prev) => prev + 1);
    setPhase("analyzing");

    try {
      const created = await analyzeRepo(repoUrl);
      setActiveJobId(created.job_id);
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Unable to start analysis.",
      );
      setPhase("error");
    }
  };

  const handleRetry = (): void => {
    const candidate = urlInput.trim() || lastSubmittedUrl;
    if (candidate) {
      void startAnalysis(candidate);
    }
  };

  const handleSelectRepo = async (repoId: number): Promise<void> => {
    setActiveJobId(null);
    pendingRiskRef.current = null;
    revealReadyRef.current = false;
    setErrorMessage(null);
    setSelectedRepoId(repoId);

    try {
      const risk = await getRisk(repoId, 500);
      setRiskData(risk);
      setResultsSource("saved");
      setPhase("results");
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Failed to load repository risks.",
      );
      setPhase("error");
    }
  };

  const showProgressArea =
    effectivePhase === "analyzing" || (effectivePhase === "error" && activeJobId !== null);
  const showNonJobError =
    effectivePhase === "error" && activeJobId === null && effectiveError !== null;
  const showResults = effectivePhase === "results" && riskData !== null;

  const formattedDate = riskData ? formatTrainedDate(riskData.trained_at) : null;
  const footerParts = [
    riskData?.model_name ? `Model ${riskData.model_name}` : null,
    formattedDate ? `trained ${formattedDate}` : null,
    "Scores rank files within this repository; they are not probabilities.",
  ].filter((part): part is string => part !== null);

  return (
    <div className="page-shell">
      <a href="#main-content" className="skip-link">
        Skip to content
      </a>

      <header className="site-header">
        <span className="wordmark">{APP_NAME}</span>
        <a
          href={EVALUATION_GUIDE_URL}
          className="header-link"
          target="_blank"
          rel="noreferrer"
        >
          How reliable is this?
        </a>
      </header>

      <main id="main-content" className="main-content">
        <section className="intro-section" aria-label="Introduction">
          <h1 className="intro-heading">
            Rank a Python repository&apos;s files by relative defect risk.
          </h1>
          <p className="intro-copy">
            Paste a GitHub URL. We read its commit history, train a model on
            that repository alone, and list the files most worth a second look.
          </p>
        </section>

        <RepoForm
          urlInput={urlInput}
          isRunning={isRunning}
          repos={repos}
          selectedRepoId={selectedRepoId}
          onUrlChange={handleUrlChange}
          onAnalyze={(url) => void startAnalysis(url)}
          onSelectRepo={(id) => void handleSelectRepo(id)}
          onValidationFail={handleValidationFail}
        />

        {showProgressArea && (
          <JobProgress
            key={jobSessionKey}
            job={job}
            error={effectiveError}
            onRevealReady={handleRevealReady}
            onRetry={handleRetry}
          />
        )}

        {showNonJobError && effectiveError && (
          <section className="progress-section is-failed" role="alert">
            <div className="failure-panel">
              <p className="failure-message">{effectiveError}</p>
              <p className="failure-hint">
                Check the URL is a public GitHub repository and try again.
              </p>
              {lastSubmittedUrl && (
                <button type="button" className="retry-btn" onClick={handleRetry}>
                  Try again
                </button>
              )}
            </div>
          </section>
        )}

        {showResults && riskData && (
          <>
            <hr className="section-rule" />
            <RiskTable key={riskData.job_id} files={riskData.files} />
            <footer className="results-footer">
              <p className="footer-note">{footerParts.join(". ")}</p>
            </footer>
          </>
        )}
      </main>
    </div>
  );
}

export default App;
