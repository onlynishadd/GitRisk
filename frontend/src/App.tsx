import { useCallback, useEffect, useRef, useState } from "react";
import { analyzeRepo, cancelJob, getRisk, listRepos } from "./api/client";
import type { JobStatus, RepoSummary, RiskResponse } from "./api/types";
import { ActionSnippet } from "./components/ActionSnippet";
import { JobProgress } from "./components/JobProgress";
import { RepoForm } from "./components/RepoForm";
import { RiskTable } from "./components/RiskTable";
import { useJobPolling } from "./hooks/useJobPolling";
import { APP_NAME, EVALUATION_GUIDE_URL } from "./lib/constants";
import { parseRepoPathname } from "./lib/paths";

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

function pushRepoHistoryPath(owner: string, name: string): void {
  if (typeof window === "undefined") {
    return;
  }
  const target = `/${owner}/${name}`;
  if (window.location.pathname !== target) {
    window.history.pushState({ owner, name }, "", target);
  }
}

export function App() {
  const [initialSlug] = useState(() =>
    typeof window !== "undefined"
      ? parseRepoPathname(window.location.pathname)
      : null,
  );
  const [urlInput, setUrlInput] = useState(() =>
    initialSlug
      ? `https://github.com/${initialSlug.owner}/${initialSlug.name}`
      : "",
  );
  const [phase, setPhase] = useState<AppPhase>("idle");
  const [resultsSource, setResultsSource] = useState<ResultsSource>(null);
  const [repos, setRepos] = useState<RepoSummary[]>([]);
  const [selectedRepoId, setSelectedRepoId] = useState<number | null>(null);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [jobSessionKey, setJobSessionKey] = useState(0);
  const [startingLabel, setStartingLabel] = useState<string | null>(null);
  const [riskData, setRiskData] = useState<RiskResponse | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [lastSubmittedUrl, setLastSubmittedUrl] = useState<string | null>(null);
  const [lastSubmittedForce, setLastSubmittedForce] = useState(false);
  const [isCancelling, setIsCancelling] = useState(false);

  const pendingRiskRef = useRef<RiskResponse | null>(null);
  const revealReadyRef = useRef<boolean>(false);
  const reposRef = useRef<RepoSummary[]>([]);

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
    setStartingLabel(null);
    pendingRiskRef.current = null;
    revealReadyRef.current = false;
    pushRepoHistoryPath(fetched.owner, fetched.name);
  }, []);

  const refreshRepos = useCallback(async (): Promise<RepoSummary[]> => {
    try {
      const items = await listRepos();
      reposRef.current = items;
      setRepos(items);
      return items;
    } catch {
      return reposRef.current;
    }
  }, []);

  const loadSavedRepo = useCallback(
    async (repoId: number, pushHistory = true): Promise<void> => {
      setActiveJobId(null);
      pendingRiskRef.current = null;
      revealReadyRef.current = false;
      setErrorMessage(null);
      setStartingLabel(null);
      setSelectedRepoId(repoId);

      try {
        const risk = await getRisk(repoId, 500, "previous");
        setRiskData(risk);
        setUrlInput(`https://github.com/${risk.owner}/${risk.name}`);
        setResultsSource("saved");
        setPhase("results");
        if (pushHistory) {
          pushRepoHistoryPath(risk.owner, risk.name);
        }
      } catch (err) {
        setErrorMessage(
          err instanceof Error ? err.message : "Failed to load repository risks.",
        );
        setPhase("error");
      }
    },
    [],
  );

  const startAnalysis = useCallback(
    async (
      repoUrl: string,
      customStartLabel: string | null = null,
      force = false,
    ): Promise<void> => {
      setLastSubmittedUrl(repoUrl);
      setLastSubmittedForce(force);
      setIsCancelling(false);
      setErrorMessage(null);
      setRiskData(null);
      pendingRiskRef.current = null;
      revealReadyRef.current = false;
      setSelectedRepoId(null);
      setResultsSource(null);
      setActiveJobId(null);
      setStartingLabel(customStartLabel);
      setJobSessionKey((prev) => prev + 1);
      setPhase("analyzing");

      try {
        const created = await analyzeRepo(repoUrl, force);
        setActiveJobId(created.job_id);
      } catch (err) {
        setStartingLabel(null);
        setErrorMessage(
          err instanceof Error ? err.message : "Unable to start analysis.",
        );
        setPhase("error");
      }
    },
    [],
  );

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      let items: RepoSummary[] = [];
      try {
        items = await listRepos();
        if (cancelled) return;
        reposRef.current = items;
        setRepos(items);
      } catch {
        // Empty saved repo list is fine on startup.
      }

      const routeSlug = initialSlug;
      if (!routeSlug || cancelled) {
        return;
      }
      const match = items.find(
        (repo) =>
          repo.latest_job_id !== null &&
          repo.owner.toLowerCase() === routeSlug.owner.toLowerCase() &&
          repo.name.toLowerCase() === routeSlug.name.toLowerCase(),
      );
      if (match) {
        await loadSavedRepo(match.id, false);
      } else {
        await startAnalysis(
          `https://github.com/${routeSlug.owner}/${routeSlug.name}`,
          `Starting analysis of ${routeSlug.owner}/${routeSlug.name}`,
        );
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [initialSlug, loadSavedRepo, startAnalysis]);

  useEffect(() => {
    const onPopState = (): void => {
      const slug = parseRepoPathname(window.location.pathname);
      if (!slug) {
        setActiveJobId(null);
        setErrorMessage(null);
        setRiskData(null);
        setSelectedRepoId(null);
        setResultsSource(null);
        setStartingLabel(null);
        setPhase("idle");
        return;
      }
      const match = reposRef.current.find(
        (repo) =>
          repo.latest_job_id !== null &&
          repo.owner.toLowerCase() === slug.owner.toLowerCase() &&
          repo.name.toLowerCase() === slug.name.toLowerCase(),
      );
      if (match) {
        void loadSavedRepo(match.id, false);
      }
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, [loadSavedRepo]);

  useEffect(() => {
    if (!activeJobId || !job || job.status !== "done") {
      return;
    }

    let cancelled = false;
    void (async () => {
      try {
        const [risk] = await Promise.all([
          getRisk(job.repo_id, 500, "previous"),
          refreshRepos(),
        ]);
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

  const isJobCancelled = activeJobId !== null && job?.status === "cancelled";
  const hasJobFailure =
    activeJobId !== null &&
    !isJobCancelled &&
    (pollError !== null || job?.status === "failed");
  const effectivePhase: AppPhase = hasJobFailure ? "error" : phase;
  const effectiveError: string | null = hasJobFailure
    ? (pollError ?? job?.error ?? "Analysis failed.")
    : errorMessage;

  const isRunning = effectivePhase === "analyzing" && !isJobCancelled;

  const handleCancel = async (): Promise<void> => {
    if (!activeJobId || isCancelling) {
      return;
    }
    setIsCancelling(true);
    try {
      await cancelJob(activeJobId);
    } catch (err) {
      setIsCancelling(false);
      setErrorMessage(
        err instanceof Error ? err.message : "Unable to cancel analysis.",
      );
      setPhase("error");
    }
  };

  const clearOldErrors = (clearSavedResults: boolean): void => {
    setActiveJobId(null);
    pendingRiskRef.current = null;
    revealReadyRef.current = false;
    setStartingLabel(null);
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

  const handleRetry = (): void => {
    const candidate = urlInput.trim() || lastSubmittedUrl;
    if (candidate) {
      void startAnalysis(candidate, null, lastSubmittedForce);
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
          onSelectRepo={(id) => void loadSavedRepo(id, true)}
          onValidationFail={handleValidationFail}
        />

        {showProgressArea && (
          <JobProgress
            key={jobSessionKey}
            job={job}
            error={effectiveError}
            startingLabel={startingLabel}
            isCancelling={isCancelling}
            onCancel={() => void handleCancel()}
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
            <RiskTable
              key={riskData.job_id}
              files={riskData.files}
              repoSlug={`${riskData.owner}/${riskData.name}`}
              modelName={riskData.model_name}
              trainedAt={riskData.trained_at}
              previousRunAt={riskData.previous_run_at ?? null}
              onAnalyzeAgain={() =>
                void startAnalysis(
                  `https://github.com/${riskData.owner}/${riskData.name}`,
                  `Starting new analysis of ${riskData.owner}/${riskData.name}`,
                  true,
                )
              }
            />
            <ActionSnippet owner={riskData.owner} name={riskData.name} />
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
