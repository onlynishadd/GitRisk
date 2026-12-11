import { useCallback, useEffect, useRef, useState } from "react";
import {
  API_MODE,
  ApiError,
  analyzeRepo,
  cancelJob,
  getRisk,
  getSeedRisk,
  listRepos,
  pingHealth,
  precheckRepo,
} from "./api/client";
import type { ApiMode, JobStatus, RepoSummary, RiskResponse } from "./api/types";
import { ActionSnippet } from "./components/ActionSnippet";
import { JobProgress } from "./components/JobProgress";
import { NotAnalyzedNotice } from "./components/NotAnalyzedNotice";
import { RepoForm } from "./components/RepoForm";
import { RiskTable } from "./components/RiskTable";
import {
  SERVER_UNREACHABLE_MESSAGE,
  useJobPolling,
} from "./hooks/useJobPolling";
import { APP_NAME, EVALUATION_GUIDE_URL, README_URL } from "./lib/constants";
import { formatClientError } from "./lib/errors";
import { type ParsedRepoSlug, parseGitHubRepoUrl, parseRepoPathname } from "./lib/paths";
import {
  PRECHECK_WAKE_DELAY_MS,
  type PrecheckDisplay,
  type PrecheckScheduler,
  createPrecheckScheduler,
  formatPrecheckOutcome,
  isRepoSeeded,
} from "./lib/precheck";
import { type WakeController, startWakeMonitor } from "./lib/wake";

type AppPhase = "idle" | "analyzing" | "results" | "not_analyzed" | "error";
type ResultsSource = "job" | "saved" | "seed" | null;

interface AppProps {
  apiMode?: ApiMode;
}

function formatTrainedDate(iso: string | null | undefined): string | null {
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

function findMatchingRepo(
  items: readonly RepoSummary[],
  slug: ParsedRepoSlug,
): RepoSummary | undefined {
  return items.find(
    (repo) =>
      repo.latest_job_id !== null &&
      repo.owner.toLowerCase() === slug.owner.toLowerCase() &&
      repo.name.toLowerCase() === slug.name.toLowerCase(),
  );
}

export function App({ apiMode = API_MODE }: AppProps) {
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
  const [selectedRepoSlug, setSelectedRepoSlug] = useState<string | null>(null);
  const [unseededSlug, setUnseededSlug] = useState<ParsedRepoSlug | null>(null);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [jobSessionKey, setJobSessionKey] = useState(0);
  const [startingLabel, setStartingLabel] = useState<string | null>(null);
  const [riskData, setRiskData] = useState<RiskResponse | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [errorCode, setErrorCode] = useState<string | null>(null);
  const [lastSubmittedUrl, setLastSubmittedUrl] = useState<string | null>(null);
  const [lastSubmittedForce, setLastSubmittedForce] = useState(false);
  const [isCancelling, setIsCancelling] = useState(false);
  const [analyzeWaking, setAnalyzeWaking] = useState(false);
  const [analyzeUnreachable, setAnalyzeUnreachable] = useState(false);
  const [precheckDisplay, setPrecheckDisplay] = useState<PrecheckDisplay | null>(
    null,
  );
  const [precheckWaking, setPrecheckWaking] = useState(false);
  const [precheckError, setPrecheckError] = useState<string | null>(null);
  const [isPrecheckingSubmit, setIsPrecheckingSubmit] = useState(false);

  const pendingRiskRef = useRef<RiskResponse | null>(null);
  const revealReadyRef = useRef<boolean>(false);
  const reposRef = useRef<RepoSummary[]>([]);
  const hasPingedHealthRef = useRef(false);
  const analyzeAbortRef = useRef<AbortController | null>(null);
  const analyzeWakeControllerRef = useRef<WakeController | null>(null);
  const precheckSchedulerRef = useRef<PrecheckScheduler | null>(null);
  const submitPrecheckAbortRef = useRef<AbortController | null>(null);

  const {
    job,
    error: pollError,
    isWaking: pollWaking,
    isUnreachable: pollUnreachable,
    isLostJob,
  } = useJobPolling(activeJobId, apiMode);

  const clearAnalyzeTimers = useCallback((): void => {
    analyzeWakeControllerRef.current?.cancel();
    analyzeWakeControllerRef.current = null;
    analyzeAbortRef.current?.abort();
    analyzeAbortRef.current = null;
    submitPrecheckAbortRef.current?.abort();
    submitPrecheckAbortRef.current = null;
  }, []);

  useEffect(() => {
    const scheduler = createPrecheckScheduler(
      (slug, signal) => precheckRepo(slug, signal, { mode: apiMode }),
      {
        onWaking: (waking) => setPrecheckWaking(waking),
        onResult: (_slug, res) => {
          setPrecheckError(null);
          setPrecheckDisplay(formatPrecheckOutcome(res));
        },
        onError: (_slug, err) => {
          setPrecheckDisplay(null);
          setPrecheckError(formatClientError(err));
        },
      },
    );
    precheckSchedulerRef.current = scheduler;
    return () => {
      scheduler.cancel();
      precheckSchedulerRef.current = null;
    };
  }, [apiMode]);

  useEffect(() => {
    return () => {
      clearAnalyzeTimers();
    };
  }, [clearAnalyzeTimers]);

  const commitJobResultsIfReady = useCallback((): void => {
    const fetched = pendingRiskRef.current;
    if (!fetched || !revealReadyRef.current) {
      return;
    }
    setRiskData(fetched);
    setSelectedRepoSlug(`${fetched.owner}/${fetched.name}`);
    setUnseededSlug(null);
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
      const items = await listRepos({ mode: apiMode });
      reposRef.current = items;
      setRepos(items);
      return items;
    } catch {
      return reposRef.current;
    }
  }, [apiMode]);

  const loadSeededRepo = useCallback(
    async (
      owner: string,
      name: string,
      pushHistory = true,
    ): Promise<boolean> => {
      clearAnalyzeTimers();
      precheckSchedulerRef.current?.cancel();
      setPrecheckDisplay(null);
      setPrecheckWaking(false);
      setPrecheckError(null);
      setActiveJobId(null);
      pendingRiskRef.current = null;
      revealReadyRef.current = false;
      setAnalyzeWaking(false);
      setAnalyzeUnreachable(false);
      setErrorMessage(null);
      setStartingLabel(null);

      const seeded = await getSeedRisk(owner, name);
      if (!seeded) {
        return false;
      }
      setRiskData(seeded);
      setUnseededSlug(null);
      setSelectedRepoSlug(`${seeded.owner}/${seeded.name}`);
      setUrlInput(`https://github.com/${seeded.owner}/${seeded.name}`);
      setResultsSource("seed");
      setPhase("results");
      if (pushHistory) {
        pushRepoHistoryPath(seeded.owner, seeded.name);
      }
      return true;
    },
    [clearAnalyzeTimers],
  );

  const loadSavedRepo = useCallback(
    async (repoId: number, pushHistory = true): Promise<void> => {
      clearAnalyzeTimers();
      precheckSchedulerRef.current?.cancel();
      setPrecheckDisplay(null);
      setPrecheckWaking(false);
      setPrecheckError(null);
      setActiveJobId(null);
      pendingRiskRef.current = null;
      revealReadyRef.current = false;
      setAnalyzeWaking(false);
      setAnalyzeUnreachable(false);
      setErrorMessage(null);
      setStartingLabel(null);
      setUnseededSlug(null);

      try {
        const risk = await getRisk(repoId, 500, "previous", { mode: apiMode });
        setRiskData(risk);
        setSelectedRepoSlug(`${risk.owner}/${risk.name}`);
        setUrlInput(`https://github.com/${risk.owner}/${risk.name}`);
        setResultsSource("saved");
        setPhase("results");
        if (pushHistory) {
          pushRepoHistoryPath(risk.owner, risk.name);
        }
      } catch (err) {
        setErrorMessage(formatClientError(err));
        setPhase("error");
      }
    },
    [apiMode, clearAnalyzeTimers],
  );

  const startAnalysis = useCallback(
    async (
      repoUrl: string,
      customStartLabel: string | null = null,
      force = false,
    ): Promise<void> => {
      clearAnalyzeTimers();
      setLastSubmittedUrl(repoUrl);
      setLastSubmittedForce(force);
      setIsCancelling(false);
      setAnalyzeWaking(false);
      setAnalyzeUnreachable(false);
      setErrorMessage(null);
      setErrorCode(null);
      setRiskData(null);
      setUnseededSlug(null);
      pendingRiskRef.current = null;
      revealReadyRef.current = false;
      setSelectedRepoSlug(null);
      setResultsSource(null);
      setActiveJobId(null);
      setStartingLabel(customStartLabel);
      setJobSessionKey((prev) => prev + 1);
      setPhase("analyzing");

      const controller = new AbortController();
      analyzeAbortRef.current = controller;

      if (apiMode === "hybrid") {
        analyzeWakeControllerRef.current = startWakeMonitor({
          onWaking: () => setAnalyzeWaking(true),
          onAbort: () => controller.abort(),
          onUnreachable: () => {
            setAnalyzeWaking(false);
            setAnalyzeUnreachable(true);
            setStartingLabel(null);
            setErrorMessage(SERVER_UNREACHABLE_MESSAGE);
            setPhase("error");
          },
        });
      }

      try {
        const created = await analyzeRepo(
          repoUrl,
          force,
          controller.signal,
          { mode: apiMode },
        );
        clearAnalyzeTimers();
        setAnalyzeWaking(false);
        setAnalyzeUnreachable(false);
        setActiveJobId(created.job_id);
      } catch (err) {
        clearAnalyzeTimers();
        setAnalyzeWaking(false);
        setStartingLabel(null);
        if (err instanceof Error && err.name === "AbortError") {
          setAnalyzeUnreachable(true);
          setErrorMessage(SERVER_UNREACHABLE_MESSAGE);
          setPhase("error");
          return;
        }
        setErrorMessage(formatClientError(err));
        setErrorCode(err instanceof ApiError ? err.code : null);
        setPhase("error");
      }
    },
    [apiMode, clearAnalyzeTimers],
  );

  const openRepoBySlug = useCallback(
    async (
      slug: ParsedRepoSlug,
      knownItems: readonly RepoSummary[],
      pushHistory: boolean,
    ): Promise<void> => {
      if (pushHistory) {
        pushRepoHistoryPath(slug.owner, slug.name);
      }

      if (apiMode === "server") {
        const match = findMatchingRepo(knownItems, slug);
        if (match) {
          await loadSavedRepo(match.id, false);
        } else {
          await startAnalysis(
            `https://github.com/${slug.owner}/${slug.name}`,
            `Starting analysis of ${slug.owner}/${slug.name}`,
          );
        }
        return;
      }

      const match = findMatchingRepo(knownItems, slug);
      const targetOwner = match?.owner ?? slug.owner;
      const targetName = match?.name ?? slug.name;
      const loaded = await loadSeededRepo(targetOwner, targetName, false);
      if (loaded) {
        return;
      }

      if (apiMode === "static") {
        clearAnalyzeTimers();
        setActiveJobId(null);
        setRiskData(null);
        setErrorMessage(null);
        setErrorCode(null);
        setSelectedRepoSlug(`${slug.owner}/${slug.name}`);
        setUrlInput(`https://github.com/${slug.owner}/${slug.name}`);
        setResultsSource(null);
        setUnseededSlug(slug);
        setPhase("not_analyzed");
        return;
      }

      // hybrid mode: non-seeded repository runs on the optional analysis server.
      await startAnalysis(
        `https://github.com/${slug.owner}/${slug.name}`,
        `Starting analysis of ${slug.owner}/${slug.name}`,
      );
    },
    [apiMode, clearAnalyzeTimers, loadSavedRepo, loadSeededRepo, startAnalysis],
  );

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      let items: RepoSummary[] = [];
      try {
        items = await listRepos({ mode: apiMode });
        if (cancelled) return;
        reposRef.current = items;
        setRepos(items);
      } catch {
        // Empty repo list is fine on startup.
      }

      const routeSlug = initialSlug;
      if (!routeSlug || cancelled) {
        return;
      }
      await openRepoBySlug(routeSlug, items, false);
    })();
    return () => {
      cancelled = true;
    };
  }, [apiMode, initialSlug, openRepoBySlug]);

  useEffect(() => {
    const onPopState = (): void => {
      const slug = parseRepoPathname(window.location.pathname);
      if (!slug) {
        clearAnalyzeTimers();
        setActiveJobId(null);
        setErrorMessage(null);
        setRiskData(null);
        setUnseededSlug(null);
        setSelectedRepoSlug(null);
        setResultsSource(null);
        setStartingLabel(null);
        setAnalyzeWaking(false);
        setAnalyzeUnreachable(false);
        setPhase("idle");
        return;
      }
      void openRepoBySlug(slug, reposRef.current, false);
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, [clearAnalyzeTimers, openRepoBySlug]);

  useEffect(() => {
    if (!activeJobId || !job || job.status !== "done") {
      return;
    }

    let cancelled = false;
    void (async () => {
      try {
        const riskPromise = getRisk(job.repo_id, 500, "previous", { mode: apiMode });
        const reposPromise =
          apiMode === "server" ? refreshRepos() : Promise.resolve(reposRef.current);
        const [risk] = await Promise.all([riskPromise, reposPromise]);
        if (cancelled) return;
        pendingRiskRef.current = risk;
        commitJobResultsIfReady();
      } catch (err) {
        if (cancelled) return;
        setErrorMessage(formatClientError(err));
        setPhase("error");
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [activeJobId, apiMode, commitJobResultsIfReady, job, refreshRepos]);

  const handleRevealReady = useCallback(
    (_completedJob: JobStatus): void => {
      revealReadyRef.current = true;
      commitJobResultsIfReady();
    },
    [commitJobResultsIfReady],
  );

  const isJobCancelled = activeJobId !== null && job?.status === "cancelled";
  const effectiveUnreachable = analyzeUnreachable || pollUnreachable;
  const effectiveWaking =
    !isJobCancelled &&
    !effectiveUnreachable &&
    job?.status !== "done" &&
    job?.status !== "failed" &&
    (analyzeWaking || pollWaking);
  const hasJobFailure =
    activeJobId !== null &&
    !isJobCancelled &&
    (pollError !== null || job?.status === "failed");
  const effectivePhase: AppPhase =
    hasJobFailure || effectiveUnreachable ? "error" : phase;
  const effectiveError: string | null = hasJobFailure
    ? (pollError ?? job?.error ?? "Analysis failed.")
    : effectiveUnreachable
      ? SERVER_UNREACHABLE_MESSAGE
      : errorMessage;

  const isRunning = effectivePhase === "analyzing" && !isJobCancelled;

  const handleCancel = async (): Promise<void> => {
    if (!activeJobId || isCancelling) {
      return;
    }
    setIsCancelling(true);
    try {
      await cancelJob(activeJobId, { mode: apiMode });
    } catch (err) {
      setIsCancelling(false);
      setErrorMessage(formatClientError(err));
      setPhase("error");
    }
  };

  const clearOldErrors = (clearSavedResults: boolean): void => {
    clearAnalyzeTimers();
    setActiveJobId(null);
    setAnalyzeWaking(false);
    setAnalyzeUnreachable(false);
    pendingRiskRef.current = null;
    revealReadyRef.current = false;
    setStartingLabel(null);
    setErrorMessage(null);
    setErrorCode(null);
    setUnseededSlug(null);
    if (clearSavedResults || resultsSource === "job") {
      setRiskData(null);
      setSelectedRepoSlug(null);
      setResultsSource(null);
      setPhase("idle");
    } else if (resultsSource === "saved" || resultsSource === "seed") {
      setPhase("results");
    } else {
      setPhase("idle");
    }
  };

  const handleUrlFocus = (): void => {
    if (apiMode === "hybrid" && !hasPingedHealthRef.current) {
      hasPingedHealthRef.current = true;
      pingHealth({ mode: apiMode });
    }
  };

  const handleUrlChange = (value: string): void => {
    setUrlInput(value);
    setPrecheckDisplay(null);
    setPrecheckWaking(false);
    setPrecheckError(null);
    precheckSchedulerRef.current?.schedule(value, apiMode, reposRef.current);
    if (
      effectivePhase === "error" ||
      effectivePhase === "not_analyzed" ||
      activeJobId !== null ||
      resultsSource === "job"
    ) {
      clearOldErrors(false);
    }
  };

  const handleValidationFail = (): void => {
    precheckSchedulerRef.current?.cancel();
    setPrecheckDisplay(null);
    setPrecheckWaking(false);
    setPrecheckError(null);
    clearOldErrors(false);
  };

  const handleFormAnalyze = (canonicalUrl: string): void => {
    const parsed = parseGitHubRepoUrl(canonicalUrl);
    if (!parsed) {
      return;
    }
    if (
      apiMode === "static" ||
      (apiMode === "hybrid" &&
        isRepoSeeded(parsed.owner, parsed.name, reposRef.current))
    ) {
      precheckSchedulerRef.current?.cancel();
      void openRepoBySlug(
        { owner: parsed.owner, name: parsed.name },
        reposRef.current,
        true,
      );
      return;
    }

    void (async () => {
      precheckSchedulerRef.current?.cancel();
      submitPrecheckAbortRef.current?.abort();
      const controller = new AbortController();
      submitPrecheckAbortRef.current = controller;
      setIsPrecheckingSubmit(true);
      setPrecheckError(null);
      setPrecheckWaking(false);

      const wakeTimer = setTimeout(() => {
        if (!controller.signal.aborted) {
          setPrecheckWaking(true);
        }
      }, PRECHECK_WAKE_DELAY_MS);

      try {
        const res = await precheckRepo(
          `${parsed.owner}/${parsed.name}`,
          controller.signal,
          { mode: apiMode },
        );
        clearTimeout(wakeTimer);
        setPrecheckWaking(false);
        setIsPrecheckingSubmit(false);
        if (controller.signal.aborted) {
          return;
        }
        const display = formatPrecheckOutcome(res);
        setPrecheckDisplay(display);
        if (res.tier === "unsupported") {
          return;
        }
      } catch (err) {
        clearTimeout(wakeTimer);
        setPrecheckWaking(false);
        setIsPrecheckingSubmit(false);
        if (err instanceof Error && err.name === "AbortError") {
          return;
        }
        setPrecheckDisplay(null);
        setPrecheckError(formatClientError(err));
        return;
      }

      if (apiMode === "hybrid") {
        await openRepoBySlug(
          { owner: parsed.owner, name: parsed.name },
          reposRef.current,
          true,
        );
        return;
      }
      await startAnalysis(canonicalUrl);
    })();
  };

  const handleSelectRepo = (repo: RepoSummary): void => {
    if (repo.is_seeded || apiMode !== "server") {
      void openRepoBySlug(
        { owner: repo.owner, name: repo.name },
        reposRef.current,
        true,
      );
      return;
    }
    void loadSavedRepo(repo.id, true);
  };

  const handleRetry = (): void => {
    const candidate = urlInput.trim() || lastSubmittedUrl;
    if (candidate) {
      void startAnalysis(candidate, null, lastSubmittedForce);
    }
  };

  const showProgressArea =
    effectivePhase === "analyzing" ||
    (effectivePhase === "error" && (activeJobId !== null || effectiveUnreachable));
  const showNonJobError =
    effectivePhase === "error" &&
    activeJobId === null &&
    !effectiveUnreachable &&
    effectiveError !== null;
  const showNotAnalyzed = effectivePhase === "not_analyzed" && unseededSlug !== null;
  const showResults = effectivePhase === "results" && riskData !== null;

  const isSeededView =
    (apiMode === "static" || apiMode === "hybrid") && Boolean(riskData?.is_seeded);
  const showAnalyzeAgain =
    apiMode === "server" || (apiMode === "hybrid" && !riskData?.is_seeded);

  const formattedDate = riskData
    ? formatTrainedDate(riskData.analysis_date ?? riskData.trained_at)
    : null;
  const footerParts = isSeededView
    ? [
        formattedDate
          ? `Results are from ${formattedDate}`
          : "Results are from an earlier analysis",
        "Run GitRisk yourself for the latest",
        "Scores rank files within this repository; they are not probabilities.",
      ]
    : riskData?.mode === "heuristic"
      ? [
          "Heuristic ranking (size, complexity, churn, and bug-fix history)",
          "Scores rank files within this repository; they are not probabilities.",
        ]
      : [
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
        <a
          href="/"
          className="wordmark"
          onClick={(e) => {
            if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) {
              return;
            }
            e.preventDefault();
            if (window.location.pathname !== "/") {
              window.history.pushState({}, "", "/");
            }
            clearOldErrors(true);
            precheckSchedulerRef.current?.cancel();
            setPrecheckDisplay(null);
            setPrecheckWaking(false);
            setPrecheckError(null);
            setUrlInput("");
          }}
        >
          {APP_NAME}
        </a>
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
          apiMode={apiMode}
          urlInput={urlInput}
          isRunning={isRunning || isPrecheckingSubmit}
          repos={repos}
          selectedRepoSlug={selectedRepoSlug}
          precheckDisplay={precheckDisplay}
          precheckWaking={precheckWaking}
          precheckError={precheckError}
          onUrlChange={handleUrlChange}
          onUrlFocus={handleUrlFocus}
          onAnalyze={handleFormAnalyze}
          onSelectRepo={handleSelectRepo}
          onValidationFail={handleValidationFail}
        />

        {showProgressArea && (
          <JobProgress
            key={jobSessionKey}
            job={job}
            error={effectiveError}
            errorCode={errorCode}
            startingLabel={startingLabel}
            isCancelling={isCancelling}
            isWaking={effectiveWaking}
            isUnreachable={effectiveUnreachable}
            isLostJob={isLostJob}
            onCancel={() => void handleCancel()}
            onRevealReady={handleRevealReady}
            onRetry={handleRetry}
          />
        )}

        {showNonJobError && effectiveError && (
          <section className="progress-section is-failed" role="alert">
            <div className="failure-panel">
              <p className="failure-message">{effectiveError}</p>
              {errorCode === "not_found" ||
              /not found or not public/i.test(effectiveError) ? (
                <p className="failure-hint">
                  Check the URL is a public GitHub repository and try again.
                </p>
              ) : /run GitRisk locally/i.test(effectiveError) ? (
                <p className="failure-hint">
                  See setup instructions in the{" "}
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
              ) : null}
              {lastSubmittedUrl && (
                <button type="button" className="retry-btn" onClick={handleRetry}>
                  Try again
                </button>
              )}
            </div>
          </section>
        )}

        {showNotAnalyzed && unseededSlug && (
          <>
            <hr className="section-rule" />
            <NotAnalyzedNotice
              owner={unseededSlug.owner}
              name={unseededSlug.name}
            />
          </>
        )}

        {showResults && riskData && (
          <>
            <hr className="section-rule" />
            <RiskTable
              key={riskData.job_id}
              files={riskData.files}
              repoSlug={`${riskData.owner}/${riskData.name}`}
              modelName={riskData.model_name}
              trainedAt={riskData.analysis_date ?? riskData.trained_at}
              previousRunAt={riskData.previous_run_at ?? null}
              analysisMode={riskData.mode ?? "model"}
              modeReason={riskData.mode_reason ?? null}
              onAnalyzeAgain={
                showAnalyzeAgain
                  ? () =>
                      void startAnalysis(
                        `https://github.com/${riskData.owner}/${riskData.name}`,
                        `Starting new analysis of ${riskData.owner}/${riskData.name}`,
                        true,
                      )
                  : undefined
              }
            />
            <ActionSnippet owner={riskData.owner} name={riskData.name} />
            <footer className="results-footer">
              <p className="footer-note">
                {footerParts.join(". ")}
                {riskData.truncated && riskData.total_files
                  ? ` Showing top ${riskData.files.length} of ${riskData.total_files} files.`
                  : ""}
              </p>
            </footer>
          </>
        )}
      </main>
    </div>
  );
}

export default App;
