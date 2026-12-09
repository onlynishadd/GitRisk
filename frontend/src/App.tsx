import { useCallback, useEffect, useState } from "react";
import { analyzeRepo, getRisk, listRepos } from "./api/client";
import type { FileRisk, RepoSummary, RiskResponse } from "./api/types";
import { FileDetail } from "./components/FileDetail";
import { JobProgress } from "./components/JobProgress";
import { RepoForm } from "./components/RepoForm";
import { RiskTable } from "./components/RiskTable";
import { useJobPolling } from "./hooks/useJobPolling";

type AppPhase = "idle" | "analyzing" | "results" | "error";
type ResultsSource = "job" | "saved" | null;

export function App() {
  const [phase, setPhase] = useState<AppPhase>("idle");
  const [resultsSource, setResultsSource] = useState<ResultsSource>(null);
  const [repos, setRepos] = useState<RepoSummary[]>([]);
  const [selectedRepoId, setSelectedRepoId] = useState<number | null>(null);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [riskData, setRiskData] = useState<RiskResponse | null>(null);
  const [selectedFile, setSelectedFile] = useState<FileRisk | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [loadingResults, setLoadingResults] = useState(false);

  const { job, error: pollError } = useJobPolling(activeJobId);

  const refreshRepos = useCallback(async (): Promise<void> => {
    try {
      const items = await listRepos();
      setRepos(items);
    } catch {
      // Initial empty repo list is fine when the API is starting up.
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
        // Initial empty repo list is fine when the API is starting up.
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
      setLoadingResults(true);
      try {
        const [risk] = await Promise.all([getRisk(job.repo_id, 100), refreshRepos()]);
        if (cancelled) return;
        setRiskData(risk);
        setSelectedRepoId(risk.repo_id);
        setSelectedFile(risk.files[0] ?? null);
        setResultsSource("job");
        setPhase("results");
        setActiveJobId(null);
      } catch (err) {
        if (cancelled) return;
        setErrorMessage(
          err instanceof Error ? err.message : "Failed to load risk results.",
        );
        setPhase("error");
      } finally {
        if (!cancelled) {
          setLoadingResults(false);
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [activeJobId, job, refreshRepos]);

  const effectivePhase: AppPhase =
    activeJobId !== null && (pollError !== null || job?.status === "failed")
      ? "error"
      : phase;
  const effectiveError: string | null =
    activeJobId !== null && (pollError !== null || job?.status === "failed")
      ? (pollError ?? job?.error ?? "Analysis failed.")
      : errorMessage;

  const handleClearJobState = (): void => {
    setActiveJobId(null);
    setErrorMessage(null);
    if (resultsSource === "job") {
      setRiskData(null);
      setSelectedFile(null);
      setSelectedRepoId(null);
      setResultsSource(null);
      setPhase("idle");
      return;
    }
    if (resultsSource !== "saved") {
      setPhase("idle");
    }
  };

  const handleAnalyze = async (repoUrl: string): Promise<void> => {
    setErrorMessage(null);
    setRiskData(null);
    setSelectedFile(null);
    setSelectedRepoId(null);
    setResultsSource(null);
    setActiveJobId(null);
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

  const handleSelectRepo = async (repoId: number): Promise<void> => {
    setActiveJobId(null);
    setErrorMessage(null);
    setResultsSource(null);
    setSelectedRepoId(repoId);
    setLoadingResults(true);

    try {
      const risk = await getRisk(repoId, 100);
      setRiskData(risk);
      setSelectedFile(risk.files[0] ?? null);
      setResultsSource("saved");
      setPhase("results");
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Failed to load repository risks.",
      );
      setPhase("error");
    } finally {
      setLoadingResults(false);
    }
  };

  const isRunning = effectivePhase === "analyzing";

  return (
    <div className="page-shell">
      <header className="app-header">
        <div className="header-inner">
          <h1 className="app-title">CodeRisk AI</h1>
          <p className="app-subtitle">
            Relative within-repository defect risk ranking and SHAP file explanations
          </p>
        </div>
      </header>

      <main className="main-content">
        <RepoForm
          isRunning={isRunning}
          repos={repos}
          selectedRepoId={selectedRepoId}
          onAnalyze={handleAnalyze}
          onSelectRepo={handleSelectRepo}
          onClearJobState={handleClearJobState}
        />

        {loadingResults && (
          <section className="card status-card" aria-live="polite">
            <p className="muted-note">Loading ranked repository files...</p>
          </section>
        )}

        {(effectivePhase === "analyzing" ||
          (effectivePhase === "error" && activeJobId !== null)) &&
          !loadingResults && (
            <JobProgress job={job} error={effectiveError} />
          )}

        {effectivePhase === "error" && activeJobId === null && effectiveError && (
          <section className="card error-card" role="alert">
            <h2 className="section-title">Request failed</h2>
            <p className="error-text">{effectiveError}</p>
          </section>
        )}

        {effectivePhase === "idle" && !loadingResults && (
          <section className="card idle-card">
            <p className="muted-note">
              Enter a GitHub repository URL above to clone its history, train a
              per-repository risk model, and rank files by relative risk percentile.
            </p>
          </section>
        )}

        {effectivePhase === "results" && riskData && !loadingResults && (
          <div className="results-section">
            <div className="results-meta">
              <div>
                <h2 className="repo-heading">
                  {riskData.owner}/{riskData.name}
                </h2>
                <p className="repo-submeta">
                  {riskData.files.length} ranked files ·{" "}
                  {riskData.trained_at
                    ? `Model trained ${new Date(riskData.trained_at).toLocaleString()}`
                    : "Completed"}
                </p>
              </div>
              <p className="band-legend">
                Bands by rank percentile: top 10% High · next 20% Medium · rest Low
              </p>
            </div>

            <div className="results-grid">
              <RiskTable
                files={riskData.files}
                selectedFilePath={selectedFile?.file_path ?? null}
                onSelectFile={setSelectedFile}
              />
              <FileDetail file={selectedFile} />
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

export default App;
