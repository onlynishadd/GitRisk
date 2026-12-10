import { type FormEvent, Suspense, lazy, useMemo, useState } from "react";
import type { RepoSummary } from "../api/types";
import { INITIAL_SAVED_REPOS } from "../lib/constants";
import { parseGitHubRepoUrl } from "../lib/paths";

const AllReposList = lazy(() => import("./AllReposList"));

interface RepoFormProps {
  urlInput: string;
  isRunning: boolean;
  repos: RepoSummary[];
  selectedRepoId: number | null;
  onUrlChange: (value: string) => void;
  onAnalyze: (repoUrl: string) => void;
  onSelectRepo: (repoId: number) => void;
  onValidationFail: () => void;
}

export function RepoForm({
  urlInput,
  isRunning,
  repos,
  selectedRepoId,
  onUrlChange,
  onAnalyze,
  onSelectRepo,
  onValidationFail,
}: RepoFormProps) {
  const [validationError, setValidationError] = useState<string | null>(null);
  const [showAllRepos, setShowAllRepos] = useState(false);

  const handleSubmit = (event: FormEvent<HTMLFormElement>): void => {
    event.preventDefault();
    const parsed = parseGitHubRepoUrl(urlInput);
    if (!parsed) {
      onValidationFail();
      setValidationError(
        "Enter a valid GitHub repository URL like https://github.com/owner/repo",
      );
      return;
    }
    setValidationError(null);
    onAnalyze(parsed.canonicalUrl);
  };

  const finishedRepos = useMemo(() => {
    return repos
      .filter((repo) => repo.latest_job_id !== null)
      .sort((a, b) => {
        const timeDiff = Date.parse(b.created_at) - Date.parse(a.created_at);
        if (Number.isFinite(timeDiff) && timeDiff !== 0) {
          return timeDiff;
        }
        return b.id - a.id;
      });
  }, [repos]);

  const initialRepos = finishedRepos.slice(0, INITIAL_SAVED_REPOS);
  const hasMoreRepos = finishedRepos.length > INITIAL_SAVED_REPOS;

  return (
    <section className="form-section" aria-label="Analyze a repository">
      <form onSubmit={handleSubmit} className="repo-form" noValidate>
        <div className="field-block">
          <label htmlFor="repo-url-input" className="field-label">
            GitHub repository URL
          </label>
          <div className="input-row">
            <input
              id="repo-url-input"
              type="url"
              value={urlInput}
              onChange={(e) => {
                onUrlChange(e.target.value);
                if (validationError) {
                  setValidationError(null);
                }
              }}
              placeholder="https://github.com/psf/requests"
              aria-invalid={validationError !== null}
              aria-describedby={validationError ? "repo-url-error" : undefined}
              disabled={isRunning}
              className="text-input"
            />
            <button type="submit" disabled={isRunning} className="analyze-btn">
              Analyze
            </button>
          </div>
          {validationError && (
            <p id="repo-url-error" className="inline-error" role="alert">
              {validationError}
            </p>
          )}
        </div>
      </form>

      {finishedRepos.length > 0 && (
        <div className="saved-repos" aria-label="Previously analyzed repositories">
          <span className="saved-repos-label">Previously analyzed</span>
          <div className="saved-repos-list">
            {showAllRepos ? (
              <Suspense fallback={null}>
                <AllReposList
                  repos={finishedRepos}
                  selectedRepoId={selectedRepoId}
                  disabled={isRunning}
                  onSelectRepo={(id) => {
                    setValidationError(null);
                    onSelectRepo(id);
                  }}
                  onCollapse={() => setShowAllRepos(false)}
                />
              </Suspense>
            ) : (
              <>
                {initialRepos.map((repo) => {
                  const isActive = repo.id === selectedRepoId;
                  return (
                    <button
                      key={repo.id}
                      type="button"
                      disabled={isRunning}
                      aria-pressed={isActive}
                      className={`repo-link-btn${isActive ? " is-active" : ""}`}
                      onClick={() => {
                        setValidationError(null);
                        onSelectRepo(repo.id);
                      }}
                    >
                      {repo.owner}/{repo.name}
                    </button>
                  );
                })}
                {hasMoreRepos && (
                  <button
                    type="button"
                    disabled={isRunning}
                    className="repo-toggle-btn"
                    onClick={() => setShowAllRepos(true)}
                  >
                    Show all
                  </button>
                )}
              </>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
