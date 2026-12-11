import { type FormEvent, Suspense, lazy, useMemo, useState } from "react";
import type { ApiMode, RepoSummary } from "../api/types";
import { INITIAL_SAVED_REPOS, RUN_IT_YOURSELF_URL } from "../lib/constants";
import { parseGitHubRepoUrl } from "../lib/paths";
import type { PrecheckDisplay } from "../lib/precheck";

const AllReposList = lazy(() => import("./AllReposList"));

interface RepoFormProps {
  apiMode: ApiMode;
  urlInput: string;
  isRunning: boolean;
  repos: RepoSummary[];
  selectedRepoSlug: string | null;
  precheckDisplay?: PrecheckDisplay | null;
  precheckWaking?: boolean;
  precheckError?: string | null;
  onUrlChange: (value: string) => void;
  onUrlFocus?: () => void;
  onAnalyze: (repoUrl: string) => void;
  onSelectRepo: (repo: RepoSummary) => void;
  onValidationFail: () => void;
}

export function RepoForm({
  apiMode,
  urlInput,
  isRunning,
  repos,
  selectedRepoSlug,
  precheckDisplay = null,
  precheckWaking = false,
  precheckError = null,
  onUrlChange,
  onUrlFocus,
  onAnalyze,
  onSelectRepo,
  onValidationFail,
}: RepoFormProps) {
  const [validationError, setValidationError] = useState<string | null>(null);
  const [showAllRepos, setShowAllRepos] = useState(false);

  const analyzeDisabled =
    isRunning || Boolean(precheckDisplay?.disableAnalyze);

  const handleSubmit = (event: FormEvent<HTMLFormElement>): void => {
    event.preventDefault();
    if (analyzeDisabled) {
      return;
    }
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
  const repoListLabel =
    apiMode === "server" ? "Previously analyzed" : "Seeded repositories";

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
              onFocus={onUrlFocus}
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
            <button
              type="submit"
              disabled={analyzeDisabled}
              className="analyze-btn"
            >
              Analyze
            </button>
          </div>
          {validationError ? (
            <p id="repo-url-error" className="inline-error" role="alert">
              {validationError}
            </p>
          ) : precheckWaking ? (
            <p className="precheck-line precheck-waking" role="status">
              Waking the analysis server, this can take about a minute.
            </p>
          ) : precheckDisplay ? (
            <p
              className={`precheck-line precheck-${precheckDisplay.tier}`}
              role={precheckDisplay.tier === "unsupported" ? "status" : undefined}
            >
              {precheckDisplay.text}
              {precheckDisplay.showRunItYourself && (
                <>
                  {" "}
                  <a
                    href={RUN_IT_YOURSELF_URL}
                    target="_blank"
                    rel="noreferrer"
                    className="header-link"
                  >
                    Run it yourself
                  </a>
                </>
              )}
            </p>
          ) : precheckError ? (
            <p className="precheck-line precheck-waking" role="status">
              {precheckError}
            </p>
          ) : null}
        </div>
      </form>

      {finishedRepos.length > 0 && (
        <div className="saved-repos" aria-label={repoListLabel}>
          <span className="saved-repos-label">{repoListLabel}</span>
          <div className="saved-repos-list">
            {showAllRepos ? (
              <Suspense fallback={null}>
                <AllReposList
                  repos={finishedRepos}
                  selectedRepoSlug={selectedRepoSlug}
                  disabled={isRunning}
                  onSelectRepo={(repo) => {
                    setValidationError(null);
                    onSelectRepo(repo);
                  }}
                  onCollapse={() => setShowAllRepos(false)}
                />
              </Suspense>
            ) : (
              <>
                {initialRepos.map((repo) => {
                  const slug = `${repo.owner}/${repo.name}`;
                  const isActive =
                    selectedRepoSlug !== null &&
                    selectedRepoSlug.toLowerCase() === slug.toLowerCase();
                  return (
                    <a
                      key={slug}
                      href={`/${slug}`}
                      aria-current={isActive ? "page" : undefined}
                      aria-disabled={isRunning || undefined}
                      className={`repo-link-btn${isActive ? " is-active" : ""}${
                        isRunning ? " is-disabled" : ""
                      }`}
                      onClick={(e) => {
                        if (
                          e.metaKey ||
                          e.ctrlKey ||
                          e.shiftKey ||
                          e.altKey ||
                          e.button !== 0
                        ) {
                          return;
                        }
                        e.preventDefault();
                        if (!isRunning) {
                          setValidationError(null);
                          onSelectRepo(repo);
                        }
                      }}
                    >
                      {slug}
                    </a>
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
