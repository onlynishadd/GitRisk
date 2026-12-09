import { type FormEvent, useState } from "react";
import type { RepoSummary } from "../api/types";

const GITHUB_REPO_URL_RE = /^https:\/\/github\.com\/[\w.-]+\/[\w.-]+$/;

interface RepoFormProps {
  isRunning: boolean;
  repos: RepoSummary[];
  selectedRepoId: number | null;
  onAnalyze: (repoUrl: string) => void;
  onSelectRepo: (repoId: number) => void;
  onClearJobState: () => void;
}

export function RepoForm({
  isRunning,
  repos,
  selectedRepoId,
  onAnalyze,
  onSelectRepo,
  onClearJobState,
}: RepoFormProps) {
  const [urlInput, setUrlInput] = useState("https://github.com/psf/requests");
  const [validationError, setValidationError] = useState<string | null>(null);

  const handleSubmit = (event: FormEvent<HTMLFormElement>): void => {
    event.preventDefault();
    const trimmed = urlInput.trim();
    if (!GITHUB_REPO_URL_RE.test(trimmed)) {
      onClearJobState();
      setValidationError(
        "Enter a valid GitHub repository URL like https://github.com/owner/repo",
      );
      return;
    }
    setValidationError(null);
    onAnalyze(trimmed);
  };

  const finishedRepos = repos.filter((repo) => repo.latest_job_id !== null);

  return (
    <section className="card form-card" aria-label="Repository selection">
      <form onSubmit={handleSubmit} className="repo-form" noValidate>
        <div className="field-group url-field-group">
          <label htmlFor="repo-url-input" className="field-label">
            GitHub repository URL
          </label>
          <div className="input-row">
            <input
              id="repo-url-input"
              type="url"
              value={urlInput}
              onChange={(e) => {
                setUrlInput(e.target.value);
                onClearJobState();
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
            <button type="submit" disabled={isRunning} className="primary-btn">
              {isRunning ? "Analyzing..." : "Analyze"}
            </button>
          </div>
          {validationError && (
            <p id="repo-url-error" className="inline-error" role="alert">
              {validationError}
            </p>
          )}
        </div>

        <div className="field-group saved-field-group">
          <label htmlFor="saved-repo-select" className="field-label">
            Previously analyzed repositories
          </label>
          <select
            id="saved-repo-select"
            className="select-input"
            value={selectedRepoId !== null ? String(selectedRepoId) : ""}
            disabled={isRunning || finishedRepos.length === 0}
            onChange={(e) => {
              const id = Number(e.target.value);
              if (!Number.isNaN(id) && id > 0) {
                setValidationError(null);
                onSelectRepo(id);
              }
            }}
          >
            <option value="">
              {finishedRepos.length === 0
                ? "No completed analyses yet"
                : "Select a saved repository..."}
            </option>
            {finishedRepos.map((repo) => (
              <option key={repo.id} value={String(repo.id)}>
                {repo.owner}/{repo.name}
              </option>
            ))}
          </select>
        </div>
      </form>
    </section>
  );
}
