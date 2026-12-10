import type { RepoSummary } from "../api/types";

interface AllReposListProps {
  repos: RepoSummary[];
  selectedRepoId: number | null;
  disabled: boolean;
  onSelectRepo: (repoId: number) => void;
  onCollapse: () => void;
}

export default function AllReposList({
  repos,
  selectedRepoId,
  disabled,
  onSelectRepo,
  onCollapse,
}: AllReposListProps) {
  return (
    <>
      {repos.map((repo) => {
        const isActive = repo.id === selectedRepoId;
        return (
          <button
            key={repo.id}
            type="button"
            disabled={disabled}
            aria-pressed={isActive}
            className={`repo-link-btn${isActive ? " is-active" : ""}`}
            onClick={() => onSelectRepo(repo.id)}
          >
            {repo.owner}/{repo.name}
          </button>
        );
      })}
      <button
        type="button"
        disabled={disabled}
        className="repo-toggle-btn"
        onClick={onCollapse}
      >
        Show fewer
      </button>
    </>
  );
}
