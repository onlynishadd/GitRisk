import type { RepoSummary } from "../api/types";

interface AllReposListProps {
  repos: RepoSummary[];
  selectedRepoSlug: string | null;
  disabled: boolean;
  onSelectRepo: (repo: RepoSummary) => void;
  onCollapse: () => void;
}

export default function AllReposList({
  repos,
  selectedRepoSlug,
  disabled,
  onSelectRepo,
  onCollapse,
}: AllReposListProps) {
  return (
    <>
      {repos.map((repo) => {
        const slug = `${repo.owner}/${repo.name}`;
        const isActive =
          selectedRepoSlug !== null &&
          selectedRepoSlug.toLowerCase() === slug.toLowerCase();
        return (
          <a
            key={slug}
            href={`/${slug}`}
            aria-current={isActive ? "page" : undefined}
            aria-disabled={disabled || undefined}
            className={`repo-link-btn${isActive ? " is-active" : ""}${
              disabled ? " is-disabled" : ""
            }`}
            onClick={(e) => {
              if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) {
                return;
              }
              e.preventDefault();
              if (!disabled) {
                onSelectRepo(repo);
              }
            }}
          >
            {slug}
          </a>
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
