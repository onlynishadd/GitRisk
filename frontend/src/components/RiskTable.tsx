import { Fragment, Suspense, lazy, useEffect, useMemo, useRef, useState } from "react";
import type { FileRisk, RiskLevel } from "../api/types";
import { RESULTS_PAGE_SIZE } from "../lib/constants";

const ExpandedFileDetail = lazy(() => import("./ExpandedFileDetail"));

type SortColumn = "rank" | "file_path" | "risk_percentile";
type SortDirection = "asc" | "desc";
type LevelFilter = "all" | RiskLevel;

interface RiskTableProps {
  files: FileRisk[];
}

const LEVEL_LABELS: Record<RiskLevel, string> = {
  high: "High",
  medium: "Medium",
  low: "Low",
};

const LEVEL_FILTER_OPTIONS: readonly { value: LevelFilter; label: string }[] = [
  { value: "all", label: "All" },
  { value: "high", label: "High" },
  { value: "medium", label: "Medium" },
  { value: "low", label: "Low" },
];

function splitFilePath(fullPath: string): { dirPrefix: string; fileName: string } {
  const slashIdx = fullPath.lastIndexOf("/");
  if (slashIdx === -1) {
    return { dirPrefix: "", fileName: fullPath };
  }
  return {
    dirPrefix: fullPath.slice(0, slashIdx + 1),
    fileName: fullPath.slice(slashIdx + 1),
  };
}

export function RiskTable({ files }: RiskTableProps) {
  const [levelFilter, setLevelFilter] = useState<LevelFilter>("all");
  const [pathQuery, setPathQuery] = useState("");
  const [sortCol, setSortCol] = useState<SortColumn>("rank");
  const [sortDir, setSortDir] = useState<SortDirection>("asc");
  const [visibleLimit, setVisibleLimit] = useState(RESULTS_PAGE_SIZE);
  const [expandedPath, setExpandedPath] = useState<string | null>(null);
  const expandedDetailRef = useRef<HTMLTableRowElement | null>(null);

  const handleSort = (column: SortColumn): void => {
    if (sortCol === column) {
      setSortDir((prev) => (prev === "asc" ? "desc" : "asc"));
    } else {
      setSortCol(column);
      setSortDir(column === "risk_percentile" ? "desc" : "asc");
    }
  };

  const filteredSorted = useMemo(() => {
    const query = pathQuery.trim().toLowerCase();
    const filtered = files.filter((file) => {
      if (levelFilter !== "all" && file.risk_level !== levelFilter) {
        return false;
      }
      if (query && !file.file_path.toLowerCase().includes(query)) {
        return false;
      }
      return true;
    });

    const sorted = [...filtered];
    sorted.sort((a, b) => {
      let cmp = 0;
      if (sortCol === "rank") {
        cmp = a.rank - b.rank;
      } else if (sortCol === "risk_percentile") {
        cmp = a.risk_percentile - b.risk_percentile;
      } else {
        cmp = a.file_path.localeCompare(b.file_path);
      }
      return sortDir === "asc" ? cmp : -cmp;
    });
    return sorted;
  }, [files, levelFilter, pathQuery, sortCol, sortDir]);

  const visibleRows = useMemo(
    () => filteredSorted.slice(0, visibleLimit),
    [filteredSorted, visibleLimit],
  );
  const remainingCount = filteredSorted.length - visibleRows.length;

  useEffect(() => {
    if (expandedPath && expandedDetailRef.current) {
      expandedDetailRef.current.scrollIntoView({
        block: "nearest",
      });
    }
  }, [expandedPath]);

  const toggleExpanded = (filePath: string): void => {
    setExpandedPath((prev) => (prev === filePath ? null : filePath));
  };

  const handleClearFilters = (): void => {
    setLevelFilter("all");
    setPathQuery("");
    setVisibleLimit(RESULTS_PAGE_SIZE);
  };

  const ariaSortFor = (column: SortColumn): "ascending" | "descending" | "none" => {
    if (sortCol !== column) return "none";
    return sortDir === "asc" ? "ascending" : "descending";
  };

  return (
    <section className="results-section" aria-label="Files ranked by risk">
      <div className="results-header">
        <h2 className="results-heading">
          Files ranked by risk{" "}
          <span className="results-count">{filteredSorted.length}</span>
        </h2>
      </div>

      <div className="results-controls">
        <div
          className="segmented-control"
          role="group"
          aria-label="Filter by risk level"
        >
          {LEVEL_FILTER_OPTIONS.map((opt) => {
            const isSelected = levelFilter === opt.value;
            return (
              <button
                key={opt.value}
                type="button"
                aria-pressed={isSelected}
                className={`segment-btn${isSelected ? " is-selected" : ""}`}
                onClick={() => {
                  setLevelFilter(opt.value);
                  setVisibleLimit(RESULTS_PAGE_SIZE);
                }}
              >
                {opt.label}
              </button>
            );
          })}
        </div>

        <div className="path-filter-group">
          <label htmlFor="path-filter-input" className="visually-hidden">
            Filter by path
          </label>
          <input
            id="path-filter-input"
            type="search"
            value={pathQuery}
            onChange={(e) => {
              setPathQuery(e.target.value);
              setVisibleLimit(RESULTS_PAGE_SIZE);
            }}
            placeholder="Filter by path"
            className="text-input path-filter-input"
          />
        </div>
      </div>

      {filteredSorted.length === 0 ? (
        <div className="empty-results">
          <p className="empty-message">No files match this filter.</p>
          <button
            type="button"
            className="clear-filters-btn"
            onClick={handleClearFilters}
          >
            Clear filters
          </button>
        </div>
      ) : (
        <>
          <div className="table-wrap">
            <table className="risk-table">
              <thead>
                <tr>
                  <th scope="col" className="col-rank" aria-sort={ariaSortFor("rank")}>
                    <button
                      type="button"
                      className={`sort-btn${sortCol === "rank" ? " is-sorted" : ""}`}
                      onClick={() => handleSort("rank")}
                    >
                      Rank
                    </button>
                  </th>
                  <th
                    scope="col"
                    className="col-file"
                    aria-sort={ariaSortFor("file_path")}
                  >
                    <button
                      type="button"
                      className={`sort-btn${sortCol === "file_path" ? " is-sorted" : ""}`}
                      onClick={() => handleSort("file_path")}
                    >
                      File
                    </button>
                  </th>
                  <th
                    scope="col"
                    className="col-risk"
                    aria-sort={ariaSortFor("risk_percentile")}
                  >
                    <button
                      type="button"
                      className={`sort-btn${sortCol === "risk_percentile" ? " is-sorted" : ""}`}
                      onClick={() => handleSort("risk_percentile")}
                    >
                      Risk
                    </button>
                  </th>
                  <th scope="col" className="col-level">
                    Level
                  </th>
                </tr>
              </thead>
              <tbody>
                {visibleRows.map((file) => {
                  const isExpanded = expandedPath === file.file_path;
                  const { dirPrefix, fileName } = splitFilePath(file.file_path);
                  const pct = Math.max(0, Math.min(100, file.risk_percentile));

                  return (
                    <Fragment key={file.file_path}>
                      <tr
                        className={`risk-row${isExpanded ? " is-expanded" : ""}`}
                        onClick={(e) => {
                          if (!(e.target as HTMLElement).closest("button")) {
                            toggleExpanded(file.file_path);
                          }
                        }}
                      >
                        <td className="rank-cell">{file.rank}</td>
                        <td className="file-cell">
                          <button
                            type="button"
                            className="row-expand-btn"
                            aria-expanded={isExpanded}
                            title={file.file_path}
                            onClick={() => toggleExpanded(file.file_path)}
                          >
                            <svg
                              className={`row-chevron${isExpanded ? " is-open" : ""}`}
                              width="14"
                              height="14"
                              viewBox="0 0 16 16"
                              fill="none"
                              aria-hidden="true"
                            >
                              <path
                                d="M6 3.5L10.5 8L6 12.5"
                                stroke="currentColor"
                                strokeWidth="1.75"
                                strokeLinecap="round"
                                strokeLinejoin="round"
                              />
                            </svg>
                            <span className="file-path-display">
                              {dirPrefix && (
                                <span className="file-dir">
                                  <bdi dir="ltr">{dirPrefix}</bdi>
                                </span>
                              )}
                              <span className="file-name">{fileName}</span>
                            </span>
                          </button>
                        </td>
                        <td className="risk-cell">
                          <div className="risk-meter">
                            <svg
                              className="risk-track-svg"
                              viewBox="0 0 100 12"
                              aria-hidden="true"
                            >
                              <line
                                x1="0"
                                y1="6"
                                x2="100"
                                y2="6"
                                className="risk-track-line"
                              />
                              <line
                                x1="70"
                                y1="3"
                                x2="70"
                                y2="9"
                                className="risk-track-tick"
                              />
                              <line
                                x1="90"
                                y1="3"
                                x2="90"
                                y2="9"
                                className="risk-track-tick"
                              />
                              <circle
                                cx={pct}
                                cy="6"
                                r="3.5"
                                className={`risk-track-dot dot-${file.risk_level}`}
                              />
                            </svg>
                            <span className="risk-num">
                              {file.risk_percentile.toFixed(1)}
                            </span>
                          </div>
                        </td>
                        <td className="level-cell">
                          <span className="level-label-wrap">
                            <span
                              className={`level-dot dot-${file.risk_level}`}
                              aria-hidden="true"
                            />
                            <span className="level-word">
                              {LEVEL_LABELS[file.risk_level]}
                            </span>
                          </span>
                        </td>
                      </tr>
                      {isExpanded && (
                        <tr ref={expandedDetailRef} className="detail-row">
                          <td colSpan={4} className="detail-cell">
                            <Suspense fallback={null}>
                              <ExpandedFileDetail file={file} />
                            </Suspense>
                          </td>
                        </tr>
                      )}
                    </Fragment>
                  );
                })}
              </tbody>
            </table>
          </div>

          {remainingCount > 0 && (
            <div className="pagination-wrap">
              <button
                type="button"
                className="show-more-btn"
                onClick={() =>
                  setVisibleLimit((prev) => prev + RESULTS_PAGE_SIZE)
                }
              >
                Show 100 more
              </button>
            </div>
          )}
        </>
      )}
    </section>
  );
}
