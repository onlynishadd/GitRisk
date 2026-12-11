import {
  Fragment,
  Suspense,
  lazy,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import type { FileRisk, RiskLevel } from "../api/types";
import { RESULTS_PAGE_SIZE } from "../lib/constants";
import {
  buildCsvExport,
  buildMarkdownExport,
  copyTextToClipboard,
  triggerCsvDownload,
} from "../lib/export";
import { isTestFilePath, splitFilePath } from "../lib/paths";
import {
  computeSizeRanks,
  formatRankMovement,
  formatSinceDateHeader,
  formatSizeRankDifference,
} from "../lib/ranking";

const ExpandedFileDetail = lazy(() => import("./ExpandedFileDetail"));

type SortColumn = "rank" | "size_rank" | "file_path" | "risk_percentile";
type SortDirection = "asc" | "desc";
type LevelFilter = "all" | RiskLevel;

interface RiskTableProps {
  files: FileRisk[];
  repoSlug: string;
  modelName: string | null;
  trainedAt: string | null;
  previousRunAt?: string | null;
  analysisMode?: string;
  modeReason?: string | null;
  onAnalyzeAgain?: () => void;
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

export function RiskTable({
  files,
  repoSlug,
  modelName,
  trainedAt,
  previousRunAt = null,
  analysisMode = "model",
  modeReason = null,
  onAnalyzeAgain,
}: RiskTableProps) {
  const [levelFilter, setLevelFilter] = useState<LevelFilter>("all");
  const [pathQuery, setPathQuery] = useState("");
  const [hideTestFiles, setHideTestFiles] = useState(false);
  const [sortCol, setSortCol] = useState<SortColumn>("rank");
  const [sortDir, setSortDir] = useState<SortDirection>("asc");
  const [visibleLimit, setVisibleLimit] = useState(RESULTS_PAGE_SIZE);
  const [expandedPath, setExpandedPath] = useState<string | null>(null);
  const [copiedKind, setCopiedKind] = useState<"markdown" | "link" | null>(null);

  const expandedDetailRef = useRef<HTMLTableRowElement | null>(null);
  const copyTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const showCopiedNotice = (kind: "markdown" | "link"): void => {
    setCopiedKind(kind);
    if (copyTimerRef.current !== null) {
      window.clearTimeout(copyTimerRef.current);
    }
    copyTimerRef.current = window.setTimeout(() => {
      setCopiedKind(null);
      copyTimerRef.current = null;
    }, 2000);
  };

  const handleSort = (column: SortColumn): void => {
    if (sortCol === column) {
      setSortDir((prev) => (prev === "asc" ? "desc" : "asc"));
    } else {
      setSortCol(column);
      setSortDir(column === "risk_percentile" ? "desc" : "asc");
    }
  };

  const sizeRanks = useMemo(() => computeSizeRanks(files), [files]);
  const sinceHeader = useMemo(
    () => formatSinceDateHeader(previousRunAt),
    [previousRunAt],
  );
  const hasPreviousRun = sinceHeader !== null;

  const baseFiltered = useMemo(() => {
    const query = pathQuery.trim().toLowerCase();
    return files.filter((file) => {
      if (levelFilter !== "all" && file.risk_level !== levelFilter) {
        return false;
      }
      if (query && !file.file_path.toLowerCase().includes(query)) {
        return false;
      }
      return true;
    });
  }, [files, levelFilter, pathQuery]);

  const hiddenTestCount = useMemo(
    () => baseFiltered.filter((file) => isTestFilePath(file.file_path)).length,
    [baseFiltered],
  );

  const filteredSorted = useMemo(() => {
    const visible = hideTestFiles
      ? baseFiltered.filter((file) => !isTestFilePath(file.file_path))
      : baseFiltered;

    const sorted = [...visible];
    sorted.sort((a, b) => {
      let cmp = 0;
      if (sortCol === "rank") {
        cmp = a.rank - b.rank;
      } else if (sortCol === "size_rank") {
        const aSize = sizeRanks.get(a.file_path) ?? Number.POSITIVE_INFINITY;
        const bSize = sizeRanks.get(b.file_path) ?? Number.POSITIVE_INFINITY;
        cmp = aSize - bSize;
      } else if (sortCol === "risk_percentile") {
        cmp = a.risk_percentile - b.risk_percentile;
      } else {
        cmp = a.file_path.localeCompare(b.file_path);
      }
      return sortDir === "asc" ? cmp : -cmp;
    });
    return sorted;
  }, [baseFiltered, hideTestFiles, sizeRanks, sortCol, sortDir]);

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
    setHideTestFiles(false);
    setVisibleLimit(RESULTS_PAGE_SIZE);
  };

  const handleCopyMarkdown = async (): Promise<void> => {
    const md = buildMarkdownExport(filteredSorted, repoSlug, modelName, trainedAt, 20);
    const ok = await copyTextToClipboard(md);
    if (ok) {
      showCopiedNotice("markdown");
    }
  };

  const handleDownloadCsv = (): void => {
    const csv = buildCsvExport(filteredSorted, repoSlug, trainedAt);
    const safeName = repoSlug.replace(/[^\w.-]+/g, "-");
    triggerCsvDownload(`${safeName}-risk.csv`, csv);
  };

  const handleCopyLink = async (): Promise<void> => {
    const ok = await copyTextToClipboard(window.location.href);
    if (ok) {
      showCopiedNotice("link");
    }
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

        <div className="results-actions">
          {onAnalyzeAgain && (
            <button
              type="button"
              className="text-action-btn"
              onClick={onAnalyzeAgain}
            >
              Analyze again
            </button>
          )}
          <button
            type="button"
            className="text-action-btn"
            onClick={() => void handleCopyLink()}
          >
            {copiedKind === "link" ? "Copied" : "Copy link"}
          </button>
          <button
            type="button"
            className="text-action-btn"
            onClick={() => void handleCopyMarkdown()}
          >
            {copiedKind === "markdown" ? "Copied" : "Copy Markdown"}
          </button>
          <button
            type="button"
            className="text-action-btn"
            onClick={handleDownloadCsv}
          >
            Download CSV
          </button>
          <span className="visually-hidden" aria-live="polite">
            {copiedKind !== null ? "Copied" : ""}
          </span>
        </div>
      </div>

      {analysisMode === "heuristic" && (
        <p className="heuristic-notice" role="status">
          Model-free ranking
          {modeReason
            ? `: ${modeReason.trim().replace(/\.+$/, "")}. `
            : ": "}
          This score has not been validated like the model ranking.
        </p>
      )}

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

        <label className="hide-tests-control">
          <input
            type="checkbox"
            checked={hideTestFiles}
            onChange={(e) => {
              setHideTestFiles(e.target.checked);
              setVisibleLimit(RESULTS_PAGE_SIZE);
            }}
          />
          <span>Hide test files</span>
          <span className="hidden-test-count">
            ({hideTestFiles ? hiddenTestCount : 0} hidden)
          </span>
        </label>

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
                    className="col-size-rank"
                    aria-sort={ariaSortFor("size_rank")}
                  >
                    <button
                      type="button"
                      className={`sort-btn${sortCol === "size_rank" ? " is-sorted" : ""}`}
                      onClick={() => handleSort("size_rank")}
                    >
                      Size rank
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
                  {hasPreviousRun && (
                    <th scope="col" className="col-since">
                      {sinceHeader}
                    </th>
                  )}
                </tr>
              </thead>
              <tbody>
                {visibleRows.map((file) => {
                  const isExpanded = expandedPath === file.file_path;
                  const { dirPrefix, fileName } = splitFilePath(file.file_path);
                  const pct = Math.max(0, Math.min(100, file.risk_percentile));
                  const sizeRank = sizeRanks.get(file.file_path);
                  const sizeRankNote = formatSizeRankDifference(file.rank, sizeRank);
                  const movementText = formatRankMovement(
                    file.rank,
                    file.previous_rank,
                    file.previous_percentile,
                    hasPreviousRun,
                  );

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
                        <td className="size-rank-cell">
                          {sizeRank !== undefined ? sizeRank : "\u2014"}
                        </td>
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
                            <span className="file-path-block">
                              <span className="file-path-display">
                                {dirPrefix && (
                                  <span className="file-dir">
                                    <bdi dir="ltr">{dirPrefix}</bdi>
                                  </span>
                                )}
                                <span className="file-name">{fileName}</span>
                              </span>
                              {sizeRankNote && (
                                <span className="size-diff-inline">
                                  {sizeRankNote}
                                </span>
                              )}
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
                        {hasPreviousRun && (
                          <td
                            className={`since-cell${
                              movementText === "no change" ? " is-unchanged" : ""
                            }`}
                          >
                            {movementText ?? ""}
                          </td>
                        )}
                      </tr>
                      {isExpanded && (
                        <tr ref={expandedDetailRef} className="detail-row">
                          <td
                            colSpan={hasPreviousRun ? 6 : 5}
                            className="detail-cell"
                          >
                            <Suspense fallback={null}>
                              <ExpandedFileDetail
                                file={file}
                                sizeRankNote={sizeRankNote}
                              />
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
