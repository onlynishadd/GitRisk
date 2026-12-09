import { type KeyboardEvent, useMemo, useState } from "react";
import type { FileRisk, RiskLevel } from "../api/types";

type SortColumn = "rank" | "file_path" | "risk_percentile";
type SortDirection = "asc" | "desc";

interface RiskTableProps {
  files: FileRisk[];
  selectedFilePath: string | null;
  onSelectFile: (file: FileRisk) => void;
}

const LEVEL_LABELS: Record<RiskLevel, string> = {
  high: "High",
  medium: "Medium",
  low: "Low",
};

export function RiskTable({
  files,
  selectedFilePath,
  onSelectFile,
}: RiskTableProps) {
  const [filterText, setFilterText] = useState("");
  const [sortCol, setSortCol] = useState<SortColumn>("rank");
  const [sortDir, setSortDir] = useState<SortDirection>("asc");

  const handleSort = (column: SortColumn): void => {
    if (sortCol === column) {
      setSortDir((prev) => (prev === "asc" ? "desc" : "asc"));
    } else {
      setSortCol(column);
      setSortDir(column === "risk_percentile" ? "desc" : "asc");
    }
  };

  const visibleFiles = useMemo(() => {
    const query = filterText.trim().toLowerCase();
    const filtered = query
      ? files.filter((file) => file.file_path.toLowerCase().includes(query))
      : files;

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
  }, [files, filterText, sortCol, sortDir]);

  const sortArrow = (column: SortColumn): string => {
    if (sortCol !== column) return "";
    return sortDir === "asc" ? " ↑" : " ↓";
  };

  const handleRowKeyDown = (
    event: KeyboardEvent<HTMLTableRowElement>,
    file: FileRisk,
  ): void => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      onSelectFile(file);
    }
  };

  return (
    <section className="card table-card" aria-label="Ranked repository files">
      <div className="table-toolbar">
        <div className="filter-group">
          <label htmlFor="file-filter-input" className="field-label">
            Filter by file path
          </label>
          <input
            id="file-filter-input"
            type="search"
            value={filterText}
            onChange={(e) => setFilterText(e.target.value)}
            placeholder="e.g. models.py or utils"
            className="text-input filter-input"
          />
        </div>
        <p className="row-count">
          Showing {visibleFiles.length} of {files.length} files
        </p>
      </div>

      {files.length === 0 ? (
        <p className="empty-state">No ranked files were returned for this repository.</p>
      ) : visibleFiles.length === 0 ? (
        <p className="empty-state">No files match "{filterText}".</p>
      ) : (
        <div className="table-scroll">
          <table className="risk-table">
            <thead>
              <tr>
                <th
                  scope="col"
                  aria-sort={
                    sortCol === "rank"
                      ? sortDir === "asc"
                        ? "ascending"
                        : "descending"
                      : "none"
                  }
                >
                  <button
                    type="button"
                    className="sort-btn"
                    onClick={() => handleSort("rank")}
                  >
                    Rank{sortArrow("rank")}
                  </button>
                </th>
                <th
                  scope="col"
                  aria-sort={
                    sortCol === "file_path"
                      ? sortDir === "asc"
                        ? "ascending"
                        : "descending"
                      : "none"
                  }
                >
                  <button
                    type="button"
                    className="sort-btn"
                    onClick={() => handleSort("file_path")}
                  >
                    File{sortArrow("file_path")}
                  </button>
                </th>
                <th
                  scope="col"
                  aria-sort={
                    sortCol === "risk_percentile"
                      ? sortDir === "asc"
                        ? "ascending"
                        : "descending"
                      : "none"
                  }
                >
                  <button
                    type="button"
                    className="sort-btn"
                    onClick={() => handleSort("risk_percentile")}
                  >
                    Risk percentile{sortArrow("risk_percentile")}
                  </button>
                </th>
                <th scope="col">Level</th>
              </tr>
            </thead>
            <tbody>
              {visibleFiles.map((file) => {
                const isSelected = file.file_path === selectedFilePath;
                const levelText = LEVEL_LABELS[file.risk_level];
                const barWidth = Math.max(0, Math.min(100, file.risk_percentile));

                return (
                  <tr
                    key={file.file_path}
                    tabIndex={0}
                    aria-selected={isSelected}
                    className={`risk-row${isSelected ? " selected" : ""}`}
                    onClick={() => onSelectFile(file)}
                    onKeyDown={(e) => handleRowKeyDown(e, file)}
                  >
                    <td className="rank-cell">#{file.rank}</td>
                    <td className="file-cell" title={file.file_path}>
                      <code>{file.file_path}</code>
                    </td>
                    <td className="percentile-cell">
                      <div className="percentile-wrap">
                        <div className="percentile-track" aria-hidden="true">
                          <div
                            className={`percentile-fill level-fill-${file.risk_level}`}
                            style={{ width: `${barWidth}%` }}
                          />
                        </div>
                        <span className="percentile-num">
                          {file.risk_percentile.toFixed(1)}%
                        </span>
                      </div>
                    </td>
                    <td className="level-cell">
                      <span className={`level-badge level-${file.risk_level}`}>
                        {levelText}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
