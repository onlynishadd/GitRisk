import type { FileRisk, RiskLevel } from "../api/types";

interface FileDetailProps {
  file: FileRisk | null;
}

const LEVEL_LABELS: Record<RiskLevel, string> = {
  high: "High",
  medium: "Medium",
  low: "Low",
};

export function FileDetail({ file }: FileDetailProps) {
  if (!file) {
    return (
      <aside className="card detail-card" aria-label="File details">
        <p className="empty-state">
          Select a file from the table to inspect why it is ranked risky and which
          functions to review.
        </p>
      </aside>
    );
  }

  const extraTestingSuggested =
    file.risk_level === "high" || file.functions.some((fn) => fn.flags.length >= 2);

  return (
    <aside className="card detail-card" aria-label="Selected file details">
      <div className="detail-header">
        <div className="detail-title-wrap">
          <span className="detail-rank">Rank #{file.rank}</span>
          <h2 className="detail-path">
            <code>{file.file_path}</code>
          </h2>
        </div>
        <div className="detail-badges">
          <span className="percentile-tag">{file.risk_percentile.toFixed(1)}%</span>
          <span className={`level-badge level-${file.risk_level}`}>
            {LEVEL_LABELS[file.risk_level]}
          </span>
        </div>
      </div>

      {extraTestingSuggested && (
        <div className="testing-callout" role="note">
          Extra testing suggested
        </div>
      )}

      <div className="detail-section">
        <h3 className="subsection-title">Why this file is risky</h3>
        {file.reasons.length === 0 ? (
          <p className="muted-note">No feature contributions exceeded the display threshold.</p>
        ) : (
          <ul className="reason-list">
            {file.reasons.map((reason) => {
              const isIncrease = reason.direction === "increases";
              const arrow = isIncrease ? "↑" : "↓";
              return (
                <li
                  key={reason.feature}
                  className={`reason-item reason-${reason.direction}`}
                >
                  <span
                    className="reason-arrow"
                    aria-label={isIncrease ? "Increases risk" : "Decreases risk"}
                  >
                    {arrow}
                  </span>
                  <span className="reason-text">{reason.text}</span>
                </li>
              );
            })}
          </ul>
        )}
      </div>

      <div className="detail-section">
        <h3 className="subsection-title">Functions to review</h3>
        {file.functions.length === 0 ? (
          <p className="muted-note">No functions defined in this file.</p>
        ) : (
          <div className="table-scroll">
            <table className="functions-table">
              <thead>
                <tr>
                  <th scope="col">Name</th>
                  <th scope="col">Lines</th>
                  <th scope="col">Complexity</th>
                  <th scope="col">Size</th>
                  <th scope="col">Params</th>
                  <th scope="col">Flags</th>
                </tr>
              </thead>
              <tbody>
                {file.functions.map((fn) => (
                  <tr key={`${fn.name}-${fn.start_line}`}>
                    <td>
                      <code>{fn.name}</code>
                    </td>
                    <td>
                      {fn.start_line}–{fn.end_line}
                    </td>
                    <td>{fn.ccn}</td>
                    <td>{fn.nloc}</td>
                    <td>{fn.parameter_count}</td>
                    <td>
                      {fn.flags.length === 0 ? (
                        <span className="muted-note">—</span>
                      ) : (
                        <span className="flag-list">{fn.flags.join(", ")}</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </aside>
  );
}
