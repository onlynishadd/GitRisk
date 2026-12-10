import type { FileRisk } from "../api/types";

interface ExpandedFileDetailProps {
  file: FileRisk;
  sizeRankNote?: string | null;
}

const MAX_FUNCTIONS_SHOWN = 8;

export default function ExpandedFileDetail({
  file,
  sizeRankNote = null,
}: ExpandedFileDetailProps) {
  const hasReasons = file.reasons.length > 0;
  const sortedFunctions = [...file.functions].sort((a, b) => b.ccn - a.ccn);
  const shownFunctions = sortedFunctions.slice(0, MAX_FUNCTIONS_SHOWN);
  const extraFunctionCount = sortedFunctions.length - shownFunctions.length;
  const hasFunctions = shownFunctions.length > 0;

  if (!sizeRankNote && !hasReasons && !hasFunctions) {
    return null;
  }

  return (
    <div className={`expanded-detail expanded-detail-${file.risk_level}`}>
      {sizeRankNote && <p className="size-rank-note">{sizeRankNote}</p>}
      {hasReasons && (
        <div className="detail-group">
          <h3 className="detail-heading">Why this file ranks here</h3>
          <ul className="reason-list">
            {file.reasons.map((reason) => (
              <li key={reason.feature} className="reason-item">
                {reason.text}
              </li>
            ))}
          </ul>
        </div>
      )}

      {hasFunctions && (
        <div className="detail-group">
          <h3 className="detail-heading">Functions to review</h3>
          <ul className="function-list">
            {shownFunctions.map((fn) => (
              <li key={`${fn.name}-${fn.start_line}`} className="function-item">
                <span className="function-name">{fn.name}</span>
                <span className="function-meta">
                  lines {fn.start_line}–{fn.end_line}, complexity {fn.ccn}
                </span>
              </li>
            ))}
          </ul>
          {extraFunctionCount > 0 && (
            <p className="detail-overflow">and {extraFunctionCount} more</p>
          )}
        </div>
      )}
    </div>
  );
}
