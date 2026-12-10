import { describe, expect, it } from "vitest";
import type { FileRisk } from "../api/types";
import {
  buildCsvExport,
  buildMarkdownExport,
  escapeCsvCell,
  escapeMarkdownCell,
} from "./export.ts";

function makeFile(idx: number, path?: string): FileRisk {
  return {
    file_path: path ?? `src/pkg/mod_${idx}.py`,
    risk_score: 0.9 - idx * 0.01,
    risk_percentile: 99 - idx * 2,
    risk_level: idx <= 2 ? "high" : idx <= 8 ? "medium" : "low",
    rank: idx,
    reasons: [],
    functions: [],
  };
}

describe("CSV escaper & builder", () => {
  it("quotes commas, quotes, and newlines per RFC 4180", () => {
    expect(escapeCsvCell("plain.py")).toBe("plain.py");
    expect(escapeCsvCell("a,b.py")).toBe('"a,b.py"');
    expect(escapeCsvCell('a"b.py')).toBe('"a""b.py"');
    expect(escapeCsvCell("a\nb.py")).toBe('"a\nb.py"');
  });

  it("builds CSV with rank,file,percentile,level,repo,date columns", () => {
    const files = [makeFile(1, 'src/has,"special".py')];
    const csv = buildCsvExport(files, "psf/requests", "2026-12-09T00:00:00Z");
    const lines = csv.split("\n");
    expect(lines[0]).toBe("rank,file,percentile,level,repo,date");
    expect(lines[1]).toBe(
      '1,"src/has,""special"".py",97.0,High,psf/requests,2026-12-09T00:00:00Z',
    );
  });
});

describe("Markdown builder", () => {
  it("caps output at top 20 and appends total count below", () => {
    const files = Array.from({ length: 25 }, (_, i) => makeFile(i + 1));
    const md = buildMarkdownExport(
      files,
      "psf/requests",
      "xgboost_small",
      "2026-12-09T00:00:00Z",
    );
    expect(md).toContain("## psf/requests Defect Risk Ranking");
    expect(md).toContain("Model: xgboost_small, Trained: 2026-12-09T00:00:00Z");
    expect(md).toContain("| Rank | File | Percentile | Level |");
    expect(md).toContain("| 20 | `src/pkg/mod_20.py` |");
    expect(md).not.toContain("| 21 |");
    expect(md.endsWith("Showing top 20 of 25 files.")).toBe(true);
  });

  it("shows exact total when <= 20 and escapes pipe/backtick characters", () => {
    expect(escapeMarkdownCell("a|b`c.py")).toBe("a\\|b'c.py");
    const md = buildMarkdownExport(
      [makeFile(1, "a|b.py")],
      "psf/requests",
      null,
      null,
    );
    expect(md).toContain("| 1 | `a\\|b.py` | 97.0% | High |");
    expect(md.endsWith("Total: 1 files.")).toBe(true);
  });
});
