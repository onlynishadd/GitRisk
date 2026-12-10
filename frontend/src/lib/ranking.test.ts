import { describe, expect, it } from "vitest";
import type { FileRisk } from "../api/types.ts";
import {
  computeSizeRanks,
  formatRankMovement,
  formatSinceDateHeader,
  formatSizeRankDifference,
} from "./ranking.ts";

function makeFile(
  filePath: string,
  rank: number,
  nloc: number | null | undefined,
): FileRisk {
  return {
    file_path: filePath,
    risk_score: Math.max(0.05, 1 - rank * 0.05),
    risk_percentile: Math.max(5, 100 - rank * 5),
    risk_level: rank <= 1 ? "high" : "low",
    rank,
    nloc,
    reasons: [],
    functions: [],
  };
}

describe("computeSizeRanks", () => {
  it("ranks files by descending nloc with risk rank tie-breaker", () => {
    const files: FileRisk[] = [
      makeFile("a.py", 1, 120),
      makeFile("b.py", 2, 450),
      makeFile("c.py", 3, 450),
      makeFile("d.py", 4, null),
    ];
    const ranks = computeSizeRanks(files);
    expect(ranks.get("b.py")).toBe(1);
    expect(ranks.get("c.py")).toBe(2);
    expect(ranks.get("a.py")).toBe(3);
    expect(ranks.has("d.py")).toBe(false);
  });
});

describe("formatSizeRankDifference", () => {
  it("explains large rank gaps in plain language", () => {
    expect(formatSizeRankDifference(2, 14)).toBe(
      "12 places higher than by size alone",
    );
    expect(formatSizeRankDifference(10, 2)).toBe(
      "8 places lower than by size alone",
    );
    expect(formatSizeRankDifference(3, 4)).toBeNull();
    expect(formatSizeRankDifference(3, undefined)).toBeNull();
  });
});

describe("formatRankMovement", () => {
  it("renders up, down, new, and no change accurately", () => {
    expect(formatRankMovement(2, 7, 65.0, true)).toBe("up 5");
    expect(formatRankMovement(8, 5, 80.0, true)).toBe("down 3");
    expect(formatRankMovement(4, 4, 72.0, true)).toBe("no change");
    expect(formatRankMovement(1, null, null, true)).toBe("new");
    expect(formatRankMovement(1, null, null, false)).toBeNull();
  });
});

describe("formatSinceDateHeader", () => {
  it("formats a valid timestamp into 'Since {date}'", () => {
    const header = formatSinceDateHeader("2026-12-10T10:00:00Z");
    expect(header).toMatch(/^Since /);
    expect(formatSinceDateHeader(null)).toBeNull();
    expect(formatSinceDateHeader("not-a-date")).toBeNull();
  });
});
