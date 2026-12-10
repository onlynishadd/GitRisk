import type { FileRisk } from "../api/types";

export const SIZE_DIFF_NOTE_THRESHOLD = 5;

export function computeSizeRanks(files: readonly FileRisk[]): Map<string, number> {
  const withSize = files.filter(
    (file) => typeof file.nloc === "number" && Number.isFinite(file.nloc),
  );
  const sorted = [...withSize].sort((a, b) => {
    const nlocDiff = (b.nloc ?? 0) - (a.nloc ?? 0);
    if (nlocDiff !== 0) {
      return nlocDiff;
    }
    return a.rank - b.rank;
  });
  const ranks = new Map<string, number>();
  sorted.forEach((file, idx) => {
    ranks.set(file.file_path, idx + 1);
  });
  return ranks;
}

export function formatSizeRankDifference(
  riskRank: number,
  sizeRank: number | undefined,
  minDiff = SIZE_DIFF_NOTE_THRESHOLD,
): string | null {
  if (sizeRank === undefined || !Number.isFinite(sizeRank)) {
    return null;
  }
  const diff = sizeRank - riskRank;
  if (Math.abs(diff) < minDiff) {
    return null;
  }
  const places = Math.abs(diff);
  const noun = places === 1 ? "place" : "places";
  return diff > 0
    ? `${places} ${noun} higher than by size alone`
    : `${places} ${noun} lower than by size alone`;
}

export function formatRankMovement(
  currentRank: number,
  previousRank: number | null | undefined,
  previousPercentile: number | null | undefined,
  hasPreviousRun: boolean,
): string | null {
  if (!hasPreviousRun) {
    return null;
  }
  if (previousRank == null && previousPercentile == null) {
    return "new";
  }
  if (previousRank != null) {
    const delta = previousRank - currentRank;
    if (delta > 0) {
      return `up ${delta}`;
    }
    if (delta < 0) {
      return `down ${Math.abs(delta)}`;
    }
    return "no change";
  }
  return "no change";
}

export function formatSinceDateHeader(iso: string | null | undefined): string | null {
  if (!iso) {
    return null;
  }
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) {
    return null;
  }
  const label = parsed.toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
  });
  return `Since ${label}`;
}
