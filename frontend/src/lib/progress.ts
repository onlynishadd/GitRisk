import type { JobStage } from "../api/types";

export const PIPELINE_STAGES = [
  "cloning",
  "checking_history",
  "building_dataset",
  "training",
  "ranking",
] as const;

export type PipelineStage = (typeof PIPELINE_STAGES)[number];

export const STAGE_WEIGHTS: Record<PipelineStage, number> = {
  cloning: 15,
  checking_history: 5,
  building_dataset: 40,
  training: 25,
  ranking: 15,
};

export const DEFAULT_STAGE_SECONDS: Record<PipelineStage, number> = {
  cloning: 15,
  checking_history: 3,
  building_dataset: 40,
  training: 20,
  ranking: 8,
};

export const STAGE_LABELS: Record<PipelineStage, string> = {
  cloning: "Cloning repository",
  checking_history: "Checking history",
  building_dataset: "Reading commits and measuring complexity",
  training: "Training this repository's model",
  ranking: "Ranking files",
};

export const STAGE_SHORT_LABELS: Record<PipelineStage, string> = {
  cloning: "Clone",
  checking_history: "History",
  building_dataset: "Dataset",
  training: "Train",
  ranking: "Rank",
};

const STORAGE_KEY = "gitrisk.stageDurations.v1";
const MAX_STORED_RUNS = 5;

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

function resolveStorage(custom?: StorageLike): StorageLike | null {
  if (custom) {
    return custom;
  }
  try {
    return typeof window !== "undefined" ? window.localStorage : null;
  } catch {
    return null;
  }
}

export function isPipelineStage(stage: JobStage): stage is PipelineStage {
  return (PIPELINE_STAGES as readonly string[]).includes(stage);
}

export function median(values: readonly number[]): number | null {
  const valid = values
    .filter((v) => typeof v === "number" && Number.isFinite(v) && v > 0)
    .sort((a, b) => a - b);
  if (valid.length === 0) {
    return null;
  }
  const mid = Math.floor(valid.length / 2);
  if (valid.length % 2 === 1) {
    return valid[mid];
  }
  return (valid[mid - 1] + valid[mid]) / 2;
}

export function loadStageEstimates(
  customStorage?: StorageLike,
): Record<PipelineStage, number> {
  const estimates: Record<PipelineStage, number> = { ...DEFAULT_STAGE_SECONDS };
  const store = resolveStorage(customStorage);
  if (!store) {
    return estimates;
  }
  try {
    const raw = store.getItem(STORAGE_KEY);
    if (!raw) {
      return estimates;
    }
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) {
      return estimates;
    }
    const recentRuns = parsed.slice(-MAX_STORED_RUNS);
    for (const stage of PIPELINE_STAGES) {
      const samples: number[] = [];
      for (const entry of recentRuns) {
        if (typeof entry === "object" && entry !== null && stage in entry) {
          const val = (entry as Record<string, unknown>)[stage];
          if (typeof val === "number" && Number.isFinite(val) && val > 0) {
            samples.push(val);
          }
        }
      }
      const med = median(samples);
      if (med !== null) {
        estimates[stage] = Math.max(0.5, med);
      }
    }
  } catch {
    return { ...DEFAULT_STAGE_SECONDS };
  }
  return estimates;
}

export function recordStageDurations(
  durations: Partial<Record<PipelineStage, number>>,
  customStorage?: StorageLike,
): void {
  const store = resolveStorage(customStorage);
  if (!store) {
    return;
  }
  const cleanEntry: Partial<Record<PipelineStage, number>> = {};
  for (const stage of PIPELINE_STAGES) {
    const val = durations[stage];
    if (typeof val === "number" && Number.isFinite(val) && val >= 0.1) {
      cleanEntry[stage] = Math.round(val * 100) / 100;
    }
  }
  if (Object.keys(cleanEntry).length === 0) {
    return;
  }
  try {
    let history: Partial<Record<PipelineStage, number>>[] = [];
    const raw = store.getItem(STORAGE_KEY);
    if (raw) {
      const parsed: unknown = JSON.parse(raw);
      if (Array.isArray(parsed)) {
        history = parsed.filter(
          (item): item is Partial<Record<PipelineStage, number>> =>
            typeof item === "object" && item !== null,
        );
      }
    }
    history.push(cleanEntry);
    const trimmed = history.slice(-MAX_STORED_RUNS);
    store.setItem(STORAGE_KEY, JSON.stringify(trimmed));
  } catch {
    // Ignore storage quota or serialization failures.
  }
}

export function computeStageFraction(
  elapsedInStageSec: number,
  expectedStageSec: number,
): number {
  const safeExpected = Math.max(0.5, expectedStageSec);
  const safeElapsed = Math.max(0, elapsedInStageSec);
  return 0.92 * (1 - Math.exp(-safeElapsed / safeExpected));
}

export interface ProgressCalculation {
  overall: number;
  currentStageFraction: number;
  activeIndex: number;
  remainingSeconds: number;
  totalExpectedSeconds: number;
}

export function computeProgressState(
  stage: JobStage,
  elapsedInStageSec: number,
  estimates: Record<PipelineStage, number>,
  prevOverall = 0,
  isDone = false,
): ProgressCalculation {
  const totalExpectedSeconds = PIPELINE_STAGES.reduce(
    (sum, key) => sum + Math.max(0.5, estimates[key]),
    0,
  );

  if (isDone || stage === "done") {
    return {
      overall: 100,
      currentStageFraction: 1,
      activeIndex: PIPELINE_STAGES.length,
      remainingSeconds: 0,
      totalExpectedSeconds,
    };
  }

  if (stage === "queued") {
    const monotonic = Math.min(99.9, Math.max(0, prevOverall));
    return {
      overall: monotonic,
      currentStageFraction: 0,
      activeIndex: -1,
      remainingSeconds: totalExpectedSeconds,
      totalExpectedSeconds,
    };
  }

  const activeIndex = PIPELINE_STAGES.indexOf(stage);
  let finishedWeight = 0;
  for (let i = 0; i < activeIndex; i += 1) {
    finishedWeight += STAGE_WEIGHTS[PIPELINE_STAGES[i]];
  }

  const expectedCurrent = Math.max(0.5, estimates[stage]);
  const p = computeStageFraction(elapsedInStageSec, expectedCurrent);
  const rawOverall = finishedWeight + STAGE_WEIGHTS[stage] * p;
  const overall = Math.min(99.9, Math.max(prevOverall, rawOverall));

  let laterSeconds = 0;
  for (let i = activeIndex + 1; i < PIPELINE_STAGES.length; i += 1) {
    laterSeconds += Math.max(0.5, estimates[PIPELINE_STAGES[i]]);
  }
  const currentRem = Math.max(0, expectedCurrent - Math.max(0, elapsedInStageSec));
  return {
    overall,
    currentStageFraction: p,
    activeIndex,
    remainingSeconds: currentRem + laterSeconds,
    totalExpectedSeconds,
  };
}

export function formatElapsedClock(totalElapsedSec: number): string {
  const safe = Math.max(0, Math.floor(totalElapsedSec));
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  return `${mins}:${String(secs).padStart(2, "0")}`;
}

export function formatProgressTiming(
  totalElapsedSec: number,
  remainingSec: number,
  totalExpectedSec: number,
): string {
  const elapsedClock = formatElapsedClock(totalElapsedSec);
  if (totalExpectedSec > 0 && totalElapsedSec > totalExpectedSec * 1.25) {
    return `Taking longer than usual, large repositories can take several minutes, ${elapsedClock} elapsed`;
  }
  const safeRem = Math.max(0, remainingSec);
  if (safeRem < 60) {
    return `under 1 min, ${elapsedClock} elapsed`;
  }
  const a = Math.max(1, Math.round((safeRem * 0.8) / 60));
  const b = Math.max(a + 1, Math.round((safeRem * 1.25) / 60));
  return `about ${a} to ${b} min, ${elapsedClock} elapsed`;
}
