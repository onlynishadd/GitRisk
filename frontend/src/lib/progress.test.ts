import { describe, expect, it } from "vitest";
import {
  DEFAULT_STAGE_SECONDS,
  computeProgressState,
  computeStageFraction,
  formatProgressTiming,
  loadStageEstimates,
  median,
  recordStageDurations,
  type StorageLike,
} from "./progress.ts";

class MemoryStorage implements StorageLike {
  private map = new Map<string, string>();
  getItem(key: string): string | null {
    return this.map.get(key) ?? null;
  }
  setItem(key: string, value: string): void {
    this.map.set(key, value);
  }
}

describe("progress estimator", () => {
  it("computes stage fraction via 0.92*(1 - exp(-t/expected)) and caps below 0.92", () => {
    expect(computeStageFraction(0, 40)).toBe(0);
    const atExpected = computeStageFraction(40, 40);
    expect(Math.abs(atExpected - 0.92 * (1 - Math.exp(-1)))).toBeLessThan(1e-9);
    expect(computeStageFraction(10_000, 40)).toBeLessThanOrEqual(0.92);
  });

  it("is monotonic and stays below 100 until done", () => {
    const est = { ...DEFAULT_STAGE_SECONDS };
    const s1 = computeProgressState("building_dataset", 40, est, 0, false);
    const s2 = computeProgressState("training", 0, est, s1.overall, false);
    expect(s2.overall).toBeGreaterThanOrEqual(s1.overall);
    expect(s2.overall).toBeLessThan(100);

    const sHuge = computeProgressState("ranking", 99_999, est, s2.overall, false);
    expect(sHuge.overall).toBeLessThan(100);

    const sDone = computeProgressState("done", 0, est, sHuge.overall, true);
    expect(sDone.overall).toBe(100);
  });

  it("formats timing with under 1 min, range minutes, and +25% overrun copy", () => {
    expect(formatProgressTiming(12, 45, 86)).toBe("under 1 min, 0:12 elapsed");
    expect(formatProgressTiming(65, 130, 200)).toBe("about 2 to 3 min, 1:05 elapsed");
    expect(formatProgressTiming(110, 0, 86)).toBe(
      "Taking longer than usual, large repositories can take several minutes, 1:50 elapsed",
    );
  });

  it("persists median of last 5 runs in storage and falls back on errors", () => {
    const store = new MemoryStorage();
    for (const sec of [10, 20, 30, 40, 50, 100]) {
      recordStageDurations({ building_dataset: sec }, store);
    }
    const loaded = loadStageEstimates(store);
    expect(loaded.building_dataset).toBe(40);
    expect(loaded.cloning).toBe(DEFAULT_STAGE_SECONDS.cloning);
    expect(median([10, 20, 30, 40])).toBe(25);

    const broken: StorageLike = {
      getItem() {
        throw new Error("denied");
      },
      setItem() {
        throw new Error("quota");
      },
    };
    recordStageDurations({ cloning: 12 }, broken);
    expect(loadStageEstimates(broken)).toEqual(DEFAULT_STAGE_SECONDS);
  });
});
