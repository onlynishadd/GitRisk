import assert from "node:assert/strict";
import test from "node:test";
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

test("computeStageFraction follows 0.92*(1 - exp(-t/expected)) and stays below 0.92", () => {
  assert.equal(computeStageFraction(0, 40), 0);
  const atExpected = computeStageFraction(40, 40);
  const expectedVal = 0.92 * (1 - Math.exp(-1));
  assert.ok(Math.abs(atExpected - expectedVal) < 1e-9);
  assert.ok(computeStageFraction(10_000, 40) <= 0.92);
});

test("computeProgressState is monotonic and stays below 100 until done", () => {
  const est = { ...DEFAULT_STAGE_SECONDS };
  const s1 = computeProgressState("building_dataset", 40, est, 0, false);
  // Regression scenario: next stage starts at elapsed=0, previous progress was higher.
  const s2 = computeProgressState("training", 0, est, s1.overall, false);
  assert.ok(s2.overall >= s1.overall);
  assert.ok(s2.overall < 100);

  const sHuge = computeProgressState("ranking", 99999, est, s2.overall, false);
  assert.ok(sHuge.overall < 100);

  const sDone = computeProgressState("done", 0, est, sHuge.overall, true);
  assert.equal(sDone.overall, 100);
});

test("formatProgressTiming switches at 1 min and after +25% overrun", () => {
  assert.equal(formatProgressTiming(12, 45, 86), "under 1 min, 0:12 elapsed");
  assert.equal(formatProgressTiming(65, 130, 200), "about 2 to 3 min, 1:05 elapsed");
  assert.equal(
    formatProgressTiming(110, 0, 86),
    "Taking longer than usual, large repositories can take several minutes, 1:50 elapsed",
  );
});

test("localStorage stage estimates compute median of last 5 runs and survive errors", () => {
  const store = new MemoryStorage();
  for (const sec of [10, 20, 30, 40, 50, 100]) {
    recordStageDurations({ building_dataset: sec }, store);
  }
  // Last 5 values are [20, 30, 40, 50, 100] -> median is 40.
  const loaded = loadStageEstimates(store);
  assert.equal(loaded.building_dataset, 40);
  assert.equal(loaded.cloning, DEFAULT_STAGE_SECONDS.cloning);
  assert.equal(median([10, 20, 30, 40]), 25);

  const broken: StorageLike = {
    getItem() {
      throw new Error("denied");
    },
    setItem() {
      throw new Error("quota");
    },
  };
  recordStageDurations({ cloning: 12 }, broken);
  assert.deepEqual(loadStageEstimates(broken), DEFAULT_STAGE_SECONDS);
});
