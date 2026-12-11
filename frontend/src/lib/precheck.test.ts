import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { PrecheckResult, RepoSummary } from "../api/types.ts";
import {
  PRECHECK_DEBOUNCE_MS,
  PRECHECK_WAKE_DELAY_MS,
  createPrecheckScheduler,
  formatPrecheckOutcome,
} from "./precheck.ts";

const SEEDED_REPOS: RepoSummary[] = [
  {
    id: 1,
    owner: "psf",
    name: "requests",
    url: "https://github.com/psf/requests",
    created_at: "2026-12-10T10:00:00Z",
    latest_job_id: "seed:psf/requests",
    latest_job_status: "done",
    is_seeded: true,
  },
];

describe("formatPrecheckOutcome", () => {
  it("formats model, heuristic, and unsupported tiers", () => {
    const model = formatPrecheckOutcome({
      tier: "model",
      codes: [],
      messages: [],
      stats: {},
    });
    expect(model).toEqual({
      tier: "model",
      code: null,
      text: "Eligible: a trained model will rank this repository.",
      disableAnalyze: false,
      showRunItYourself: false,
    });

    const heuristic = formatPrecheckOutcome({
      tier: "heuristic",
      codes: ["short_history"],
      messages: ["Only 120 days of history; using model-free heuristics."],
      stats: {},
    });
    expect(heuristic).toEqual({
      tier: "heuristic",
      code: "short_history",
      text: "Model-free ranking: Only 120 days of history; using model-free heuristics.",
      disableAnalyze: false,
      showRunItYourself: false,
    });

    const tooLarge = formatPrecheckOutcome({
      tier: "unsupported",
      codes: ["too_large"],
      messages: ["This repository is 250 MB. Public demo limit is 100 MB."],
      stats: {},
    });
    expect(tooLarge).toEqual({
      tier: "unsupported",
      code: "too_large",
      text: "This repository is 250 MB. Public demo limit is 100 MB.",
      disableAnalyze: true,
      showRunItYourself: true,
    });

    const timeout = formatPrecheckOutcome({
      tier: "unsupported",
      codes: ["clone_timeout"],
      messages: ["Cloning timed out."],
      stats: {},
    });
    expect(timeout.disableAnalyze).toBe(true);
    expect(timeout.showRunItYourself).toBe(true);
  });
});

describe("createPrecheckScheduler", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("debounces for 600 ms and cancels superseded keystrokes", async () => {
    const fetcher = vi.fn(async (slug: string): Promise<PrecheckResult> => ({
      tier: "model",
      codes: [],
      messages: [],
      stats: { slug },
    }));
    const onResult = vi.fn();
    const scheduler = createPrecheckScheduler(fetcher, {
      onWaking: vi.fn(),
      onResult,
      onError: vi.fn(),
    });

    scheduler.schedule("https://github.com/pallets/click", "hybrid", SEEDED_REPOS);
    await vi.advanceTimersByTimeAsync(PRECHECK_DEBOUNCE_MS - 1);
    expect(fetcher).not.toHaveBeenCalled();

    // Typing a new repo before 600 ms replaces the pending timer.
    scheduler.schedule("https://github.com/pallets/flask", "hybrid", SEEDED_REPOS);
    await vi.advanceTimersByTimeAsync(PRECHECK_DEBOUNCE_MS - 1);
    expect(fetcher).not.toHaveBeenCalled();

    await vi.advanceTimersByTimeAsync(1);
    expect(fetcher).toHaveBeenCalledTimes(1);
    expect(fetcher.mock.calls[0][0]).toBe("pallets/flask");
    expect(onResult).toHaveBeenCalledWith(
      "pallets/flask",
      expect.objectContaining({ tier: "model" }),
    );
  });

  it("skips seeded repositories and static mode completely", async () => {
    const fetcher = vi.fn(async (): Promise<PrecheckResult> => ({
      tier: "model",
      codes: [],
      messages: [],
      stats: {},
    }));
    const scheduler = createPrecheckScheduler(fetcher, {
      onWaking: vi.fn(),
      onResult: vi.fn(),
      onError: vi.fn(),
    });

    scheduler.schedule("https://github.com/psf/requests", "hybrid", SEEDED_REPOS);
    await vi.advanceTimersByTimeAsync(PRECHECK_DEBOUNCE_MS + 100);
    expect(fetcher).not.toHaveBeenCalled();

    scheduler.schedule("https://github.com/pallets/flask", "static", SEEDED_REPOS);
    await vi.advanceTimersByTimeAsync(PRECHECK_DEBOUNCE_MS + 100);
    expect(fetcher).not.toHaveBeenCalled();
  });

  it("shows waking notice after 3 seconds while precheck is in flight", async () => {
    let resolveFetch!: (val: PrecheckResult) => void;
    const fetcher = vi.fn(
      () =>
        new Promise<PrecheckResult>((resolve) => {
          resolveFetch = resolve;
        }),
    );
    const onWaking = vi.fn();
    const onResult = vi.fn();
    const scheduler = createPrecheckScheduler(fetcher, {
      onWaking,
      onResult,
      onError: vi.fn(),
    });

    scheduler.schedule("https://github.com/pallets/flask", "hybrid", []);
    await vi.advanceTimersByTimeAsync(PRECHECK_DEBOUNCE_MS);
    expect(fetcher).toHaveBeenCalledTimes(1);
    expect(onWaking).not.toHaveBeenCalledWith(true);

    await vi.advanceTimersByTimeAsync(PRECHECK_WAKE_DELAY_MS);
    expect(onWaking).toHaveBeenCalledWith(true);

    resolveFetch({
      tier: "heuristic",
      codes: ["short_history"],
      messages: ["Short history"],
      stats: {},
    });
    await vi.runAllTimersAsync();
    expect(onWaking).toHaveBeenLastCalledWith(false);
    expect(onResult).toHaveBeenCalledTimes(1);
  });
});
