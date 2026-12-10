import { afterEach, describe, expect, it, vi } from "vitest";
import {
  SERVER_UNREACHABLE_MS,
  WAKE_NOTICE_DELAY_MS,
  startWakeMonitor,
} from "./wake.ts";

describe("Hybrid wake-up timer monitor", () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it("shows waking notice after 3s and clears when server responds", () => {
    vi.useFakeTimers();
    const onWaking = vi.fn();
    const onUnreachable = vi.fn();
    const onAbort = vi.fn();

    const ctrl = startWakeMonitor({ onWaking, onUnreachable, onAbort });

    vi.advanceTimersByTime(WAKE_NOTICE_DELAY_MS - 1);
    expect(onWaking).not.toHaveBeenCalled();

    vi.advanceTimersByTime(1);
    expect(onWaking).toHaveBeenCalledTimes(1);
    expect(onUnreachable).not.toHaveBeenCalled();

    ctrl.markResponded();
    vi.advanceTimersByTime(SERVER_UNREACHABLE_MS);
    expect(onUnreachable).not.toHaveBeenCalled();
    expect(onAbort).not.toHaveBeenCalled();
  });

  it("does not fire waking or unreachable if response returns before 3s", () => {
    vi.useFakeTimers();
    const onWaking = vi.fn();
    const onUnreachable = vi.fn();
    const ctrl = startWakeMonitor({ onWaking, onUnreachable });

    vi.advanceTimersByTime(1200);
    ctrl.markResponded();

    vi.advanceTimersByTime(SERVER_UNREACHABLE_MS);
    expect(onWaking).not.toHaveBeenCalled();
    expect(onUnreachable).not.toHaveBeenCalled();
  });

  it("marks server unreachable and aborts after 90 seconds with no response", () => {
    vi.useFakeTimers();
    const onWaking = vi.fn();
    const onUnreachable = vi.fn();
    const onAbort = vi.fn();

    startWakeMonitor({ onWaking, onUnreachable, onAbort });

    vi.advanceTimersByTime(WAKE_NOTICE_DELAY_MS);
    expect(onWaking).toHaveBeenCalledTimes(1);

    vi.advanceTimersByTime(SERVER_UNREACHABLE_MS - WAKE_NOTICE_DELAY_MS - 1);
    expect(onUnreachable).not.toHaveBeenCalled();

    vi.advanceTimersByTime(1);
    expect(onAbort).toHaveBeenCalledTimes(1);
    expect(onUnreachable).toHaveBeenCalledTimes(1);
  });
});
