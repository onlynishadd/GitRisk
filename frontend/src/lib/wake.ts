export const WAKE_NOTICE_DELAY_MS = 3000;
export const SERVER_UNREACHABLE_MS = 90_000;

export interface WakeControllerCallbacks {
  onWaking: () => void;
  onUnreachable: () => void;
  onAbort?: () => void;
}

export interface WakeController {
  markResponded: () => void;
  cancel: () => void;
}

/**
 * Monitor a hybrid-mode server request for slow cold starts (3s) and cold-start timeout (90s).
 */
export function startWakeMonitor(
  callbacks: WakeControllerCallbacks,
  wakeDelayMs = WAKE_NOTICE_DELAY_MS,
  unreachableDelayMs = SERVER_UNREACHABLE_MS,
): WakeController {
  let settled = false;
  const wakeTimer = setTimeout(() => {
    if (!settled) {
      callbacks.onWaking();
    }
  }, wakeDelayMs);

  const unreachableTimer = setTimeout(() => {
    if (!settled) {
      settled = true;
      clearTimeout(wakeTimer);
      callbacks.onAbort?.();
      callbacks.onUnreachable();
    }
  }, unreachableDelayMs);

  const cleanup = (): void => {
    if (settled) {
      return;
    }
    settled = true;
    clearTimeout(wakeTimer);
    clearTimeout(unreachableTimer);
  };

  return {
    markResponded: cleanup,
    cancel: cleanup,
  };
}
