export function parseRetryAfterSeconds(
  raw: string | null | undefined,
  nowMs = Date.now(),
): number | null {
  if (!raw) {
    return null;
  }
  const trimmed = raw.trim();
  if (!trimmed) {
    return null;
  }
  if (/^\d+$/.test(trimmed)) {
    const secs = Number.parseInt(trimmed, 10);
    return Number.isFinite(secs) && secs >= 0 ? Math.max(1, secs) : null;
  }
  const parsedDate = Date.parse(trimmed);
  if (Number.isFinite(parsedDate)) {
    const diffSec = Math.ceil((parsedDate - nowMs) / 1000);
    return Math.max(1, diffSec);
  }
  return null;
}

export function formatRetryWait(seconds: number): string {
  const clamped = Math.max(1, Math.round(seconds));
  if (clamped < 60) {
    return clamped === 1 ? "1 second" : `${clamped} seconds`;
  }
  if (clamped < 3600) {
    const mins = Math.round(clamped / 60);
    return mins === 1 ? "1 minute" : `${mins} minutes`;
  }
  const hours = Math.round(clamped / 3600);
  return hours === 1 ? "1 hour" : `${hours} hours`;
}

export function formatQueuedMessage(queuePosition?: number | null): string {
  if (typeof queuePosition === "number" && Number.isFinite(queuePosition) && queuePosition >= 1) {
    return `Waiting for a free slot, position ${Math.floor(queuePosition)}`;
  }
  return "Queued for analysis";
}

export function formatHttpErrorMessage(
  status: number,
  serverMessage: string,
  retryAfterSeconds?: number | null,
): string {
  const trimmed = serverMessage.trim();
  const waitSuffix =
    typeof retryAfterSeconds === "number" && retryAfterSeconds > 0
      ? ` Try again in ${formatRetryWait(retryAfterSeconds)}.`
      : " Please try again shortly.";

  if (status === 422) {
    return trimmed || "Enter a valid public GitHub repository URL.";
  }

  if (status === 413) {
    return trimmed || "This repository or request exceeds the size limit.";
  }

  if (status === 429) {
    return `Too many requests.${waitSuffix}`;
  }

  if (status === 503) {
    if (/queue/i.test(trimmed)) {
      return `The analysis queue is full.${waitSuffix}`;
    }
    if (/storage|disk/i.test(trimmed)) {
      return `The analysis server is temporarily out of storage.${waitSuffix}`;
    }
    const base = trimmed ? trimmed.replace(/\.+$/, "") : "The analysis server is busy";
    return `${base}.${waitSuffix}`;
  }

  return trimmed || "Request failed.";
}
