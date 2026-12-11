import { describe, expect, it } from "vitest";
import {
  UNREACHABLE_FETCH_MESSAGE,
  formatClientError,
  formatHttpErrorMessage,
  formatQueuedMessage,
  parseRetryAfterSeconds,
} from "./errors.ts";

describe("parseRetryAfterSeconds", () => {
  it("parses numeric seconds and HTTP date headers", () => {
    expect(parseRetryAfterSeconds("45")).toBe(45);
    expect(parseRetryAfterSeconds("0")).toBe(1);
    expect(parseRetryAfterSeconds(null)).toBeNull();
    expect(parseRetryAfterSeconds("not-valid")).toBeNull();

    const nowMs = Date.UTC(2026, 11, 10, 12, 0, 0);
    const futureHeader = new Date(nowMs + 120_000).toUTCString();
    expect(parseRetryAfterSeconds(futureHeader, nowMs)).toBe(120);
  });
});

describe("formatQueuedMessage", () => {
  it("shows exact slot position when queued", () => {
    expect(formatQueuedMessage(1)).toBe("Waiting for a free slot, position 1");
    expect(formatQueuedMessage(4)).toBe("Waiting for a free slot, position 4");
    expect(formatQueuedMessage(null)).toBe("Queued for analysis");
  });
});

describe("formatHttpErrorMessage", () => {
  it("maps 422, 413, 429, and 503 responses into plain language", () => {
    expect(formatHttpErrorMessage(422, "Repository not found or not public")).toBe(
      "Repository not found or not public",
    );
    expect(formatHttpErrorMessage(413, "Repository is larger than 100 MB")).toBe(
      "Repository is larger than 100 MB",
    );
    expect(formatHttpErrorMessage(413, "")).toBe(
      "This repository or request exceeds the size limit.",
    );
    expect(formatHttpErrorMessage(429, "Rate limit exceeded", 180)).toBe(
      "Too many requests. Try again in 3 minutes.",
    );
    expect(formatHttpErrorMessage(503, "Analysis queue is full.", 60)).toBe(
      "The analysis queue is full. Try again in 1 minute.",
    );
    expect(formatHttpErrorMessage(503, "Server storage is full.", 3600)).toBe(
      "The analysis server is temporarily out of storage. Try again in 1 hour.",
    );
  });
});

describe("formatClientError", () => {
  it("maps TypeError network errors to friendly wake message and preserves server messages", () => {
    expect(formatClientError(new TypeError("Failed to fetch"))).toBe(
      UNREACHABLE_FETCH_MESSAGE,
    );
    expect(formatClientError(new TypeError("Load failed"))).toBe(
      UNREACHABLE_FETCH_MESSAGE,
    );
    expect(
      formatClientError(
        Object.assign(new Error("This repository is larger than 100 MB."), {
          status: 413,
        }),
      ),
    ).toBe("This repository is larger than 100 MB.");
    expect(formatClientError(new Error("unexpected raw browser trace"))).toBe(
      "Unable to complete request. Try again in a minute.",
    );
    expect(formatClientError("raw browser glitch")).toBe(
      "Unable to complete request. Try again in a minute.",
    );
  });
});
