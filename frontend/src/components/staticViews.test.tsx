import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { JobProgress } from "./JobProgress.tsx";
import { NotAnalyzedNotice } from "./NotAnalyzedNotice.tsx";

describe("Static and hybrid informational views", () => {
  it("renders plain-language not-analyzed view with Docker/CLI commands and no error styling", () => {
    const html = renderToStaticMarkup(
      createElement(NotAnalyzedNotice, { owner: "pallets", name: "flask" }),
    );
    expect(html).toContain("GitRisk hasn&#x27;t analyzed pallets/flask on this site yet");
    expect(html).toContain("https://github.com/pallets/flask");
    expect(html).toContain("docker compose up --build");
    expect(html).toContain("uvicorn backend.api.main:app --reload");
    expect(html).not.toContain("failure-panel");
    expect(html).not.toContain('role="alert"');
  });

  it("renders hybrid waking notice, unreachable README fallback, and 404 Start again state", () => {
    const wakingHtml = renderToStaticMarkup(
      createElement(JobProgress, {
        job: null,
        error: null,
        isWaking: true,
        onRevealReady: vi.fn(),
        onRetry: vi.fn(),
      }),
    );
    expect(wakingHtml).toContain(
      "Waking the analysis server, this can take about a minute.",
    );

    const unreachableHtml = renderToStaticMarkup(
      createElement(JobProgress, {
        job: null,
        error: null,
        isUnreachable: true,
        onRevealReady: vi.fn(),
        onRetry: vi.fn(),
      }),
    );
    expect(unreachableHtml).toContain(
      "The analysis server isn&#x27;t responding. Try again in a minute, or run GitRisk yourself",
    );
    expect(unreachableHtml).toContain("https://github.com/onlynishadd/GitRisk#readme");

    const lostJobHtml = renderToStaticMarkup(
      createElement(JobProgress, {
        job: null,
        error: null,
        isLostJob: true,
        onRevealReady: vi.fn(),
        onRetry: vi.fn(),
      }),
    );
    expect(lostJobHtml).toContain(
      "The server restarted and lost this analysis.",
    );
    expect(lostJobHtml).toContain(">Start again<");
  });
});
