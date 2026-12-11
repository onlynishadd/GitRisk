import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { RUN_IT_YOURSELF_URL } from "../lib/constants.ts";
import { formatPrecheckOutcome } from "../lib/precheck.ts";
import { JobProgress } from "./JobProgress.tsx";
import { RepoForm } from "./RepoForm.tsx";
import { RiskTable } from "./RiskTable.tsx";

const BASE_FORM_PROPS = {
  apiMode: "hybrid" as const,
  urlInput: "https://github.com/pallets/flask",
  isRunning: false,
  repos: [],
  selectedRepoSlug: null,
  onUrlChange: vi.fn(),
  onAnalyze: vi.fn(),
  onSelectRepo: vi.fn(),
  onValidationFail: vi.fn(),
};

const SAMPLE_FILES = [
  {
    file_path: "src/app.py",
    risk_score: 0.85,
    risk_percentile: 95.0,
    risk_level: "high" as const,
    rank: 1,
    nloc: 120,
    reasons: [],
    functions: [],
  },
];

describe("Eligibility tier UI rendering", () => {
  it("renders model tier eligibility under the input with enabled Analyze", () => {
    const html = renderToStaticMarkup(
      createElement(RepoForm, {
        ...BASE_FORM_PROPS,
        precheckDisplay: formatPrecheckOutcome({
          tier: "model",
          codes: [],
          messages: [],
          stats: {},
        }),
      }),
    );
    expect(html).toContain("Eligible: a trained model will rank this repository.");
    expect(html).not.toContain('disabled=""');
  });

  it("renders heuristic tier with Model-free ranking label and enabled Analyze", () => {
    const html = renderToStaticMarkup(
      createElement(RepoForm, {
        ...BASE_FORM_PROPS,
        precheckDisplay: formatPrecheckOutcome({
          tier: "heuristic",
          codes: ["short_history"],
          messages: ["History is 180 days; model training needs 900 days."],
          stats: {},
        }),
      }),
    );
    expect(html).toContain(
      "Model-free ranking: History is 180 days; model training needs 900 days.",
    );
    expect(html).not.toContain('disabled=""');
  });

  it("disables Analyze for unsupported repos and links Run it yourself for too_large", () => {
    const htmlLarge = renderToStaticMarkup(
      createElement(RepoForm, {
        ...BASE_FORM_PROPS,
        precheckDisplay: formatPrecheckOutcome({
          tier: "unsupported",
          codes: ["too_large"],
          messages: ["This repository is 240 MB. Public demo limit is 100 MB."],
          stats: {},
        }),
      }),
    );
    expect(htmlLarge).toContain(
      "This repository is 240 MB. Public demo limit is 100 MB.",
    );
    expect(htmlLarge).toContain("disabled");
    expect(htmlLarge).toContain("Run it yourself");
    expect(htmlLarge).toContain(RUN_IT_YOURSELF_URL);

    const htmlNotPython = renderToStaticMarkup(
      createElement(RepoForm, {
        ...BASE_FORM_PROPS,
        precheckDisplay: formatPrecheckOutcome({
          tier: "unsupported",
          codes: ["not_python"],
          messages: ["This repository is only 12% Python. GitRisk analyzes Python code."],
          stats: {},
        }),
      }),
    );
    expect(htmlNotPython).toContain("disabled");
    expect(htmlNotPython).not.toContain("Run it yourself");
  });

  it("renders waking notice during precheck and Run it yourself link on clone_timeout error", () => {
    const htmlWaking = renderToStaticMarkup(
      createElement(RepoForm, {
        ...BASE_FORM_PROPS,
        precheckWaking: true,
      }),
    );
    expect(htmlWaking).toContain(
      "Waking the analysis server, this can take about a minute.",
    );

    const htmlTimeout = renderToStaticMarkup(
      createElement(JobProgress, {
        job: null,
        error: "Cloning took too long.",
        errorCode: "clone_timeout",
        onRevealReady: vi.fn(),
        onRetry: vi.fn(),
      }),
    );
    expect(htmlTimeout).toContain("Cloning took too long.");
    expect(htmlTimeout).toContain("Run it yourself");
    expect(htmlTimeout).toContain(RUN_IT_YOURSELF_URL);
  });

  it("renders heuristic banner only when RiskTable analysisMode is heuristic", () => {
    const htmlHeuristic = renderToStaticMarkup(
      createElement(RiskTable, {
        files: SAMPLE_FILES,
        repoSlug: "pallets/flask",
        modelName: "heuristic",
        trainedAt: "2026-12-10T10:00:00Z",
        analysisMode: "heuristic",
        modeReason: "Short repository history.",
      }),
    );
    expect(htmlHeuristic).toContain(
      "Model-free ranking: Short repository history. This score has not been validated like the model ranking.",
    );

    const htmlModel = renderToStaticMarkup(
      createElement(RiskTable, {
        files: SAMPLE_FILES,
        repoSlug: "pallets/flask",
        modelName: "pallets__flask",
        trainedAt: "2026-12-10T10:00:00Z",
        analysisMode: "model",
        modeReason: null,
      }),
    );
    expect(htmlModel).not.toContain("Model-free ranking");
    expect(htmlModel).not.toContain("heuristic-notice");
  });
});
