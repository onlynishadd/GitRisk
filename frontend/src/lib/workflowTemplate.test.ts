import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  WORKFLOW_TARGET_PLACEHOLDER,
  WORKFLOW_TEMPLATE,
  renderWorkflowYaml,
} from "./workflowTemplate.ts";

describe("GitHub Action workflow template", () => {
  it("matches github-action/example-workflow.yml apart from the target placeholder", () => {
    const workflowFile = path.resolve(
      import.meta.dirname,
      "../../../github-action/example-workflow.yml",
    );
    const fileText = readFileSync(workflowFile, "utf-8")
      .replace(/\r\n/g, "\n")
      .trimEnd();
    const restoredTemplate = WORKFLOW_TEMPLATE.replace(
      WORKFLOW_TARGET_PLACEHOLDER,
      "repo",
    )
      .replace(/\r\n/g, "\n")
      .trimEnd();

    expect(restoredTemplate).toBe(fileText);
  });

  it("renders repository owner/name into the template without leaving placeholder", () => {
    const rendered = renderWorkflowYaml("psf", "requests");
    expect(rendered).not.toContain(WORKFLOW_TARGET_PLACEHOLDER);
    expect(rendered).toContain('model-name: "psf__requests"');
  });
});
