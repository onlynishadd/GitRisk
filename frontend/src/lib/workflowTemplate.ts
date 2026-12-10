export const WORKFLOW_TARGET_PLACEHOLDER = "__TARGET_REPO_MODEL__";

export const WORKFLOW_TEMPLATE = `name: GitRisk PR Review

on:
  pull_request:
    types: [opened, synchronize, reopened]
  workflow_call:
    inputs:
      gitrisk-ref:
        description: "Pinned GitRisk tag or 40-char commit SHA (never a mutable branch)."
        required: false
        type: string
        default: "v0.1.0"

permissions:
  contents: read
  pull-requests: write

concurrency:
  group: \${{ github.workflow }}-pr-\${{ github.event.pull_request.number || github.ref }}
  cancel-in-progress: true

jobs:
  pr-risk:
    # Skip pull requests coming from forks so untrusted code never triggers repository caches or tokens.
    if: github.event.pull_request.head.repo.full_name == github.repository
    runs-on: ubuntu-latest
    timeout-minutes: 30

    steps:
      - name: Check out repository with full git history
        uses: actions/checkout@v4
        with:
          fetch-depth: 0

      - name: Check out GitRisk
        uses: actions/checkout@v4
        with:
          repository: onlynishadd/GitRisk
          ref: \${{ inputs.gitrisk-ref || 'v0.1.0' }}
          path: .gitrisk

      - name: Analyze PR risk
        id: gitrisk
        uses: ./.gitrisk/github-action
        with:
          base-sha: \${{ github.event.pull_request.base.sha }}
          head-sha: \${{ github.event.pull_request.head.sha }}
          python-version: "3.11"
          repo-path: "."
          model-name: "__TARGET_REPO_MODEL__"

      - name: Post or update PR comment
        uses: actions/github-script@v7
        env:
          COMMENT_PATH: \${{ steps.gitrisk.outputs.comment-file }}
        with:
          script: |
            const fs = require("fs");
            // Keep historical "<!-- coderisk-ai -->" marker so existing PRs update in place without duplicates.
            const marker = "<!-- coderisk-ai -->";
            const body = fs.readFileSync(process.env.COMMENT_PATH, "utf8");
            const { owner, repo } = context.repo;
            const issue_number = context.issue.number;

            const comments = await github.paginate(
              github.rest.issues.listComments,
              { owner, repo, issue_number, per_page: 100 }
            );
            const existing = comments.find((c) => c.body && c.body.includes(marker));

            if (existing) {
              await github.rest.issues.updateComment({
                owner,
                repo,
                comment_id: existing.id,
                body,
              });
            } else {
              await github.rest.issues.createComment({
                owner,
                repo,
                issue_number,
                body,
              });
            }`;

export function renderWorkflowYaml(owner: string, name: string): string {
  const safeSlug = `${owner}__${name}`;
  return WORKFLOW_TEMPLATE.replace(WORKFLOW_TARGET_PLACEHOLDER, safeSlug);
}
