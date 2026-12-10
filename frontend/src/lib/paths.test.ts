import { describe, expect, it } from "vitest";
import {
  isTestFilePath,
  parseGitHubRepoUrl,
  parseRepoPathname,
  splitFilePath,
} from "./paths.ts";

describe("isTestFilePath", () => {
  it("matches test directories, test_ prefixes, _test suffixes, and conftest.py", () => {
    expect(isTestFilePath("tests/test_models.py")).toBe(true);
    expect(isTestFilePath("pkg/test/helpers.py")).toBe(true);
    expect(isTestFilePath("src/testing/fixtures.py")).toBe(true);
    expect(isTestFilePath("src/test_sessions.py")).toBe(true);
    expect(isTestFilePath("src/auth_test.py")).toBe(true);
    expect(isTestFilePath("conftest.py")).toBe(true);
    expect(isTestFilePath("tests\\nested\\foo.py")).toBe(true);
  });

  it("does not match regular source files", () => {
    expect(isTestFilePath("src/requests/models.py")).toBe(false);
    expect(isTestFilePath("src/testing_utils.py")).toBe(false);
    expect(isTestFilePath("src/contest.py")).toBe(false);
    expect(isTestFilePath("src/protest_handler.py")).toBe(false);
  });
});

describe("parseRepoPathname & parseGitHubRepoUrl", () => {
  it("parses /{owner}/{repo} and strips .git, trailing slash, /tree/* and /blob/*", () => {
    expect(parseRepoPathname("/psf/requests")).toEqual({
      owner: "psf",
      name: "requests",
    });
    expect(parseRepoPathname("/psf/requests/")).toEqual({
      owner: "psf",
      name: "requests",
    });
    expect(parseRepoPathname("/psf/requests.git")).toEqual({
      owner: "psf",
      name: "requests",
    });
    expect(parseRepoPathname("/psf/requests/tree/main/src/requests")).toEqual({
      owner: "psf",
      name: "requests",
    });
    expect(parseRepoPathname("/psf/requests/blob/main/README.md")).toEqual({
      owner: "psf",
      name: "requests",
    });
  });

  it("ignores empty, single-segment, and reserved paths (about, api, assets, seed)", () => {
    expect(parseRepoPathname("/")).toBeNull();
    expect(parseRepoPathname("/about")).toBeNull();
    expect(parseRepoPathname("/api")).toBeNull();
    expect(parseRepoPathname("/assets")).toBeNull();
    expect(parseRepoPathname("/seed")).toBeNull();
    expect(parseRepoPathname("/api/repos")).toBeNull();
    expect(parseRepoPathname("/assets/main.js")).toBeNull();
    expect(parseRepoPathname("/seed/index.json")).toBeNull();
    expect(parseRepoPathname("/seed/psf__requests.json")).toBeNull();
    expect(parseRepoPathname("/psf")).toBeNull();
    expect(parseRepoPathname("/psf/requests/issues/12")).toBeNull();
  });

  it("normalizes pasted GitHub URLs and rejects invalid ones", () => {
    expect(
      parseGitHubRepoUrl("https://github.com/psf/requests.git/"),
    ).toEqual({
      owner: "psf",
      name: "requests",
      canonicalUrl: "https://github.com/psf/requests",
    });
    expect(
      parseGitHubRepoUrl("https://github.com/psf/requests/tree/v2.32.0/src"),
    ).toEqual({
      owner: "psf",
      name: "requests",
      canonicalUrl: "https://github.com/psf/requests",
    });
    expect(parseGitHubRepoUrl("not-a-url")).toBeNull();
    expect(parseGitHubRepoUrl("http://github.com/psf/requests")).toBeNull();
    expect(parseGitHubRepoUrl("https://example.com/psf/requests")).toBeNull();
    expect(parseGitHubRepoUrl("https://github.com/a/b; whoami")).toBeNull();
  });
});

describe("splitFilePath", () => {
  it("splits directory prefix from file name", () => {
    expect(splitFilePath("src/requests/models.py")).toEqual({
      dirPrefix: "src/requests/",
      fileName: "models.py",
    });
    expect(splitFilePath("setup.py")).toEqual({
      dirPrefix: "",
      fileName: "setup.py",
    });
  });
});
