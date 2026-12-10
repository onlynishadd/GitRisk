const TEST_DIR_SEGMENTS = new Set(["test", "tests", "testing"]);
const RESERVED_PREFIXES = new Set(["about", "api", "assets", "seed"]);
const VALID_SEGMENT_RE = /^[\w.-]+$/;

export interface ParsedRepoSlug {
  owner: string;
  name: string;
}

export interface ParsedGitHubUrl extends ParsedRepoSlug {
  canonicalUrl: string;
}

/**
 * Return true if filePath looks like a Python test file or lives under a test directory.
 */
export function isTestFilePath(filePath: string): boolean {
  const normalized = filePath.replace(/\\/g, "/").trim();
  if (!normalized) {
    return false;
  }
  const segments = normalized.split("/").filter(Boolean);
  if (segments.length === 0) {
    return false;
  }
  const lowerSegments = segments.map((seg) => seg.toLowerCase());
  for (let i = 0; i < lowerSegments.length - 1; i += 1) {
    if (TEST_DIR_SEGMENTS.has(lowerSegments[i])) {
      return true;
    }
  }
  const baseName = lowerSegments[lowerSegments.length - 1];
  if (TEST_DIR_SEGMENTS.has(baseName)) {
    return true;
  }
  return (
    baseName === "conftest.py" ||
    (baseName.startsWith("test_") && baseName.endsWith(".py")) ||
    (baseName.endsWith("_test.py") && baseName.length > "_test.py".length)
  );
}

/**
 * Split a repo-relative file path into directory prefix and file name.
 */
export function splitFilePath(fullPath: string): {
  dirPrefix: string;
  fileName: string;
} {
  const slashIdx = fullPath.lastIndexOf("/");
  if (slashIdx === -1) {
    return { dirPrefix: "", fileName: fullPath };
  }
  return {
    dirPrefix: fullPath.slice(0, slashIdx + 1),
    fileName: fullPath.slice(slashIdx + 1),
  };
}

/**
 * Parse a path like "/psf/requests", "/psf/requests.git/", or "/psf/requests/tree/main/src".
 * Reserved single-segment or prefixed paths (about, api, assets) return null.
 */
export function parseRepoPathname(pathname: string): ParsedRepoSlug | null {
  const rawSegments = pathname
    .split("?")[0]
    .split("#")[0]
    .split("/")
    .map((s) => s.trim())
    .filter(Boolean);

  if (rawSegments.length === 0) {
    return null;
  }
  if (RESERVED_PREFIXES.has(rawSegments[0].toLowerCase())) {
    return null;
  }
  if (rawSegments.length < 2) {
    return null;
  }

  let segments = rawSegments;
  if (
    segments.length > 2 &&
    (segments[2].toLowerCase() === "tree" || segments[2].toLowerCase() === "blob")
  ) {
    segments = segments.slice(0, 2);
  } else if (segments.length > 2) {
    return null;
  }

  const owner = segments[0];
  let name = segments[1];
  if (name.toLowerCase().endsWith(".git")) {
    name = name.slice(0, -4);
  }

  if (!VALID_SEGMENT_RE.test(owner) || !VALID_SEGMENT_RE.test(name)) {
    return null;
  }
  return { owner, name };
}

/**
 * Parse a pasted GitHub URL into canonical owner, name, and https://github.com/owner/name.
 */
export function parseGitHubRepoUrl(input: string): ParsedGitHubUrl | null {
  const trimmed = input.trim();
  if (!trimmed || /\s/.test(trimmed)) {
    return null;
  }
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    return null;
  }
  if (
    parsed.protocol !== "https:" ||
    parsed.hostname.toLowerCase() !== "github.com"
  ) {
    return null;
  }
  if (parsed.search || parsed.hash) {
    return null;
  }
  const slug = parseRepoPathname(parsed.pathname);
  if (!slug) {
    return null;
  }
  return {
    ...slug,
    canonicalUrl: `https://github.com/${slug.owner}/${slug.name}`,
  };
}
