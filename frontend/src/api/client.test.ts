import fs from "node:fs";
import path from "node:path";
import { describe, expect, it, vi } from "vitest";
import {
  ApiError,
  analyzeRepo,
  getJob,
  getSeedRisk,
  listRepos,
  normalizeSeedIndex,
  pingHealth,
  precheckRepo,
  resolveApiBase,
  resolveApiMode,
  seedPayloadToRiskResponse,
} from "./client.ts";
import { UNREACHABLE_FETCH_MESSAGE } from "../lib/errors.ts";
import type { SeedRepoPayload } from "./types.ts";

describe("API mode and base URL configuration", () => {
  it("defaults mode to server and normalizes valid modes", () => {
    expect(resolveApiMode(undefined)).toBe("server");
    expect(resolveApiMode("")).toBe("server");
    expect(resolveApiMode("unknown")).toBe("server");
    expect(resolveApiMode("static")).toBe("static");
    expect(resolveApiMode("  HYBRID ")).toBe("hybrid");
  });

  it("defaults base URL to same origin and strips trailing slashes", () => {
    expect(resolveApiBase(undefined)).toBe("");
    expect(resolveApiBase("")).toBe("");
    expect(resolveApiBase("https://api.example.com/")).toBe(
      "https://api.example.com",
    );
    expect(resolveApiBase("https://api.example.com///")).toBe(
      "https://api.example.com",
    );
  });
});

describe("Mode switching and credentials policy", () => {
  it("static mode reads seed files only, sends no cookies, and blocks server endpoints", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url === "/seed/index.json") {
        return new Response(
          JSON.stringify([
            { repo: "psf/requests", date: "2026-12-10T10:00:00Z", file_count: 1 },
          ]),
          { status: 200 },
        );
      }
      if (url === "/seed/psf__requests.json") {
        const seedPayload: SeedRepoPayload = {
          repo: "psf/requests",
          url: "https://github.com/psf/requests",
          analysis_date: "2026-12-10T10:00:00Z",
          model_name: "psf__requests",
          trained_at: "2026-12-10T09:58:00Z",
          files: [
            {
              rank: 1,
              path: "src/requests/models.py",
              percentile: 100.0,
              level: "high",
              nloc: 500,
              reasons: [],
              functions: [],
            },
          ],
        };
        return new Response(JSON.stringify(seedPayload), { status: 200 });
      }
      return new Response(null, { status: 404 });
    });

    const repos = await listRepos({
      mode: "static",
      baseUrl: "https://server.example.com/",
      fetchFn: fetchMock as unknown as typeof fetch,
    });
    expect(repos).toHaveLength(1);
    expect(repos[0].owner).toBe("psf");
    expect(repos[0].is_seeded).toBe(true);
    expect(fetchMock).toHaveBeenCalledWith(
      "/seed/index.json",
      expect.objectContaining({ credentials: "omit" }),
    );

    const seeded = await getSeedRisk(
      "psf",
      "requests",
      fetchMock as unknown as typeof fetch,
    );
    expect(seeded?.is_seeded).toBe(true);
    expect(seeded?.files[0].file_path).toBe("src/requests/models.py");

    const missing = await getSeedRisk(
      "pallets",
      "flask",
      fetchMock as unknown as typeof fetch,
    );
    expect(missing).toBeNull();

    const callCountBefore = fetchMock.mock.calls.length;
    pingHealth({
      mode: "static",
      baseUrl: "https://server.example.com",
      fetchFn: fetchMock as unknown as typeof fetch,
    });
    expect(fetchMock.mock.calls.length).toBe(callCountBefore);

    await expect(
      analyzeRepo("https://github.com/pallets/flask", false, undefined, {
        mode: "static",
        baseUrl: "https://server.example.com",
        fetchFn: fetchMock as unknown as typeof fetch,
      }),
    ).rejects.toThrow(/static mode/i);
    await expect(
      getJob("job-1", undefined, {
        mode: "static",
        baseUrl: "https://server.example.com",
        fetchFn: fetchMock as unknown as typeof fetch,
      }),
    ).rejects.toThrow(/static mode/i);
    expect(fetchMock.mock.calls.length).toBe(callCountBefore);
  });

  it("hybrid mode reads seed index without waking server and omits cookies on server calls", async () => {
    const fetchMock = vi.fn(async () =>
      new Response(JSON.stringify({ job_id: "j-1" }), { status: 202 }),
    );

    await listRepos({
      mode: "hybrid",
      baseUrl: "https://server.example.com/",
      fetchFn: fetchMock as unknown as typeof fetch,
    });
    expect(fetchMock).toHaveBeenCalledWith(
      "/seed/index.json",
      expect.objectContaining({ credentials: "omit" }),
    );

    pingHealth({
      mode: "hybrid",
      baseUrl: "https://server.example.com/",
      fetchFn: fetchMock as unknown as typeof fetch,
    });
    expect(fetchMock).toHaveBeenCalledWith(
      "https://server.example.com/health",
      expect.objectContaining({ credentials: "omit", method: "GET" }),
    );

    await analyzeRepo("https://github.com/pallets/flask", false, undefined, {
      mode: "hybrid",
      baseUrl: "https://server.example.com/",
      fetchFn: fetchMock as unknown as typeof fetch,
    });
    expect(fetchMock).toHaveBeenCalledWith(
      "https://server.example.com/analyze",
      expect.objectContaining({ credentials: "omit", method: "POST" }),
    );
  });
});

describe("Seed schema and SPA fallback artifacts", () => {
  it("normalizes seed index and repo payload from exported public/seed files", () => {
    const seedDir = path.resolve(import.meta.dirname, "../../public/seed");
    const indexRaw = JSON.parse(
      fs.readFileSync(path.join(seedDir, "index.json"), "utf8"),
    ) as unknown;
    const repos = normalizeSeedIndex(indexRaw);
    expect(repos.length).toBeGreaterThan(0);

    const first = repos[0];
    const seedFile = path.join(seedDir, `${first.owner}__${first.name}.json`);
    const payload = JSON.parse(
      fs.readFileSync(seedFile, "utf8"),
    ) as SeedRepoPayload;
    expect(payload.repo).toBe(`${first.owner}/${first.name}`);
    expect(payload.files[0]).not.toHaveProperty("risk_score");
    expect(payload.files[0]).toHaveProperty("rank");
    expect(payload.files[0]).toHaveProperty("path");
    expect(payload.files[0]).toHaveProperty("percentile");
    expect(payload.files[0]).toHaveProperty("level");

    const mapped = seedPayloadToRiskResponse(payload);
    expect(mapped.is_seeded).toBe(true);
    expect(mapped.files[0].file_path).toBe(payload.files[0].path);
    expect(mapped.files[0].risk_percentile).toBe(payload.files[0].percentile);
    expect(mapped.files[0].risk_level).toBe(payload.files[0].level);
  });

  it("ships Netlify _redirects and Vercel vercel.json SPA fallbacks", () => {
    const publicDir = path.resolve(import.meta.dirname, "../../public");
    const redirects = fs.readFileSync(
      path.join(publicDir, "_redirects"),
      "utf8",
    );
    expect(redirects.trim()).toBe("/* /index.html 200");

    const vercel = JSON.parse(
      fs.readFileSync(
        path.resolve(import.meta.dirname, "../../vercel.json"),
        "utf8",
      ),
    ) as { rewrites: Array<{ source: string; destination: string }> };
    expect(vercel).toEqual({
      rewrites: [{ source: "/(.*)", destination: "/index.html" }],
    });
  });

  it("calls /precheck with encoded slug and maps Failed to fetch into ApiError", async () => {
    const fetchOk = vi.fn(async () => {
      return new Response(
        JSON.stringify({
          tier: "model",
          codes: [],
          messages: [],
          stats: { history_days: 1200, commit_count: 500 },
        }),
        { status: 200 },
      );
    });
    const controller = new AbortController();
    const res = await precheckRepo("pallets/flask", controller.signal, {
      mode: "hybrid",
      baseUrl: "https://api.example.com",
      fetchFn: fetchOk as unknown as typeof fetch,
    });
    expect(res.tier).toBe("model");
    expect(fetchOk).toHaveBeenCalledWith(
      "https://api.example.com/precheck?repo=pallets%2Fflask",
      expect.objectContaining({
        credentials: "omit",
        signal: controller.signal,
      }),
    );

    const fetchDown = vi.fn(async () => {
      throw new TypeError("Failed to fetch");
    });
    await expect(
      precheckRepo("pallets/flask", undefined, {
        mode: "hybrid",
        baseUrl: "https://api.example.com",
        fetchFn: fetchDown as unknown as typeof fetch,
      }),
    ).rejects.toThrowError(new ApiError(0, UNREACHABLE_FETCH_MESSAGE));
  });
});
