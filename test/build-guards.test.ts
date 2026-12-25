import { describe, expect, test } from "bun:test";
import { mkdtemp, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { buildIndex } from "../scripts/build-index.js";

const srv = (name: string) => ({
  server: { name, packages: [{ registryType: "npm", identifier: name }] },
});

describe("issue #2: buildIndex crawl plausibility guards", () => {
  test("fails when page 1 has no servers and writes nothing", async () => {
    const outDir = await mkdtemp(path.join(tmpdir(), "mcp-reg-guard-empty-"));
    try {
      await expect(
        buildIndex({
          outDir,
          log: () => {},
          fetchImpl: async () => new Response(JSON.stringify({ servers: [], metadata: { count: 0 } })),
        }),
      ).rejects.toThrow();
      expect(await readdir(outDir)).toEqual([]);
    } finally {
      await rm(outDir, { recursive: true, force: true });
    }
  });

  test("fails when a page returns an error object without servers array (status 200)", async () => {
    const outDir = await mkdtemp(path.join(tmpdir(), "mcp-reg-guard-err-"));
    try {
      await expect(
        buildIndex({
          outDir,
          log: () => {},
          fetchImpl: async (u) => {
            const c = new URL(String(u)).searchParams.get("cursor");
            const payload = c
              ? { error: "upstream timeout" }
              : { servers: [srv("a.b/1")], metadata: { nextCursor: "p2" } };
            return new Response(JSON.stringify(payload));
          },
        }),
      ).rejects.toThrow();
      expect(await readdir(outDir)).toEqual([]);
    } finally {
      await rm(outDir, { recursive: true, force: true });
    }
  });

  test("treats explicit servers: null as an empty page (allowed by schema)", async () => {
    const outDir = await mkdtemp(path.join(tmpdir(), "mcp-reg-guard-null-"));
    try {
      const res = await buildIndex({
        outDir,
        log: () => {},
        fetchImpl: async (u) => {
          const c = new URL(String(u)).searchParams.get("cursor");
          const payload = c
            ? { servers: null, metadata: {} }
            : { servers: [srv("a.b/1")], metadata: { nextCursor: "p2" } };
          return new Response(JSON.stringify(payload));
        },
      });
      expect(res.meta.serverCount).toBe(1);
    } finally {
      await rm(outDir, { recursive: true, force: true });
    }
  });

  test("fails when pagination cursor repeats", async () => {
    const outDir = await mkdtemp(path.join(tmpdir(), "mcp-reg-guard-cursor-"));
    try {
      await expect(
        buildIndex({
          outDir,
          log: () => {},
          fetchImpl: async (u) => {
            const c = new URL(String(u)).searchParams.get("cursor");
            return new Response(
              JSON.stringify({ servers: [srv(c ? "a.b/2" : "a.b/1")], metadata: { nextCursor: "p2" } }),
            );
          },
        }),
      ).rejects.toThrow(/cursor/i);
      expect(await readdir(outDir)).toEqual([]);
    } finally {
      await rm(outDir, { recursive: true, force: true });
    }
  });

  test("fails when a high share of records are malformed", async () => {
    const outDir = await mkdtemp(path.join(tmpdir(), "mcp-reg-guard-malformed-"));
    try {
      const malformed = Array.from({ length: 25 }, (_, i) => ({ item: { name: `a.b/bad-${i}` } }));
      await expect(
        buildIndex({
          outDir,
          log: () => {},
          fetchImpl: async () =>
            new Response(JSON.stringify({ servers: [srv("a.b/good"), ...malformed], metadata: {} })),
        }),
      ).rejects.toThrow(/malformed/i);
      expect(await readdir(outDir)).toEqual([]);
    } finally {
      await rm(outDir, { recursive: true, force: true });
    }
  });

  test("fails when serverCount drops >20% below previous meta.json unless allowDrop is set", async () => {
    const workDir = await mkdtemp(path.join(tmpdir(), "mcp-reg-guard-drop-"));
    const prevDir = path.join(workDir, "prev");
    const outDir = path.join(workDir, "out");
    try {
      await import("node:fs/promises").then((fs) => fs.mkdir(prevDir, { recursive: true }));
      await writeFile(
        path.join(prevDir, "meta.json"),
        JSON.stringify({
          version: 1,
          builtAt: "2026-06-01T00:00:00.000Z",
          serverCount: 10,
          remoteCount: 0,
          packageCount: 10,
          bulkRemoved: 0,
          serversFile: "servers.json",
          vectors: {},
        }),
      );

      const sevenServers = Array.from({ length: 7 }, (_, i) => srv(`a.b/s${i}`));
      const fetchSeven = async () => new Response(JSON.stringify({ servers: sevenServers, metadata: {} }));

      await expect(
        buildIndex({
          outDir,
          previousDir: prevDir,
          log: () => {},
          fetchImpl: fetchSeven,
        }),
      ).rejects.toThrow(/dropped/i);

      // With allowDrop: true, the intentional drop succeeds
      const res = await buildIndex({
        outDir,
        previousDir: prevDir,
        allowDrop: true,
        log: () => {},
        fetchImpl: fetchSeven,
      });
      expect(res.meta.serverCount).toBe(7);
    } finally {
      await rm(workDir, { recursive: true, force: true });
    }
  });

  test("checks previousUrl meta.json when previousDir is not set", async () => {
    const outDir = await mkdtemp(path.join(tmpdir(), "mcp-reg-guard-prevurl-"));
    try {
      await expect(
        buildIndex({
          outDir,
          previousUrl: "https://example.invalid/index",
          log: () => {},
          fetchImpl: async (u) => {
            if (String(u).endsWith("/meta.json")) {
              return new Response(JSON.stringify({ serverCount: 100 }));
            }
            return new Response(JSON.stringify({ servers: [srv("a.b/only-one")], metadata: {} }));
          },
        }),
      ).rejects.toThrow(/dropped/i);
      expect(await readdir(outDir)).toEqual([]);
    } finally {
      await rm(outDir, { recursive: true, force: true });
    }
  });
});
