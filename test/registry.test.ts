import { describe, expect, test } from "bun:test";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import http from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import path from "node:path";
import { buildIndex } from "../scripts/build-index.js";
import {
  createRegistryIndex,
  dequantizeInt8,
  dotInt8WithFloat32,
  getConnectableRemotes,
  getRemoteHeaderTemplate,
  getServerDisplayName,
  getServerIcon,
  normalizeVector,
  qualityOf,
  quantizeNormalizedInt8,
  remoteRequiredHeaders,
  ServerSearchIndex,
  toIndexedEntry,
  withoutBulkPublishers,
  type IndexedServerEntry,
  type IndexMeta,
  type RegistryServerEntry,
  type ServersFile,
} from "../src/index.js";
import { createFsCache } from "../src/node.js";

function makeRawEntry(
  overrides: {
    name: string;
    title?: string;
    description?: string;
    remotes?: { type: string; url: string; headers?: { name: string; isRequired?: boolean; value?: string; default?: string }[] }[];
    packages?: { registryType: string; identifier: string }[];
    icons?: { src: string }[];
    repositoryUrl?: string;
    status?: string;
    isLatest?: boolean;
    updatedAt?: string;
  },
): RegistryServerEntry {
  return {
    server: {
      name: overrides.name,
      title: overrides.title,
      description: overrides.description ?? "",
      remotes: overrides.remotes,
      packages: overrides.packages,
      icons: overrides.icons,
      repository: overrides.repositoryUrl
        ? { url: overrides.repositoryUrl }
        : undefined,
    },
    _meta: {
      "io.modelcontextprotocol.registry/official": {
        status: overrides.status ?? "active",
        isLatest: overrides.isLatest ?? true,
        updatedAt: overrides.updatedAt ?? "2026-06-01T00:00:00.000Z",
      },
    },
  };
}

function makeIndexed(
  overrides: Parameters<typeof makeRawEntry>[0],
): IndexedServerEntry {
  const entry = toIndexedEntry(makeRawEntry(overrides));
  if (!entry) throw new Error(`Expected valid entry for ${overrides.name}`);
  return entry;
}

describe("quality heuristics & helpers", () => {
  test("scores verified own-domain, icon, repo, title, and penalizes free hosts", () => {
    const official = makeIndexed({
      name: "com.notion/mcp",
      title: "Notion",
      description: "Read and edit Notion pages",
      remotes: [{ type: "streamable-http", url: "https://mcp.notion.com/v1" }],
      icons: [{ src: "https://notion.com/icon.png" }],
      repositoryUrl: "https://github.com/makenotion/notion-mcp",
    });
    // ownHosted (+2) + icon (+0.5) + repo (+0.5) + title (+0.5) = 3.5
    expect(official.quality).toBe(3.5);
    expect(official.publisher).toBe("notion");
    expect(official.shortName).toBe("mcp");
    expect(official.namespace).toBe("com.notion");
    expect(official.hasRemote).toBe(true);
    expect(official.hasPackages).toBe(false);
    expect(official.remoteTypes).toEqual(["streamable-http"]);

    // io.github.* is NOT counted as verified own-domain even if hosted on github.io
    const freeTier = makeIndexed({
      name: "io.github.alice/demo",
      remotes: [{ type: "sse", url: "https://demo.workers.dev/sse" }],
    });
    expect(freeTier.quality).toBe(-1);

    const ghHosted = makeIndexed({
      name: "io.github.alice/tools",
      title: "Tools",
      remotes: [{ type: "streamable-http", url: "https://alice.github.io/mcp" }],
    });
    expect(ghHosted.quality).toBe(0.5); // title only, not ownHosted
    expect(qualityOf(ghHosted.server, ghHosted.namespace)).toBe(0.5);
  });

  test("keeps both remote and stdio/package servers, drops inactive/non-latest/empty", () => {
    const pkgOnly = makeIndexed({
      name: "io.github.dev/postgres-mcp",
      title: "Postgres MCP",
      packages: [
        { registryType: "npm", identifier: "@dev/postgres-mcp" },
        { registryType: "pypi", identifier: "postgres-mcp" },
      ],
    });
    expect(pkgOnly.hasRemote).toBe(false);
    expect(pkgOnly.hasPackages).toBe(true);
    expect(pkgOnly.packageTypes).toEqual(["npm", "pypi"]);

    const dual = makeIndexed({
      name: "com.stripe/mcp",
      remotes: [{ type: "streamable-http", url: "https://mcp.stripe.com" }],
      packages: [{ registryType: "npm", identifier: "@stripe/mcp" }],
    });
    expect(dual.hasRemote).toBe(true);
    expect(dual.hasPackages).toBe(true);

    expect(
      toIndexedEntry(
        makeRawEntry({
          name: "com.old/deprecated",
          remotes: [{ type: "sse", url: "https://old.com/sse" }],
          status: "deprecated",
        }),
      ),
    ).toBeNull();

    expect(
      toIndexedEntry(
        makeRawEntry({
          name: "com.old/not-latest",
          remotes: [{ type: "sse", url: "https://old.com/sse" }],
          isLatest: false,
        }),
      ),
    ).toBeNull();

    expect(
      toIndexedEntry(makeRawEntry({ name: "com.empty/nothing" })),
    ).toBeNull();
  });

  test("remote header, display name, and icon helpers work", () => {
    const entry = makeIndexed({
      name: "com.example/cool-tool",
      title: "Cool Tool",
      icons: [
        { src: "http://insecure.example/icon.png" },
        { src: "https://example.com/icon.svg" },
      ],
      remotes: [
        {
          type: "streamable-http",
          url: "https://api.example.com/mcp",
          headers: [
            { name: "Authorization", isRequired: true },
            { name: "X-Client", isRequired: true, default: "web" },
            { name: "X-Fixed", isRequired: true, value: "1" },
            { name: "X-Optional", isRequired: false },
          ],
        },
        { type: "websocket", url: "wss://api.example.com/ws" },
      ],
    });

    const remotes = getConnectableRemotes(entry.server);
    expect(remotes).toHaveLength(1);
    expect(getRemoteHeaderTemplate(remotes[0]!)).toEqual({
      Authorization: "",
      "X-Client": "web",
      "X-Fixed": "1",
      "X-Optional": "",
    });
    expect(remoteRequiredHeaders(remotes[0]!)).toEqual(["Authorization"]);
    expect(getServerDisplayName(entry.server)).toBe("Cool Tool");
    expect(getServerDisplayName({ name: "com.example/only-name" })).toBe(
      "only-name",
    );
    expect(getServerIcon(entry.server)).toBe("https://example.com/icon.svg");
  });

  test("withoutBulkPublishers strips namespaces exceeding limit", () => {
    const entries: IndexedServerEntry[] = [];
    for (let i = 0; i < 51; i++) {
      entries.push(
        makeIndexed({
          name: `com.spamfarm/wrapper-${i}`,
          remotes: [{ type: "sse", url: `https://spamfarm.com/${i}` }],
        }),
      );
    }
    for (let i = 0; i < 5; i++) {
      entries.push(
        makeIndexed({
          name: `com.legit/server-${i}`,
          remotes: [{ type: "sse", url: `https://legit.com/${i}` }],
        }),
      );
    }

    const filtered = withoutBulkPublishers(entries);
    expect(filtered).toHaveLength(5);
    expect(filtered.every((e) => e.namespace === "com.legit")).toBe(true);

    expect(withoutBulkPublishers(entries, 3)).toHaveLength(0);
  });
});

describe("int8 vector quantization & cosine accuracy", () => {
  test("maintains >0.998 cosine correlation across random 256-dim vectors", () => {
    // Deterministic PRNG (Mulberry32) so test is 100% reproducible.
    let seed = 0x12345678;
    const rand = () => {
      seed |= 0;
      seed = (seed + 0x6d2b79f5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296 - 0.5;
    };

    const dims = 256;
    const count = 100;
    const floatVecs: Float32Array[] = [];
    const matrix = new Int8Array(count * dims);

    for (let i = 0; i < count; i++) {
      const raw = new Float32Array(dims);
      for (let d = 0; d < dims; d++) raw[d] = rand();
      const unit = normalizeVector(raw);
      floatVecs.push(unit);
      matrix.set(quantizeNormalizedInt8(unit), i * dims);
    }

    // Check self-cosine correlation AND pair-wise dot-product accuracy
    let minSelfCosine = 1;
    let maxAbsErr = 0;
    const query = floatVecs[0]!;

    for (let i = 0; i < count; i++) {
      const unit = floatVecs[i]!;
      const deq = normalizeVector(dequantizeInt8(matrix, i * dims, dims));
      let selfCos = 0;
      for (let d = 0; d < dims; d++) selfCos += unit[d]! * deq[d]!;
      minSelfCosine = Math.min(minSelfCosine, selfCos);

      let exactDot = 0;
      for (let d = 0; d < dims; d++) exactDot += unit[d]! * query[d]!;
      const approxDot = dotInt8WithFloat32(matrix, i * dims, query);
      maxAbsErr = Math.max(maxAbsErr, Math.abs(exactDot - approxDot));
    }

    expect(minSelfCosine).toBeGreaterThan(0.998);
    expect(maxAbsErr).toBeLessThan(0.02);
  });

  test("handles zero vector and clamps out-of-range values safely", () => {
    const zero = normalizeVector([0, 0, 0, 0]);
    expect([...zero]).toEqual([0, 0, 0, 0]);
    const q = quantizeNormalizedInt8([-2.5, -1, 0, 1, 3.0]);
    expect([...q]).toEqual([-127, -127, 0, 127, 127]);
  });
});

describe("ServerSearchIndex hybrid RRF search", () => {
  const dims = 4;
  // Basis vectors:
  // [1, 0, 0, 0] = productivity/notes
  // [0, 1, 0, 0] = databases/sql
  // [0, 0, 1, 0] = payments/billing
  // [0, 0, 0, 1] = weather/misc
  const entries: IndexedServerEntry[] = [
    makeIndexed({
      name: "com.notion/mcp",
      title: "Notion",
      description: "Workspace docs and wiki pages",
      remotes: [{ type: "streamable-http", url: "https://mcp.notion.com" }],
      icons: [{ src: "https://notion.com/icon.png" }],
      updatedAt: "2026-06-05T00:00:00.000Z",
    }),
    makeIndexed({
      name: "io.github.alice/notes-helper",
      title: "Notes Helper",
      description: "Take markdown notes quickly",
      remotes: [{ type: "sse", url: "https://notes.workers.dev/sse" }],
      updatedAt: "2026-06-02T00:00:00.000Z",
    }),
    makeIndexed({
      name: "io.github.bob/pg-stdio",
      title: "Postgres Runner",
      description: "Execute queries against relational tables",
      packages: [{ registryType: "npm", identifier: "@bob/pg-mcp" }],
      updatedAt: "2026-06-04T00:00:00.000Z",
    }),
    makeIndexed({
      name: "com.stripe/mcp",
      title: "Stripe",
      description: "Invoices, subscriptions, and payouts",
      remotes: [{ type: "streamable-http", url: "https://mcp.stripe.com" }],
      packages: [{ registryType: "npm", identifier: "@stripe/mcp" }],
      updatedAt: "2026-06-06T00:00:00.000Z",
    }),
    makeIndexed({
      name: "io.github.carol/forecast",
      title: "Forecast",
      description: "Daily temperature and rain predictions",
      packages: [{ registryType: "pypi", identifier: "forecast-mcp" }],
      updatedAt: "2026-06-01T00:00:00.000Z",
    }),
  ];

  const rawVecs = [
    [0.95, 0.05, 0, 0], // notion
    [1.0, 0, 0, 0], // alice notes-helper (even closer to [1,0,0,0]!)
    [0, 1.0, 0, 0], // bob pg-stdio (sql/db)
    [0, 0, 1.0, 0], // stripe (payments)
    [0, 0, 0, 1.0], // carol forecast (weather)
  ];
  const vectorMatrix = new Int8Array(entries.length * dims);
  rawVecs.forEach((v, i) => {
    vectorMatrix.set(quantizeNormalizedInt8(normalizeVector(v)), i * dims);
  });

  const index = new ServerSearchIndex(entries, vectorMatrix, dims);

  test("exact publisher match leads over stronger vector-only match", () => {
    // Even though notes-helper has cosine 1.0 with [1,0,0,0], exact publisher "notion" leads.
    const res = index.search({
      query: "notion",
      queryVector: [1, 0, 0, 0],
    });
    expect(res.entries[0]?.name).toBe("com.notion/mcp");
  });

  test("intent query vector surfaces semantic match with zero keyword overlap", () => {
    // "sql" does not appear anywhere in pg-stdio's text ("Execute queries against relational tables"),
    // yet vector [0, 1, 0, 0] surfaces io.github.bob/pg-stdio #1!
    const res = index.search({
      query: "sql",
      queryVector: [0, 1, 0, 0],
    });
    expect(res.entries[0]?.name).toBe("io.github.bob/pg-stdio");
  });

  test("common namespace words (io, github) do not pollute keyword search", () => {
    expect(index.commonNamespaceWords.has("io")).toBe(true);
    expect(index.commonNamespaceWords.has("github")).toBe(true);
    // Searching "github" should NOT match io.github.alice/notes-helper etc.
    const res = index.search({ query: "github" });
    expect(res.entries).toHaveLength(0);
  });

  test("empty query sorts by quality desc, then updatedAt desc", () => {
    const res = index.search();
    // notion has quality 3.0 (ownHosted + icon + title), stripe has 2.5 (ownHosted + title)
    expect(res.entries[0]?.name).toBe("com.notion/mcp");
    expect(res.entries[1]?.name).toBe("com.stripe/mcp");
    // forecast & pg-stdio both have quality 0.5; pg-stdio has newer updatedAt
    expect(res.entries[2]?.name).toBe("io.github.bob/pg-stdio");
    expect(res.entries[3]?.name).toBe("io.github.carol/forecast");
    expect(res.entries[4]?.name).toBe("io.github.alice/notes-helper");
  });

  test("filters by remoteOnly, stdioOnly, transport, packageType, and paginates", () => {
    const remote = index.search({ remoteOnly: true });
    expect(remote.entries.every((e) => e.hasRemote)).toBe(true);
    expect(remote.total).toBe(3);

    const stdio = index.search({ stdioOnly: true });
    expect(stdio.entries.every((e) => e.hasPackages)).toBe(true);
    expect(stdio.total).toBe(3);

    const sseOnly = index.search({ transport: "sse" });
    expect(sseOnly.entries.map((e) => e.name)).toEqual([
      "io.github.alice/notes-helper",
    ]);

    const pypiOnly = index.search({ packageType: "pypi" });
    expect(pypiOnly.entries.map((e) => e.name)).toEqual([
      "io.github.carol/forecast",
    ]);

    const page1 = index.search({ limit: 2, offset: 0 });
    expect(page1.entries).toHaveLength(2);
    expect(page1.nextOffset).toBe(2);
    const page2 = index.search({ limit: 2, offset: 2 });
    expect(page2.entries).toHaveLength(2);
    expect(page2.nextOffset).toBe(4);
    const page3 = index.search({ limit: 2, offset: 4 });
    expect(page3.entries).toHaveLength(1);
    expect(page3.nextOffset).toBeUndefined();
  });

  test("getByName and getIcons resolve entries and HTTPS icons", () => {
    expect(index.getByName("com.stripe/mcp")?.publisher).toBe("stripe");
    expect(index.getByName("com.missing/none")).toBeUndefined();
    const icons = index.getIcons(["com.notion/mcp", "com.stripe/mcp", "missing"]);
    expect(icons.size).toBe(1);
    expect(icons.get("com.notion/mcp")).toBe("https://notion.com/icon.png");
  });
});

describe("createRegistryIndex with local HTTP server & createFsCache", () => {
  test("supports ETag 304 Not Modified, disk persistence, deduplication, and offline fallback", async () => {
    const cacheDir = await mkdtemp(path.join(tmpdir(), "mcp-reg-cache-"));
    const dims = 4;

    let currentEtag = '"v1"';
    let failAll = false;
    const hits = { meta: 0, meta304: 0, servers: 0, vectors: 0 };

    const makeSnapshot = (versionTag: string, extraName?: string) => {
      const list = [
        makeIndexed({
          name: "com.notion/mcp",
          title: "Notion",
          description: "Docs and wiki",
          remotes: [{ type: "streamable-http", url: "https://mcp.notion.com" }],
          icons: [{ src: "https://notion.com/icon.png" }],
        }),
        makeIndexed({
          name: "io.github.dev/db-tool",
          title: "DB Tool",
          description: "Relational tables",
          packages: [{ registryType: "npm", identifier: "@dev/db-tool" }],
        }),
      ];
      if (extraName) {
        list.push(
          makeIndexed({
            name: extraName,
            title: "Extra Server",
            description: "Added in v2",
            remotes: [{ type: "sse", url: "https://extra.example.com/sse" }],
          }),
        );
      }
      const vecs = new Int8Array(list.length * dims);
      vecs.set(quantizeNormalizedInt8(normalizeVector([1, 0, 0, 0])), 0);
      vecs.set(quantizeNormalizedInt8(normalizeVector([0, 1, 0, 0])), dims);
      if (extraName) {
        vecs.set(quantizeNormalizedInt8(normalizeVector([0, 0, 1, 0])), dims * 2);
      }
      const serversFile: ServersFile = {
        version: 1,
        builtAt: `2026-06-0${versionTag === "v1" ? "1" : "2"}T00:00:00.000Z`,
        entries: list,
      };
      const meta: IndexMeta = {
        version: 1,
        builtAt: serversFile.builtAt,
        serverCount: list.length,
        remoteCount: list.filter((e) => e.hasRemote).length,
        packageCount: list.filter((e) => e.hasPackages).length,
        bulkRemoved: 0,
        serversFile: "servers.json",
        vectors: {
          "potion-256": {
            file: "vectors-potion-256.i8.bin",
            dimensions: dims,
            dtype: "int8",
            modelId: "minishlab/potion-base-8M",
            byteLength: vecs.byteLength,
          },
        },
      };
      return { meta, serversFile, vecs };
    };

    let snapshot = makeSnapshot("v1");

    const server = http.createServer((req, res) => {
      if (failAll) {
        res.statusCode = 503;
        res.end("down");
        return;
      }
      if (req.url === "/meta.json") {
        hits.meta++;
        if (req.headers["if-none-match"] === currentEtag) {
          hits.meta304++;
          res.statusCode = 304;
          res.setHeader("ETag", currentEtag);
          res.end();
          return;
        }
        res.statusCode = 200;
        res.setHeader("Content-Type", "application/json");
        res.setHeader("ETag", currentEtag);
        res.end(JSON.stringify(snapshot.meta));
        return;
      }
      if (req.url === "/servers.json") {
        hits.servers++;
        res.statusCode = 200;
        res.setHeader("Content-Type", "application/json");
        res.end(JSON.stringify(snapshot.serversFile));
        return;
      }
      if (req.url === "/vectors-potion-256.i8.bin") {
        hits.vectors++;
        res.statusCode = 200;
        res.setHeader("Content-Type", "application/octet-stream");
        res.end(Buffer.from(snapshot.vecs.buffer));
        return;
      }
      res.statusCode = 404;
      res.end("not found");
    });

    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    const port = (server.address() as AddressInfo).port;
    const baseUrl = `http://127.0.0.1:${port}`;

    try {
      const client1 = createRegistryIndex({
        baseUrl,
        vectorModel: "potion-256",
        embedQuery: async (q) => (q === "sql" ? [0, 1, 0, 0] : [1, 0, 0, 0]),
        cache: createFsCache(cacheDir),
      });

      // Concurrent refreshes deduplicate into a single network round-trip.
      const [s1, s2] = await Promise.all([client1.refresh(), client1.refresh()]);
      expect(s1.loaded).toBe(true);
      expect(s2.serverCount).toBe(2);
      expect(s1.hasVectors).toBe(true);
      expect(hits.meta).toBe(1);
      expect(hits.servers).toBe(1);
      expect(hits.vectors).toBe(1);

      // Hybrid search works via embedQuery
      const sqlHit = await client1.search("sql");
      expect(sqlHit.entries[0]?.name).toBe("io.github.dev/db-tool");

      // Second client reading same disk cache gets 304 Not Modified on refresh!
      const client2 = createRegistryIndex({
        baseUrl,
        vectorModel: "potion-256",
        maxAgeMs: 0,
        cache: createFsCache(cacheDir),
      });
      const status304 = await client2.refresh();
      expect(status304.serverCount).toBe(2);
      expect(status304.etag).toBe('"v1"');
      expect(hits.meta).toBe(2);
      expect(hits.meta304).toBe(1);
      expect(hits.servers).toBe(1); // NOT re-downloaded!
      expect(hits.vectors).toBe(1); // NOT re-downloaded!

      // When upstream updates ETag, client fetches new snapshot
      currentEtag = '"v2"';
      snapshot = makeSnapshot("v2", "com.example/extra");
      const statusV2 = await client2.refresh();
      expect(statusV2.serverCount).toBe(3);
      expect(statusV2.etag).toBe('"v2"');
      expect(hits.servers).toBe(2);
      expect(hits.vectors).toBe(2);
      expect((await client2.getByName("com.example/extra"))?.title).toBe(
        "Extra Server",
      );

      // Offline graceful fallback: server returns 503, fresh client uses disk cache!
      failAll = true;
      const client3 = createRegistryIndex({
        baseUrl,
        vectorModel: "potion-256",
        maxAgeMs: 0,
        cache: createFsCache(cacheDir),
      });
      const fallbackRes = await client3.search("notion");
      expect(fallbackRes.entries[0]?.name).toBe("com.notion/mcp");
      expect((await client3.getIcons(["com.notion/mcp"])).get("com.notion/mcp")).toBe(
        "https://notion.com/icon.png",
      );
    } finally {
      server.close();
      await rm(cacheDir, { recursive: true, force: true });
    }
  });
});

describe("buildIndex crawler, retry, pagination & incremental OpenAI vectors", () => {
  test("paginates, retries 503/network errors, skips malformed entries, filters bulk, and reuses OpenAI vectors", async () => {
    const workDir = await mkdtemp(path.join(tmpdir(), "mcp-reg-build-"));
    const prevDir = path.join(workDir, "prev");
    const outDir = path.join(workDir, "site");

    try {
      // Seed a previous snapshot with one unchanged server to test vector reuse.
      const unchangedEntry = makeIndexed({
        name: "com.notion/mcp",
        title: "Notion",
        description: "Workspace docs",
        remotes: [{ type: "streamable-http", url: "https://mcp.notion.com" }],
      });
      const prevVec = new Int8Array(256);
      prevVec[0] = 127;
      await import("node:fs/promises").then((fs) =>
        fs.mkdir(prevDir, { recursive: true }),
      );
      await writeFile(
        path.join(prevDir, "servers.json"),
        JSON.stringify({
          version: 1,
          builtAt: "2026-06-01T00:00:00.000Z",
          entries: [unchangedEntry],
        }),
      );
      await writeFile(
        path.join(prevDir, "vectors-openai-256.i8.bin"),
        Buffer.from(prevVec.buffer),
      );

      let page1Attempts = 0;
      let page2Attempts = 0;
      let openaiCalls = 0;
      let openaiEmbeddedTexts: string[] = [];

      const mockFetch = async (
        input: string | URL | Request,
        init?: RequestInit,
      ): Promise<Response> => {
        const url = typeof input === "string" ? input : input.toString();

        if (url.startsWith("https://mock.registry/v0.1/servers")) {
          const parsed = new URL(url);
          const cursor = parsed.searchParams.get("cursor");

          if (!cursor) {
            page1Attempts++;
            if (page1Attempts === 1) {
              return new Response("upstream error", {
                status: 503,
                statusText: "Service Unavailable",
              });
            }
            return new Response(
              JSON.stringify({
                servers: [
                  makeRawEntry({
                    name: "com.notion/mcp",
                    title: "Notion",
                    description: "Workspace docs",
                    remotes: [
                      { type: "streamable-http", url: "https://mcp.notion.com" },
                    ],
                  }),
                  { malformed: true }, // should be skipped safely
                  null,
                ],
                metadata: { nextCursor: "page-2" },
              }),
              { status: 200, headers: { "content-type": "application/json" } },
            );
          }

          if (cursor === "page-2") {
            page2Attempts++;
            if (page2Attempts === 1) {
              throw new Error("ECONNRESET");
            }
            // Include 1 legit package server + 3 spam entries (with bulkLimit: 2)
            return new Response(
              JSON.stringify({
                servers: [
                  makeRawEntry({
                    name: "io.github.dev/sqlite-mcp",
                    title: "SQLite",
                    description: "Query sqlite files",
                    packages: [{ registryType: "npm", identifier: "sqlite-mcp" }],
                  }),
                  makeRawEntry({
                    name: "com.spam/a",
                    remotes: [{ type: "sse", url: "https://spam.com/a" }],
                  }),
                  makeRawEntry({
                    name: "com.spam/b",
                    remotes: [{ type: "sse", url: "https://spam.com/b" }],
                  }),
                  makeRawEntry({
                    name: "com.spam/c",
                    remotes: [{ type: "sse", url: "https://spam.com/c" }],
                  }),
                ],
                metadata: {},
              }),
              { status: 200, headers: { "content-type": "application/json" } },
            );
          }
        }

        if (url === "https://mock.openai/v1/embeddings") {
          openaiCalls++;
          const body = JSON.parse(String(init?.body)) as { input: string[] };
          openaiEmbeddedTexts = body.input;
          return new Response(
            JSON.stringify({
              data: body.input.map((_, idx) => {
                const vec = new Array<number>(256).fill(0);
                vec[1] = 1;
                return { index: idx, embedding: vec };
              }),
            }),
            { status: 200, headers: { "content-type": "application/json" } },
          );
        }

        return new Response("not found", { status: 404 });
      };

      const result = await buildIndex({
        outDir,
        apiBase: "https://mock.registry/v0.1",
        previousDir: prevDir,
        openaiApiKey: "sk-test",
        openaiEndpoint: "https://mock.openai/v1/embeddings",
        bulkLimit: 2,
        baseDelayMs: 1,
        fetchImpl: mockFetch,
        log: () => {},
      });

      expect(page1Attempts).toBe(2);
      expect(page2Attempts).toBe(2);
      expect(result.pages).toBe(2);
      expect(result.skippedMalformed).toBe(2);
      expect(result.meta.serverCount).toBe(2);
      expect(result.meta.remoteCount).toBe(1);
      expect(result.meta.packageCount).toBe(1);
      expect(result.meta.bulkRemoved).toBe(3);
      expect(result.openaiReused).toBe(1);
      expect(result.openaiEmbedded).toBe(1);
      expect(openaiCalls).toBe(1);
      expect(openaiEmbeddedTexts).toHaveLength(1);
      expect(openaiEmbeddedTexts[0]).toContain("SQLite");

      const metaOnDisk = JSON.parse(
        await readFile(path.join(outDir, "meta.json"), "utf8"),
      ) as IndexMeta;
      expect(metaOnDisk.vectors["openai-256"]?.byteLength).toBe(2 * 256);
      expect(metaOnDisk.vectors["openai-256"]?.sha256).toHaveLength(64);

      const vecBytes = await readFile(
        path.join(outDir, "vectors-openai-256.i8.bin"),
      );
      const matrix = new Int8Array(
        vecBytes.buffer,
        vecBytes.byteOffset,
        vecBytes.byteLength,
      );
      // Notion is sorted #1 (higher quality) -> reused vector has index 0 = 127
      expect(matrix[0]).toBe(127);
      // SQLite is #2 -> newly embedded vector has index 1 = 127
      expect(matrix[256 + 1]).toBe(127);

      const html = await readFile(path.join(outDir, "index.html"), "utf8");
      expect(html).toContain("mcp-registry-index");
      expect(html).toContain("./browser.json");
      expect(html).toContain("./top.json");
      const topJson = JSON.parse(await readFile(path.join(outDir, "top.json"), "utf8")) as { n: string }[];
      expect(topJson.length).toBe(2);
    } finally {
      await rm(workDir, { recursive: true, force: true });
    }
  });
});
