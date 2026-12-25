import { describe, expect, test } from "bun:test";
import { createRegistryIndex, type CacheAdapter, type IndexedServerEntry } from "../src/index.js";

function makeEntry(name: string): IndexedServerEntry {
  const [namespace, shortName] = name.split("/") as [string, string];
  return {
    name,
    title: null,
    description: "",
    shortName,
    publisher: namespace.split(".").pop() ?? namespace,
    namespace,
    quality: 0,
    updatedAt: "2026-06-01T00:00:00.000Z",
    hasRemote: false,
    hasPackages: true,
    remoteTypes: [],
    packageTypes: ["npm"],
    server: { name, packages: [{ registryType: "npm", identifier: name, transport: { type: "stdio" } }] },
  };
}

function makeSnapshot(builtAt: string, names: string[], withVectors = false) {
  return {
    "meta.json": JSON.stringify({
      version: 1,
      builtAt,
      serverCount: names.length,
      remoteCount: 0,
      packageCount: names.length,
      bulkRemoved: 0,
      serversFile: "servers.json",
      vectors: withVectors
        ? {
            "openai-256": {
              file: "v.bin",
              dimensions: 2,
              dtype: "int8",
              modelId: "text-embedding-3-small",
              byteLength: names.length * 2,
            },
          }
        : {},
    }),
    "servers.json": JSON.stringify({
      version: 1,
      builtAt,
      entries: names.map(makeEntry),
    }),
  };
}

function makeMemoryCache(
  initial: Record<string, string | Uint8Array> = {},
  delayMs = 0,
): CacheAdapter & {
  store: Map<string, string | Uint8Array>;
} {
  const store = new Map<string, string | Uint8Array>(Object.entries(initial));
  const wait = () => (delayMs > 0 ? new Promise<void>((r) => setTimeout(r, delayMs)) : Promise.resolve());
  return {
    store,
    async getText(key) {
      await wait();
      const v = store.get(key);
      return typeof v === "string" ? v : null;
    },
    async setText(key, value) {
      store.set(key, value);
    },
    async getBytes(key) {
      await wait();
      const v = store.get(key);
      return v instanceof Uint8Array ? v : null;
    },
    async setBytes(key, value) {
      store.set(key, value);
    },
  };
}

describe("issue #3: concurrent calls at startup share cache hydration", () => {
  test("two concurrent searches offline both succeed from disk cache", async () => {
    const cache = makeMemoryCache(
      {
        ...makeSnapshot("2026-06-01T00:00:00.000Z", ["a.b/x"]),
        "meta.etag": '"OLD"',
        "meta.checkedAt": String(Date.now()),
      },
      15,
    );
    let fetchCalls = 0;
    const client = createRegistryIndex({
      cache,
      fetch: async () => {
        fetchCalls++;
        throw new TypeError("fetch failed");
      },
    });

    const [r1, r2] = await Promise.all([client.search("x"), client.search("x")]);
    expect(r1.entries.map((e) => e.name)).toEqual(["a.b/x"]);
    expect(r2.entries.map((e) => e.name)).toEqual(["a.b/x"]);
    expect(fetchCalls).toBe(0);
  });

  test("concurrent startup calls with stale cache send ETag and do not revert to old snapshot", async () => {
    const cache = makeMemoryCache(
      {
        ...makeSnapshot("2026-06-01T00:00:00.000Z", ["a.b/x"]),
        "meta.etag": '"OLD"',
        "meta.checkedAt": "0",
      },
      15,
    );
    const newer = makeSnapshot("2026-06-02T00:00:00.000Z", ["a.b/x", "a.b/y"]);
    const seenIfNoneMatch: (string | undefined)[] = [];

    const client = createRegistryIndex({
      cache,
      fetch: async (u, init) => {
        const file = String(u).split("/").pop()!;
        if (file === "meta.json") {
          seenIfNoneMatch.push((init?.headers as Record<string, string> | undefined)?.["If-None-Match"]);
        }
        return new Response(newer[file as keyof typeof newer], { headers: { etag: '"NEW"' } });
      },
    });

    await Promise.all([client.search("x"), client.search("x")]);
    expect(seenIfNoneMatch).toEqual(['"OLD"']);
    expect(client.status().builtAt).toBe("2026-06-02T00:00:00.000Z");
    expect(client.status().etag).toBe('"NEW"');
  });
});

describe("issue #4: ordered cache writes and builtAt/version validation", () => {
  test("failed servers.json write does not persist new meta.json or ETag", async () => {
    const oldSnap = makeSnapshot("OLD", ["a.b/one", "a.b/gone"], true);
    const newSnap = makeSnapshot("NEW", ["a.b/added", "a.b/one"], true);
    const store = new Map<string, string | Uint8Array>([
      ["meta.json", oldSnap["meta.json"]],
      ["servers.json", oldSnap["servers.json"]],
      ["meta.etag", '"OLD"'],
      ["meta.checkedAt", "0"],
    ]);

    let failServersWrite = true;
    const cache: CacheAdapter = {
      getText: async (k) => {
        const v = store.get(k);
        return typeof v === "string" ? v : null;
      },
      setText: async (k, v) => {
        if (failServersWrite && k === "servers.json") throw new Error("ENOSPC");
        store.set(k, v);
      },
      getBytes: async (k) => {
        const v = store.get(k);
        return v instanceof Uint8Array ? v : null;
      },
      setBytes: async (k, v) => {
        store.set(k, v);
      },
    };

    const newVec = new Uint8Array(new Int8Array([-127, 0, 127, 0]).buffer);
    const requests: string[] = [];
    const fetchImpl = async (u: string | URL | Request, init?: RequestInit) => {
      const f = String(u).split("/").pop()!;
      const inm = (init?.headers as Record<string, string> | undefined)?.["If-None-Match"];
      if (f === "meta.json" && inm === '"NEW"') {
        requests.push("meta.json 304");
        return new Response(null, { status: 304 });
      }
      requests.push(f);
      const body = f === "meta.json" ? newSnap["meta.json"] : f === "servers.json" ? newSnap["servers.json"] : newVec;
      return new Response(body, { headers: { etag: '"NEW"' } });
    };

    const opts = {
      embedQuery: async () => [1, 0],
      cache,
      fetch: fetchImpl,
    };

    await createRegistryIndex(opts).refresh();
    requests.length = 0;
    failServersWrite = false;

    // Second process should NOT get 304 for OLD servers.json; it should fetch NEW cleanly
    const client2 = createRegistryIndex(opts);
    await client2.refresh();
    expect(requests).toContain("servers.json");
    expect(await client2.getByName("a.b/added")).toBeDefined();
    expect(await client2.getByName("a.b/gone")).toBeUndefined();
    expect((await client2.search("zzz")).entries[0]?.name).toBe("a.b/one");
  });

  test("rejects mismatched builtAt between meta.json and servers.json and unknown index versions", async () => {
    const snapA = makeSnapshot("A", ["a.b/one"]);
    const snapB = makeSnapshot("B", ["a.b/two"]);

    // Corrupted cache with mismatched builtAt should be ignored and re-fetched without ETag
    const cache = makeMemoryCache({
      "meta.json": snapB["meta.json"],
      "servers.json": snapA["servers.json"],
      "meta.etag": '"B"',
      "meta.checkedAt": String(Date.now()),
    });
    let sentEtag: string | undefined;
    const client = createRegistryIndex({
      cache,
      fetch: async (u, init) => {
        const f = String(u).split("/").pop()!;
        if (f === "meta.json") {
          sentEtag = (init?.headers as Record<string, string> | undefined)?.["If-None-Match"];
        }
        return new Response(snapB[f as keyof typeof snapB], { headers: { etag: '"B"' } });
      },
    });
    const entry = await client.getByName("a.b/two");
    expect(entry?.name).toBe("a.b/two");
    expect(sentEtag).toBeUndefined();

    // Unknown schema version is rejected on download
    const futureClient = createRegistryIndex({
      fetch: async (u) => {
        const f = String(u).split("/").pop()!;
        if (f === "meta.json") {
          return new Response(
            JSON.stringify({ version: 99, builtAt: "X", serverCount: 1, serversFile: "servers.json", vectors: {} }),
          );
        }
        return new Response(JSON.stringify({ version: 99, builtAt: "X", entries: [makeEntry("a.b/one")] }));
      },
    });
    await expect(futureClient.load()).rejects.toThrow(/version/i);
  });
});

describe("issue #11: enabling embedQuery fetches vectors even with a fresh keyword-only cache", () => {
  test("fetches missing vectors on search when cache is fresh but keyword-only", async () => {
    const snap = makeSnapshot("A", ["a.b/one"], true);
    const files: Record<string, string | Uint8Array<ArrayBuffer>> = {
      ...snap,
      "v.bin": new Uint8Array([127, 0]),
    };
    const cache = makeMemoryCache();
    const requests: string[] = [];
    const fetchImpl = async (u: string | URL | Request) => {
      const f = String(u).split("/").pop()!;
      requests.push(f);
      return new Response(files[f], { headers: { etag: '"A"' } });
    };

    // First run without embedQuery populates keyword-only cache
    await createRegistryIndex({ cache, fetch: fetchImpl }).load();
    requests.length = 0;

    // Second run enables embedQuery while cache is still fresh
    let embedCalls = 0;
    const client = createRegistryIndex({
      cache,
      fetch: fetchImpl,
      embedQuery: async () => {
        embedCalls++;
        return [1, 0];
      },
    });
    const res = await client.search("zzz");
    expect(res.total).toBe(1);
    expect(embedCalls).toBe(1);
    expect(client.status().hasVectors).toBe(true);
    expect(requests).toContain("v.bin");
  });

  test("keeps keyword index and backs off when fetching missing vectors fails", async () => {
    const cache = makeMemoryCache({
      ...makeSnapshot("A", ["a.b/one"], true),
      "meta.checkedAt": String(Date.now()),
    });
    let attempts = 0;
    const client = createRegistryIndex({
      cache,
      embedQuery: async () => [1, 0],
      fetch: async () => {
        attempts++;
        throw new TypeError("offline");
      },
    });
    expect((await client.search("one")).entries[0]?.name).toBe("a.b/one");
    expect((await client.search("one")).entries[0]?.name).toBe("a.b/one");
    expect(attempts).toBe(1);
    expect(client.status().hasVectors).toBe(false);
  });
});

describe("issue #12: stale cache refresh applies backoff and fetch timeout", () => {
  test("backs off after failed refresh so subsequent searches do not hammer the network", async () => {
    const cache = makeMemoryCache({
      ...makeSnapshot("A", ["a.b/one"]),
      "meta.checkedAt": String(Date.now() - 25 * 3600_000),
    });
    let attempts = 0;
    const client = createRegistryIndex({
      cache,
      fetch: async () => {
        attempts++;
        throw new TypeError("fetch failed");
      },
    });

    for (let i = 0; i < 5; i++) {
      const res = await client.search("one");
      expect(res.entries[0]?.name).toBe("a.b/one");
    }
    expect(attempts).toBe(1);
  });

  test("passes an AbortSignal timeout to fetch and falls back to stale cache when request hangs", async () => {
    const cache = makeMemoryCache({
      ...makeSnapshot("A", ["a.b/one"]),
      "meta.checkedAt": String(Date.now() - 25 * 3600_000),
    });
    let receivedSignal: AbortSignal | null | undefined;
    const client = createRegistryIndex({
      cache,
      fetchTimeoutMs: 50,
      fetch: (_u, init) => {
        receivedSignal = init?.signal;
        return new Promise((_resolve, reject) => {
          init?.signal?.addEventListener("abort", () => reject(init.signal?.reason ?? new Error("aborted")));
        });
      },
    });

    const res = await client.search("one");
    expect(receivedSignal).toBeDefined();
    expect(res.entries[0]?.name).toBe("a.b/one");
  });

  test("a slow but steady download is not cut off by the timeout", async () => {
    const files = { "meta.json": JSON.stringify({ version: 1, builtAt: "A", serverCount: 0, vectors: {} }) };
    const slow = JSON.stringify({ version: 1, builtAt: "A", entries: [] });
    const client = createRegistryIndex({
      fetchTimeoutMs: 100,
      fetch: async (input, init) => {
        if (String(input).endsWith("meta.json")) return new Response(files["meta.json"]);
        let at = 0;
        const body = new ReadableStream<Uint8Array>({
          start(controller) {
            init?.signal?.addEventListener("abort", () => controller.error(init.signal!.reason));
          },
          async pull(controller) {
            await Bun.sleep(30);
            if (at >= slow.length) return controller.close();
            controller.enqueue(new TextEncoder().encode(slow.slice(at, (at += 6))));
          },
        });
        return new Response(body);
      },
    });
    const status = await client.refresh();
    expect(status.builtAt).toBe("A");
  });

  test("a download that stops halfway is given up", async () => {
    const client = createRegistryIndex({
      fetchTimeoutMs: 50,
      fetch: async (input, init) => {
        if (String(input).endsWith("meta.json")) {
          return new Response(JSON.stringify({ version: 1, builtAt: "A", serverCount: 0, vectors: {} }));
        }
        return new Response(
          new ReadableStream<Uint8Array>({
            start(controller) {
              controller.enqueue(new TextEncoder().encode('{"version":1'));
              init?.signal?.addEventListener("abort", () => controller.error(init.signal!.reason));
            },
          }),
        );
      },
    });
    await expect(client.refresh()).rejects.toThrow("No data from");
  });
});
