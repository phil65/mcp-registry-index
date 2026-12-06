import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import {
  createRegistryIndex,
  dotInt8WithFloat32,
  normalizeVector,
  quantizeNormalizedInt8,
  ServerSearchIndex,
  toIndexedEntry,
  withoutBulkPublishers,
} from "../dist/index.js";
import { createFsCache } from "../dist/node.js";

test("compiled dist/index.js exports work under native Node.js", () => {
  const entry = toIndexedEntry({
    server: {
      name: "com.linear/linear",
      title: "Linear",
      description: "Issue tracking for software teams",
      remotes: [{ type: "streamable-http", url: "https://mcp.linear.app/mcp" }],
    },
    _meta: {
      "io.modelcontextprotocol.registry/official": {
        status: "active",
        isLatest: true,
        updatedAt: "2026-06-01T00:00:00.000Z",
      },
    },
  });
  assert.ok(entry);
  assert.equal(entry.publisher, "linear");
  assert.equal(withoutBulkPublishers([entry]).length, 1);

  const unit = normalizeVector([3, 4, 0, 0]);
  const q = quantizeNormalizedInt8(unit);
  assert.ok(dotInt8WithFloat32(q, 0, unit) > 0.99);

  const idx = new ServerSearchIndex([entry], q, 4);
  const res = idx.search({ query: "linear", queryVector: unit });
  assert.equal(res.servers[0]?.name, "com.linear/linear");
});

test("compiled dist/node.js createFsCache works atomically with createRegistryIndex", async () => {
  const dir = mkdtempSync(join(tmpdir(), "mcp-reg-node-smoke-"));
  try {
    const cache = createFsCache(dir);
    await cache.setText("hello.txt", "world");
    assert.equal(await cache.getText("hello.txt"), "world");
    const bytes = new Uint8Array([1, 2, 3, 4]);
    await cache.setBytes("vec.bin", bytes);
    assert.deepEqual([...(await cache.getBytes("vec.bin"))], [1, 2, 3, 4]);

    const entry = toIndexedEntry({
      server: {
        name: "com.notion/mcp",
        title: "Notion",
        description: "Docs",
        remotes: [{ type: "streamable-http", url: "https://mcp.notion.com" }],
      },
    });
    assert.ok(entry);

    const mockFetch = async (url) => {
      const s = String(url);
      if (s.endsWith("/meta.json")) {
        return new Response(
          JSON.stringify({
            version: 1,
            builtAt: "2026-06-01T00:00:00.000Z",
            serverCount: 1,
            remoteCount: 1,
            packageCount: 0,
            bulkRemoved: 0,
            serversFile: "servers.json",
            vectors: {},
          }),
          { status: 200, headers: { ETag: '"smoke-1"' } },
        );
      }
      return new Response(
        JSON.stringify({
          version: 1,
          builtAt: "2026-06-01T00:00:00.000Z",
          entries: [entry],
        }),
        { status: 200 },
      );
    };

    const client = createRegistryIndex({
      baseUrl: "https://example.invalid",
      cache,
      fetch: mockFetch,
    });
    const res = await client.search("notion");
    assert.equal(res.entries[0]?.name, "com.notion/mcp");
    assert.equal(client.status().etag, '"smoke-1"');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
