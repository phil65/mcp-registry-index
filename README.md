# mcp-registry-index

Zero-runtime-dependency TypeScript client, Python drop-in client, and daily GitHub Pages index for the [official MCP Registry](https://registry.modelcontextprotocol.io).

The official MCP Registry lists servers alphabetically and matches names by substring only (`"github"` matches every `io.github.<user>/*` server) and includes bulk-generated wrapper farms. **mcp-registry-index** crawls the registry daily, removes bulk publishers (>50 entries per namespace) and bulk multi-tenant wrapper hosts (>150 entries pointing to the same remote host, while always preserving servers hosted on the publisher's own verified reverse-DNS domain), scores metadata quality, precomputes compact `int8` semantic embeddings, and serves a static CDN snapshot with `ETag` conditional caching.

- **Zero runtime dependencies** — root export works identically in browsers, Workers, Node.js (>=22), and Bun with zero `node:*` imports.
- **Remote + stdio coverage** — indexes both remote HTTP/SSE servers (`streamable-http`, `sse`) and local package servers (`npm`, `pypi`, `oci`, `nuget`, `mcpb`, …) with clean filters (`remoteOnly`, `stdioOnly`, `transport`, `packageType`).
- **Hybrid RRF search** — combines exact publisher/name/title boosts, statistical namespace-noise filtering (`io`, `github`, `com`), keyword search, optional `int8` cosine vector search (`RRF_K = 60`), and quality nudges.
- **Fast ETag refreshes** — conditional `If-None-Match` checks return `304 Not Modified` instantaneously when unchanged, with graceful offline fallback to cached snapshots.

## Installation

```bash
npm install mcp-registry-index
# or
bun add mcp-registry-index
```

## TypeScript / Browser / Workers

Keyword search + quality ranking (downloads `servers.json` only, no vectors or API keys required):

```ts
import {
  createRegistryIndex,
  getConnectableRemotes,
  getServerDisplayName,
} from "mcp-registry-index";

const registry = createRegistryIndex();

const { servers, nextOffset } = await registry.search("notion", {
  remoteOnly: true,
  limit: 20,
});

for (const server of servers) {
  console.log(getServerDisplayName(server), getConnectableRemotes(server));
}
```

### Node.js / Bun with Disk Cache & Hybrid Vector Search (e.g. Contexter)

Use `createFsCache` from `mcp-registry-index/node` for atomic `.tmp` + `rename` disk caching, and pass `embedQuery` to enable hybrid RRF semantic + keyword search:

```ts
import { createRegistryIndex } from "mcp-registry-index";
import { createFsCache } from "mcp-registry-index/node";

const registry = createRegistryIndex({
  vectorModel: "openai-256",
  cache: createFsCache("./data/mcp-registry"),
  embedQuery: async (query) => {
    const res = await fetch("https://api.openai.com/v1/embeddings", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${process.env.OPENAI_API_KEY}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        model: "text-embedding-3-small",
        dimensions: 256,
        input: query,
      }),
    });
    const json = (await res.json()) as { data: [{ embedding: number[] }] };
    return json.data[0].embedding;
  },
});

// Remote-only search for web clients
const remote = await registry.search("send emails and manage calendar", {
  remoteOnly: true,
});

// Local stdio / npm package search for desktop/CLI clients
const local = await registry.search("postgres", {
  stdioOnly: true,
  packageType: "npm",
});
```

## Python Drop-In Client (e.g. `agentpool`)

Copy [`python/mcp_registry_index.py`](python/mcp_registry_index.py) into your project (requires `numpy`, plus optional `model2vec` for local `potion-256` query embeddings — zero API keys):

```python
from mcp_registry_index import RegistryIndex

index = RegistryIndex()  # ETag-caches to ~/.cache/mcp-registry-index
hits = index.search("query sql database", remote_only=True, limit=10)
for entry in hits:
    print(entry["name"], entry["quality"], entry["remoteTypes"])
```

## Raw CDN Snapshot Format

Published daily at `https://phil65.github.io/mcp-registry-index/`:

| File | Description |
| --- | --- |
| `meta.json` | Build timestamp, counts (`serverCount`, `remoteCount`, `packageCount`, `bulkRemoved`), and available vector models with dimensions, byte length, and SHA-256. |
| `servers.json` | `{ version, builtAt, entries: IndexedServerEntry[] }` containing active latest servers (remote + packages) after bulk-publisher filtering. |
| `vectors-potion-256.i8.bin` | Row-major `int8` matrix (`N × 256` bytes) of L2-normalized `minishlab/potion-base-8M` embeddings (`round(clamp(v, -1, 1) * 127)`). |
| `vectors-openai-256.i8.bin` | Optional row-major `int8` matrix (`N × 256` bytes) of L2-normalized OpenAI `text-embedding-3-small` embeddings (`dimensions: 256`). |

### Quality Heuristic

| Signal | Score |
| --- | --- |
| Remote hosted on verified reverse-DNS namespace domain (excluding `io.github.*`) | `+2.0` |
| Icon present | `+0.5` |
| Source repository URL present | `+0.5` |
| Human-readable title present | `+0.5` |
| Remote hosted on free-tier throwaway host (`workers.dev`, `vercel.app`, `onrender.com`, …) | `-1.0` |

## Development

```bash
bun install
bun run fmt        # bun fmt
bun run test:all   # format check, lint, build, type check, tests, Node and npm pack smoke tests
```

To build a local snapshot in `site/`:

```bash
bun run build:index
uv run scripts/embed_potion.py --site-dir site
```

## License

[Apache-2.0](LICENSE)
