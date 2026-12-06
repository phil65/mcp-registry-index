import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import {
  DEFAULT_BULK_PUBLISHER_LIMIT,
  normalizeVector,
  quantizeNormalizedInt8,
  toIndexedEntry,
  withoutBulkPublishers,
  type FetchLike,
  type IndexedServerEntry,
  type IndexMeta,
  type RegistryServerEntry,
  type ServersFile,
  type VectorModelInfo,
} from "../src/index.js";

export const MCP_REGISTRY_API_BASE =
  "https://registry.modelcontextprotocol.io/v0.1";
export const INDEX_VERSION = 1;
export const PAGE_SIZE = 100;
export const OPENAI_EMBED_MODEL = "text-embedding-3-small";
export const OPENAI_DIMENSIONS = 256;
export const OPENAI_EMBED_BATCH = 512;
export const DEFAULT_MAX_RETRIES = 5;

const sleep = (ms: number) =>
  new Promise<void>((resolve) => setTimeout(resolve, ms));

function isRetryableStatus(status: number): boolean {
  return status === 429 || status >= 500;
}

function isValidRawEntry(raw: unknown): raw is RegistryServerEntry {
  if (!raw || typeof raw !== "object") return false;
  const record = raw as Record<string, unknown>;
  const server = record["server"];
  if (!server || typeof server !== "object") return false;
  const serverRecord = server as Record<string, unknown>;
  return (
    typeof serverRecord["name"] === "string" &&
    serverRecord["name"].trim().length > 0
  );
}

async function fetchWithRetry(
  url: string,
  init: RequestInit,
  options: {
    fetchImpl: FetchLike;
    maxAttempts?: number;
    baseDelayMs?: number;
    log?: (msg: string) => void;
  },
): Promise<Response> {
  const maxAttempts = options.maxAttempts ?? DEFAULT_MAX_RETRIES;
  const baseDelayMs = options.baseDelayMs ?? 1000;
  let lastError: unknown;

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      const response = await options.fetchImpl(url, init);
      if (response.ok || !isRetryableStatus(response.status)) {
        return response;
      }
      lastError = new Error(
        `HTTP ${response.status} ${response.statusText} for ${url}`,
      );
      if (attempt < maxAttempts) {
        const delay = baseDelayMs * 2 ** (attempt - 1);
        options.log?.(
          `Retry ${attempt}/${maxAttempts} after HTTP ${response.status} (${delay}ms)`,
        );
        await sleep(delay);
      }
    } catch (error) {
      lastError = error;
      if (attempt < maxAttempts) {
        const delay = baseDelayMs * 2 ** (attempt - 1);
        options.log?.(
          `Retry ${attempt}/${maxAttempts} after network error (${delay}ms)`,
        );
        await sleep(delay);
      }
    }
  }

  throw lastError instanceof Error
    ? lastError
    : new Error(`Request failed after ${maxAttempts} attempts: ${url}`);
}

export interface RegistryPageResult {
  entries: RegistryServerEntry[];
  skipped: number;
  nextCursor?: string;
}

/** Fetch a single paginated page from the official MCP Registry API with retries. */
export async function fetchRegistryPage(options: {
  cursor?: string;
  apiBase?: string;
  pageSize?: number;
  fetchImpl?: FetchLike;
  maxAttempts?: number;
  baseDelayMs?: number;
  log?: (msg: string) => void;
}): Promise<RegistryPageResult> {
  const apiBase = (options.apiBase ?? MCP_REGISTRY_API_BASE).replace(
    /\/+$/,
    "",
  );
  const query = new URLSearchParams({
    version: "latest",
    limit: String(options.pageSize ?? PAGE_SIZE),
  });
  if (options.cursor) query.set("cursor", options.cursor);

  const response = await fetchWithRetry(
    `${apiBase}/servers?${query.toString()}`,
    { headers: { Accept: "application/json" } },
    {
      fetchImpl: options.fetchImpl ?? fetch,
      maxAttempts: options.maxAttempts,
      baseDelayMs: options.baseDelayMs,
      log: options.log,
    },
  );

  if (!response.ok) {
    throw new Error(
      `MCP Registry request failed: ${response.status} ${response.statusText}`,
    );
  }

  const body = (await response.json()) as {
    servers?: unknown[];
    metadata?: { nextCursor?: string };
  };
  const rawList = Array.isArray(body.servers) ? body.servers : [];
  const entries: RegistryServerEntry[] = [];
  let skipped = 0;
  for (const raw of rawList) {
    if (isValidRawEntry(raw)) {
      entries.push(raw);
    } else {
      skipped++;
    }
  }

  const nextCursor =
    typeof body.metadata?.nextCursor === "string" &&
    body.metadata.nextCursor.length > 0
      ? body.metadata.nextCursor
      : undefined;

  return { entries, skipped, nextCursor };
}

export interface CrawlResult {
  pages: number;
  rawCount: number;
  skippedMalformed: number;
  entries: IndexedServerEntry[];
  bulkRemoved: number;
}

/** Crawl the full official MCP Registry, normalize entries, deduplicate, and remove bulk publishers. */
export async function crawlRegistry(options: {
  apiBase?: string;
  pageSize?: number;
  bulkLimit?: number;
  fetchImpl?: FetchLike;
  maxAttempts?: number;
  baseDelayMs?: number;
  log?: (msg: string) => void;
} = {}): Promise<CrawlResult> {
  let pages = 0;
  let rawCount = 0;
  let skippedMalformed = 0;
  let cursor: string | undefined;
  const seenCursors = new Set<string>();
  const byName = new Map<string, IndexedServerEntry>();

  do {
    if (cursor) {
      if (seenCursors.has(cursor)) break;
      seenCursors.add(cursor);
    }
    const page = await fetchRegistryPage({
      cursor,
      apiBase: options.apiBase,
      pageSize: options.pageSize,
      fetchImpl: options.fetchImpl,
      maxAttempts: options.maxAttempts,
      baseDelayMs: options.baseDelayMs,
      log: options.log,
    });
    pages++;
    rawCount += page.entries.length;
    skippedMalformed += page.skipped;

    for (const raw of page.entries) {
      const indexed = toIndexedEntry(raw);
      if (!indexed) continue;
      const existing = byName.get(indexed.name);
      if (!existing || indexed.updatedAt >= existing.updatedAt) {
        byName.set(indexed.name, indexed);
      }
    }

    if (pages % 50 === 0) {
      options.log?.(`Crawled ${pages} pages (${byName.size} indexed servers)`);
    }
    cursor = page.nextCursor;
  } while (cursor);

  const candidates = [...byName.values()];
  const entries = withoutBulkPublishers(
    candidates,
    options.bulkLimit ?? DEFAULT_BULK_PUBLISHER_LIMIT,
  );
  entries.sort(
    (a, b) =>
      b.quality - a.quality ||
      b.updatedAt.localeCompare(a.updatedAt) ||
      a.name.localeCompare(b.name),
  );

  return {
    pages,
    rawCount,
    skippedMalformed,
    entries,
    bulkRemoved: candidates.length - entries.length,
  };
}

/** Load previous int8 OpenAI vectors keyed by `name + "\n" + embedText` for incremental reuse. */
export async function loadPreviousVectors(options: {
  previousDir?: string;
  previousUrl?: string;
  vectorFile?: string;
  dimensions?: number;
  fetchImpl?: FetchLike;
  log?: (msg: string) => void;
}): Promise<Map<string, Int8Array>> {
  const reusable = new Map<string, Int8Array>();
  const vectorFile = options.vectorFile ?? "vectors-openai-256.i8.bin";
  const dims = options.dimensions ?? OPENAI_DIMENSIONS;

  let serversJson: ServersFile | null = null;
  let vectorBytes: Uint8Array | null = null;

  if (options.previousDir) {
    try {
      const [sRaw, vBuf] = await Promise.all([
        readFile(path.join(options.previousDir, "servers.json"), "utf8"),
        readFile(path.join(options.previousDir, vectorFile)),
      ]);
      serversJson = JSON.parse(sRaw) as ServersFile;
      vectorBytes = new Uint8Array(
        vBuf.buffer.slice(vBuf.byteOffset, vBuf.byteOffset + vBuf.byteLength),
      );
    } catch {
      // No previous local snapshot available.
    }
  }

  if (!serversJson && options.previousUrl) {
    const base = options.previousUrl.replace(/\/+$/, "");
    const fetchImpl = options.fetchImpl ?? fetch;
    try {
      const [sRes, vRes] = await Promise.all([
        fetchImpl(`${base}/servers.json`, {
          headers: { Accept: "application/json" },
        }),
        fetchImpl(`${base}/${vectorFile}`),
      ]);
      if (sRes.ok && vRes.ok) {
        serversJson = (await sRes.json()) as ServersFile;
        vectorBytes = new Uint8Array(await vRes.arrayBuffer());
      }
    } catch (error) {
      options.log?.(
        `Previous snapshot unavailable at ${base}: ${String(error)}`,
      );
    }
  }

  if (!serversJson || !vectorBytes || !Array.isArray(serversJson.entries)) {
    return reusable;
  }
  if (vectorBytes.byteLength !== serversJson.entries.length * dims) {
    return reusable;
  }

  const matrix = new Int8Array(
    vectorBytes.buffer,
    vectorBytes.byteOffset,
    vectorBytes.byteLength,
  );
  for (let i = 0; i < serversJson.entries.length; i++) {
    const entry = serversJson.entries[i]!;
    reusable.set(
      `${entry.name}\n${entry.embedText}`,
      matrix.slice(i * dims, (i + 1) * dims),
    );
  }
  return reusable;
}

/** Call OpenAI's embeddings REST endpoint directly with zero extra dependencies. */
export async function embedOpenAIBatch(options: {
  texts: readonly string[];
  apiKey: string;
  model?: string;
  dimensions?: number;
  endpoint?: string;
  fetchImpl?: FetchLike;
  maxAttempts?: number;
  baseDelayMs?: number;
  log?: (msg: string) => void;
}): Promise<Int8Array[]> {
  const endpoint = options.endpoint ?? "https://api.openai.com/v1/embeddings";
  const model = options.model ?? OPENAI_EMBED_MODEL;
  const dimensions = options.dimensions ?? OPENAI_DIMENSIONS;

  const response = await fetchWithRetry(
    endpoint,
    {
      method: "POST",
      headers: {
        Authorization: `Bearer ${options.apiKey}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        model,
        dimensions,
        input: options.texts,
      }),
    },
    {
      fetchImpl: options.fetchImpl ?? fetch,
      maxAttempts: options.maxAttempts,
      baseDelayMs: options.baseDelayMs,
      log: options.log,
    },
  );

  if (!response.ok) {
    const detail = await response.text().catch(() => "");
    throw new Error(
      `OpenAI embeddings request failed: ${response.status} ${response.statusText} ${detail}`.trim(),
    );
  }

  const body = (await response.json()) as {
    data?: { index: number; embedding: number[] }[];
  };
  const items = Array.isArray(body.data) ? [...body.data] : [];
  if (items.length !== options.texts.length) {
    throw new Error(
      `OpenAI embeddings count mismatch: expected ${options.texts.length}, got ${items.length}`,
    );
  }
  items.sort((a, b) => a.index - b.index);
  return items.map((item) =>
    quantizeNormalizedInt8(normalizeVector(item.embedding)),
  );
}

function sha256Hex(bytes: Uint8Array): string {
  return createHash("sha256").update(bytes).digest("hex");
}

/** Render a minimal static status & documentation page for GitHub Pages (`site/index.html`). */
export function renderStatusHtml(meta: IndexMeta): string {
  const vectorRows = Object.entries(meta.vectors)
    .map(
      ([name, info]) =>
        `<tr><td><code>${name}</code></td><td><a href="./${info.file}">${info.file}</a></td><td>${info.modelId}</td><td>${info.dimensions}d int8</td><td>${(info.byteLength / 1024).toFixed(1)} KB</td></tr>`,
    )
    .join("\n          ");

  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>mcp-registry-index — Daily MCP Registry Snapshot</title>
  <style>
    :root { color-scheme: light dark; font-family: system-ui, -apple-system, sans-serif; }
    body { max-width: 780px; margin: 2.5rem auto; padding: 0 1.25rem; line-height: 1.55; }
    code, pre { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
    pre { padding: 0.9rem 1rem; border-radius: 8px; overflow-x: auto; background: rgba(127,127,127,0.12); }
    table { width: 100%; border-collapse: collapse; margin: 1rem 0; }
    th, td { text-align: left; padding: 0.5rem 0.6rem; border-bottom: 1px solid rgba(127,127,127,0.25); }
    .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 0.75rem; margin: 1.25rem 0; }
    .card { padding: 0.85rem 1rem; border-radius: 8px; border: 1px solid rgba(127,127,127,0.25); }
    .card strong { display: block; font-size: 1.45rem; }
  </style>
</head>
<body>
  <h1>mcp-registry-index</h1>
  <p>Daily filtered snapshot &amp; precomputed int8 semantic vectors for the <a href="https://registry.modelcontextprotocol.io">official MCP Registry</a>.</p>
  <div class="stats">
    <div class="card"><span>Servers</span><strong>${meta.serverCount.toLocaleString("en-US")}</strong></div>
    <div class="card"><span>Remote (HTTP/SSE)</span><strong>${meta.remoteCount.toLocaleString("en-US")}</strong></div>
    <div class="card"><span>Packages (stdio)</span><strong>${meta.packageCount.toLocaleString("en-US")}</strong></div>
    <div class="card"><span>Bulk Filtered</span><strong>${meta.bulkRemoved.toLocaleString("en-US")}</strong></div>
  </div>
  <p>Last built: <code>${meta.builtAt}</code></p>
  <h2>Files</h2>
  <ul>
    <li><a href="./meta.json"><code>meta.json</code></a> — Manifest &amp; vector metadata</li>
    <li><a href="./${meta.serversFile}"><code>${meta.serversFile}</code></a> — Filtered server entries (remote + packages)</li>
  </ul>
  ${
    vectorRows
      ? `<table>
    <thead><tr><th>Key</th><th>File</th><th>Model</th><th>Format</th><th>Size</th></tr></thead>
    <tbody>
          ${vectorRows}
    </tbody>
  </table>`
      : "<p><em>No vector files published in this snapshot.</em></p>"
  }
  <h2>Quickstart (TypeScript)</h2>
  <pre><code>import { createRegistryIndex } from "mcp-registry-index";

const registry = createRegistryIndex();
const { servers } = await registry.search("notion", { remoteOnly: true });</code></pre>
  <p>Source &amp; docs: <a href="https://github.com/phil65/mcp-registry-index">github.com/phil65/mcp-registry-index</a></p>
</body>
</html>
`;
}

export interface BuildIndexOptions {
  outDir: string;
  apiBase?: string;
  previousDir?: string;
  previousUrl?: string;
  openaiApiKey?: string;
  openaiEndpoint?: string;
  openaiBatchSize?: number;
  bulkLimit?: number;
  pageSize?: number;
  fetchImpl?: FetchLike;
  maxAttempts?: number;
  baseDelayMs?: number;
  log?: (msg: string) => void;
}

export interface BuildIndexResult {
  meta: IndexMeta;
  pages: number;
  skippedMalformed: number;
  openaiReused: number;
  openaiEmbedded: number;
}

/** Build `site/servers.json`, `site/meta.json`, optional OpenAI vectors, and `site/index.html`. */
export async function buildIndex(
  options: BuildIndexOptions,
): Promise<BuildIndexResult> {
  const log = options.log ?? ((msg: string) => console.log(msg));
  const crawl = await crawlRegistry({
    apiBase: options.apiBase,
    pageSize: options.pageSize,
    bulkLimit: options.bulkLimit,
    fetchImpl: options.fetchImpl,
    maxAttempts: options.maxAttempts,
    baseDelayMs: options.baseDelayMs,
    log,
  });

  log(
    `Crawled ${crawl.pages} pages: ${crawl.entries.length} servers (${crawl.bulkRemoved} bulk-publisher entries removed, ${crawl.skippedMalformed} malformed skipped)`,
  );

  const builtAt = new Date().toISOString();
  const vectorsMeta: Partial<Record<"openai-256" | "potion-256", VectorModelInfo>> =
    {};

  let openaiReused = 0;
  let openaiEmbedded = 0;

  await mkdir(options.outDir, { recursive: true });

  const apiKey = options.openaiApiKey?.trim();
  if (apiKey && crawl.entries.length > 0) {
    const vectorFile = "vectors-openai-256.i8.bin";
    const reusable = await loadPreviousVectors({
      previousDir: options.previousDir,
      previousUrl: options.previousUrl,
      vectorFile,
      dimensions: OPENAI_DIMENSIONS,
      fetchImpl: options.fetchImpl,
      log,
    });

    const matrix = new Int8Array(crawl.entries.length * OPENAI_DIMENSIONS);
    const pending: number[] = [];

    for (let i = 0; i < crawl.entries.length; i++) {
      const entry = crawl.entries[i]!;
      const prev = reusable.get(`${entry.name}\n${entry.embedText}`);
      if (prev) {
        matrix.set(prev, i * OPENAI_DIMENSIONS);
        openaiReused++;
      } else {
        pending.push(i);
      }
    }

    const batchSize = options.openaiBatchSize ?? OPENAI_EMBED_BATCH;
    for (let start = 0; start < pending.length; start += batchSize) {
      const batch = pending.slice(start, start + batchSize);
      const texts = batch.map(
        (idx) => crawl.entries[idx]!.embedText || crawl.entries[idx]!.name,
      );
      const quantized = await embedOpenAIBatch({
        texts,
        apiKey,
        endpoint: options.openaiEndpoint,
        fetchImpl: options.fetchImpl,
        maxAttempts: options.maxAttempts,
        baseDelayMs: options.baseDelayMs,
        log,
      });
      for (let k = 0; k < batch.length; k++) {
        matrix.set(quantized[k]!, batch[k]! * OPENAI_DIMENSIONS);
      }
      openaiEmbedded += batch.length;
    }

    const bytes = new Uint8Array(
      matrix.buffer,
      matrix.byteOffset,
      matrix.byteLength,
    );
    await writeFile(path.join(options.outDir, vectorFile), bytes);
    vectorsMeta["openai-256"] = {
      file: vectorFile,
      dimensions: OPENAI_DIMENSIONS,
      dtype: "int8",
      modelId: OPENAI_EMBED_MODEL,
      byteLength: bytes.byteLength,
      sha256: sha256Hex(bytes),
    };
    log(
      `OpenAI vectors: ${openaiReused} reused, ${openaiEmbedded} newly embedded`,
    );
  }

  const serversPayload: ServersFile = {
    version: INDEX_VERSION,
    builtAt,
    entries: crawl.entries,
  };

  const remoteCount = crawl.entries.filter((e) => e.hasRemote).length;
  const packageCount = crawl.entries.filter((e) => e.hasPackages).length;

  const meta: IndexMeta = {
    version: INDEX_VERSION,
    builtAt,
    serverCount: crawl.entries.length,
    remoteCount,
    packageCount,
    bulkRemoved: crawl.bulkRemoved,
    serversFile: "servers.json",
    vectors: vectorsMeta,
  };

  await Promise.all([
    writeFile(
      path.join(options.outDir, "servers.json"),
      JSON.stringify(serversPayload),
      "utf8",
    ),
    writeFile(
      path.join(options.outDir, "meta.json"),
      JSON.stringify(meta, null, 2) + "\n",
      "utf8",
    ),
    writeFile(
      path.join(options.outDir, "index.html"),
      renderStatusHtml(meta),
      "utf8",
    ),
    writeFile(path.join(options.outDir, ".nojekyll"), "", "utf8"),
  ]);

  return {
    meta,
    pages: crawl.pages,
    skippedMalformed: crawl.skippedMalformed,
    openaiReused,
    openaiEmbedded,
  };
}

function parseCliArgs(argv: string[]): {
  outDir: string;
  previousDir?: string;
  previousUrl?: string;
} {
  let outDir = "site";
  let previousDir: string | undefined;
  let previousUrl: string | undefined;

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--out-dir" && argv[i + 1]) {
      outDir = argv[++i]!;
    } else if (arg === "--previous-dir" && argv[i + 1]) {
      previousDir = argv[++i]!;
    } else if (arg === "--previous-url" && argv[i + 1]) {
      previousUrl = argv[++i]!;
    }
  }
  return { outDir, previousDir, previousUrl };
}

const isMain =
  typeof process !== "undefined" &&
  process.argv[1] &&
  import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href;

if (isMain) {
  const args = parseCliArgs(process.argv.slice(2));
  buildIndex({
    outDir: args.outDir,
    previousDir: args.previousDir,
    previousUrl: args.previousUrl,
    openaiApiKey: process.env["OPENAI_API_KEY"],
  }).catch((error) => {
    console.error(error);
    process.exit(1);
  });
}
