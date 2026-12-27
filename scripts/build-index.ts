import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import {
  DEFAULT_BULK_HOST_LIMIT,
  DEFAULT_BULK_PUBLISHER_LIMIT,
  getConnectableRemotes,
  getEmbedText,
  getRemoteHeaderTemplate,
  getServerIcon,
  isOwnHosted,
  normalizeVector,
  quantizeNormalizedInt8,
  remoteRequiredHeaders,
  toIndexedEntry,
  withoutBulkPublishers,
  withoutBulkRemoteHosts,
  type FetchLike,
  type IndexedServerEntry,
  type IndexMeta,
  type RegistryInputVariable,
  type RegistryPackage,
  type RegistryServerEntry,
  type ServersFile,
  type VectorModelInfo,
} from "../src/index.js";
import { hasStdioPackage } from "../src/search.js";

export const MCP_REGISTRY_API_BASE = "https://registry.modelcontextprotocol.io/v0.1";
export const INDEX_VERSION = 1;
export const PAGE_SIZE = 100;
export const OPENAI_EMBED_MODEL = "text-embedding-3-small";
export const OPENAI_DIMENSIONS = 256;
export const OPENAI_EMBED_BATCH = 512;
export const DEFAULT_MAX_RETRIES = 5;

const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

function isRetryableStatus(status: number): boolean {
  return status === 429 || status >= 500;
}

function isValidRawEntry(raw: unknown): raw is RegistryServerEntry {
  if (!raw || typeof raw !== "object") return false;
  const record = raw as Record<string, unknown>;
  const server = record["server"];
  if (!server || typeof server !== "object") return false;
  const serverRecord = server as Record<string, unknown>;
  return typeof serverRecord["name"] === "string" && serverRecord["name"].trim().length > 0;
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
      lastError = new Error(`HTTP ${response.status} ${response.statusText} for ${url}`);
      if (attempt < maxAttempts) {
        const delay = baseDelayMs * 2 ** (attempt - 1);
        options.log?.(`Retry ${attempt}/${maxAttempts} after HTTP ${response.status} (${delay}ms)`);
        await sleep(delay);
      }
    } catch (error) {
      lastError = error;
      if (attempt < maxAttempts) {
        const delay = baseDelayMs * 2 ** (attempt - 1);
        options.log?.(`Retry ${attempt}/${maxAttempts} after network error (${delay}ms)`);
        await sleep(delay);
      }
    }
  }

  throw lastError instanceof Error ? lastError : new Error(`Request failed after ${maxAttempts} attempts: ${url}`);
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
  const apiBase = (options.apiBase ?? MCP_REGISTRY_API_BASE).replace(/\/+$/, "");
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
    throw new Error(`MCP Registry request failed: ${response.status} ${response.statusText}`);
  }

  const rawBody = (await response.json()) as unknown;
  if (!rawBody || typeof rawBody !== "object") {
    throw new Error("Invalid MCP Registry response: expected JSON object");
  }
  const body = rawBody as {
    servers?: unknown;
    metadata?: { nextCursor?: string };
  };
  if (body.servers !== null && !Array.isArray(body.servers)) {
    throw new Error("Invalid MCP Registry response: missing or non-array servers field");
  }
  const rawList = body.servers ?? [];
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
    typeof body.metadata?.nextCursor === "string" && body.metadata.nextCursor.length > 0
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
  bulkPublisherRemoved: number;
  bulkHostRemoved: number;
  bulkHostRemovals: Record<string, number>;
}

/** Crawl the full official MCP Registry, normalize entries, deduplicate, and remove bulk publishers. */
export async function crawlRegistry(
  options: {
    apiBase?: string;
    pageSize?: number;
    bulkLimit?: number;
    fetchImpl?: FetchLike;
    maxAttempts?: number;
    baseDelayMs?: number;
    log?: (msg: string) => void;
  } = {},
): Promise<CrawlResult> {
  let pages = 0;
  let rawCount = 0;
  let skippedMalformed = 0;
  let cursor: string | undefined;
  const seenCursors = new Set<string>();
  const byName = new Map<string, IndexedServerEntry>();

  do {
    if (cursor) {
      if (seenCursors.has(cursor)) {
        throw new Error(`Repeated pagination cursor from MCP Registry: ${cursor}`);
      }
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
  const afterNs = withoutBulkPublishers(candidates, options.bulkLimit ?? DEFAULT_BULK_PUBLISHER_LIMIT);
  const removedHostMap = new Map<string, number>();
  const entries = withoutBulkRemoteHosts(afterNs, DEFAULT_BULK_HOST_LIMIT, removedHostMap);
  entries.sort(
    (a, b) => b.quality - a.quality || b.updatedAt.localeCompare(a.updatedAt) || a.name.localeCompare(b.name),
  );

  return {
    pages,
    rawCount,
    skippedMalformed,
    entries,
    bulkRemoved: candidates.length - entries.length,
    bulkPublisherRemoved: candidates.length - afterNs.length,
    bulkHostRemoved: afterNs.length - entries.length,
    bulkHostRemovals: Object.fromEntries([...removedHostMap.entries()].sort((a, b) => b[1] - a[1])),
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
      vectorBytes = new Uint8Array(vBuf.buffer.slice(vBuf.byteOffset, vBuf.byteOffset + vBuf.byteLength));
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
      options.log?.(`Previous snapshot unavailable at ${base}: ${String(error)}`);
    }
  }

  if (!serversJson || !vectorBytes || !Array.isArray(serversJson.entries)) {
    return reusable;
  }
  if (vectorBytes.byteLength !== serversJson.entries.length * dims) {
    return reusable;
  }

  const matrix = new Int8Array(vectorBytes.buffer, vectorBytes.byteOffset, vectorBytes.byteLength);
  for (let i = 0; i < serversJson.entries.length; i++) {
    const entry = serversJson.entries[i]!;
    reusable.set(`${entry.name}\n${getEmbedText(entry)}`, matrix.slice(i * dims, (i + 1) * dims));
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
    throw new Error(`OpenAI embeddings request failed: ${response.status} ${response.statusText} ${detail}`.trim());
  }

  const body = (await response.json()) as {
    data?: { index: number; embedding: number[] }[];
  };
  const items = Array.isArray(body.data) ? [...body.data] : [];
  if (items.length !== options.texts.length) {
    throw new Error(`OpenAI embeddings count mismatch: expected ${options.texts.length}, got ${items.length}`);
  }
  items.sort((a, b) => a.index - b.index);
  return items.map((item) => quantizeNormalizedInt8(normalizeVector(item.embedding)));
}

function sha256Hex(bytes: Uint8Array): string {
  return createHash("sha256").update(bytes).digest("hex");
}

interface BrowserServerItem {
  /** Full reverse-DNS name */
  n: string;
  /** Title (omitted if null) */
  t?: string;
  /** Truncated description */
  d: string;
  /** Short name after slash */
  s: string;
  /** Publisher segment */
  p: string;
  /** Quality score */
  q: number;
  /** ISO updatedAt date (YYYY-MM-DD) */
  u: string;
  /** Remote transport types */
  rt?: string[];
  /** Package registry types */
  pt?: string[];
  /** 1 when a package talks over stdio */
  io?: 1;
  /** Connectable remotes */
  r?: { t: string; u: string; h?: Record<string, string> }[];
  /** Stdio/installable packages, with the environment variables ("" to fill in) and arguments they need */
  k?: { t: string; id: string; e?: Record<string, string>; a?: string[] }[];
  /** 1 when hosted on the publisher's own verified reverse-DNS domain */
  v?: 1;
  /** HTTPS icon URL */
  i?: string;
  /** Repository URL */
  repo?: string;
  /** Website URL */
  web?: string;
}

/** What the registry says about one environment variable or argument of a package. */
interface PackageInput extends RegistryInputVariable {
  type?: string;
  name?: string;
  valueHint?: string;
  format?: string;
  variables?: Record<string, RegistryInputVariable>;
}

/** The value to write into a config: fixed, else a default; `""` when the user has to fill it in, else `null`. */
function neededValue(input: PackageInput): string | null {
  if (typeof input.value !== "string" || !input.value) return input.isRequired ? String(input.default ?? "") : null;
  let optional = !input.isRequired;
  const value = input.value.replace(/\{([^{}]+)\}/g, (placeholder, name: string) => {
    const variable = input.variables?.[name];
    const known = variable?.value ?? variable?.default;
    if (known === undefined && variable?.isRequired) optional = false;
    return known ?? placeholder;
  });
  // A setting made of placeholders that nobody has to fill in
  return optional && value.includes("{") && input.variables ? null : value;
}

function neededEnv(pkg: RegistryPackage): Record<string, string> | undefined {
  const env: Record<string, string> = {};
  for (const input of pkg.environmentVariables ?? []) {
    const value = neededValue(input);
    if (input.name && value !== null) env[input.name] = value;
  }
  return Object.keys(env).length > 0 ? env : undefined;
}

function neededArgs(pkg: RegistryPackage): string[] | undefined {
  const args: string[] = [];
  for (const input of (pkg.packageArguments ?? []) as PackageInput[]) {
    const value = input && neededValue(input);
    if (typeof value !== "string") continue;
    if (input.type === "named" && input.name) args.push(input.name);
    if (value) args.push(value);
    else if (input.format !== "boolean") {
      const hint = String(input.valueHint ?? input.name ?? "value").toUpperCase();
      args.push(`<YOUR_${hint.replace(/[^A-Z0-9]+/g, "_").replace(/^_+/, "")}>`);
    }
  }
  return args.length > 0 ? args : undefined;
}

function safeHttpUrl(raw: unknown): string | undefined {
  if (typeof raw !== "string") return undefined;
  try {
    const url = new URL(raw);
    return url.protocol === "https:" || url.protocol === "http:" ? url.href : undefined;
  } catch {
    return undefined;
  }
}

function toBrowserItem(entry: IndexedServerEntry): BrowserServerItem {
  const remotes = getConnectableRemotes(entry.server);
  const pkgs = (entry.server.packages ?? [])
    .filter((p) => typeof p.identifier === "string" && p.identifier.length > 0)
    .slice(0, 3)
    .map((p) => ({ t: p.registryType ?? "package", id: p.identifier!, e: neededEnv(p), a: neededArgs(p) }));
  const icon = getServerIcon(entry.server);
  const item: BrowserServerItem = {
    n: entry.name,
    d: entry.description.slice(0, 280),
    s: entry.shortName,
    p: entry.publisher,
    q: entry.quality,
    u: entry.updatedAt.slice(0, 10),
  };
  if (entry.title) item.t = entry.title;
  if (entry.remoteTypes.length > 0) item.rt = entry.remoteTypes;
  if (entry.packageTypes.length > 0) item.pt = entry.packageTypes;
  if (hasStdioPackage(entry)) item.io = 1;
  if (remotes.length > 0) {
    item.r = remotes.slice(0, 2).map((rem) => {
      const req = remoteRequiredHeaders(rem);
      if (req.length === 0) return { t: rem.type, u: rem.url };
      const templates = getRemoteHeaderTemplate(rem);
      const headers = Object.fromEntries(req.map((name) => [name, templates[name] ?? ""]));
      return { t: rem.type, u: rem.url, h: headers };
    });
  }
  if (pkgs.length > 0) item.k = pkgs;
  if (isOwnHosted(entry.server, entry.namespace)) item.v = 1;
  if (icon) item.i = icon;
  const repoUrl = safeHttpUrl(entry.server.repository?.url);
  if (repoUrl) item.repo = repoUrl;
  const webUrl = safeHttpUrl(entry.server.websiteUrl);
  if (webUrl) item.web = webUrl;
  return item;
}

/** Render an interactive, zero-dependency static MCP Registry Browser for GitHub Pages (`site/index.html`). */
export function renderStatusHtml(meta: IndexMeta): string {
  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>MCP Registry Index — Fast Search &amp; Daily Mirror</title>
  <style>
    :root {
      --bg: #0b0e14;
      --panel: #111620;
      --card: #141a26;
      --border: #222b3a;
      --text: #e2e8f0;
      --muted: #8b9bb4;
      --accent: #3b82f6;
      --ok: #22c55e;
      --purple: #a855f7;
      --amber: #f59e0b;
    }
    @media (prefers-color-scheme: light) {
      :root {
        --bg: #f8fafc;
        --panel: #ffffff;
        --card: #ffffff;
        --border: #e2e8f0;
        --text: #0f172a;
        --muted: #475569;
        --accent: #2563eb;
      }
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
    }
    a { color: var(--accent); text-decoration: none; }
    a:hover { text-decoration: underline; }
    code, pre { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
    .wrap { max-width: 1120px; margin: 0 auto; padding: 20px 18px 48px; }
    header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 16px;
    }
    .brand h1 { margin: 0; font-size: 20px; letter-spacing: -0.02em; }
    .brand p { margin: 2px 0 0; font-size: 13px; color: var(--muted); }
    .header-links { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
    .btn {
      background: var(--panel);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 6px 11px;
      font: 12.5px/1.2 inherit;
      cursor: pointer;
    }
    .btn:hover { border-color: var(--accent); }
    .btn.active { background: rgba(59, 130, 246, 0.16); border-color: var(--accent); color: var(--accent); font-weight: 500; }
    .stats-bar {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 14px;
      font-size: 12px;
      color: var(--muted);
    }
    .pill {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 4px 10px;
    }
    .pill strong { color: var(--text); font-weight: 600; }
    .api-drawer {
      display: none;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
      margin-bottom: 16px;
      font-size: 13px;
    }
    .api-drawer.open { display: block; }
    .api-drawer table { width: 100%; border-collapse: collapse; margin: 10px 0; font-size: 12.5px; }
    .api-drawer th, .api-drawer td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); }
    .api-drawer pre {
      background: rgba(127, 127, 127, 0.1);
      padding: 10px 12px;
      border-radius: 8px;
      overflow-x: auto;
      font-size: 12px;
      margin: 8px 0 0;
    }
    .toolbar {
      position: sticky;
      top: 0;
      z-index: 10;
      background: var(--bg);
      padding: 10px 0 12px;
      border-bottom: 1px solid var(--border);
      margin-bottom: 16px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .search-row { display: flex; gap: 8px; align-items: center; }
    .search-input {
      flex: 1;
      background: var(--panel);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 14px;
      font: 14px/1.3 inherit;
    }
    .search-input:focus { outline: 2px solid rgba(59, 130, 246, 0.35); border-color: var(--accent); }
    .filters-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .filter-group { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
    .status-line { font-size: 12px; color: var(--muted); }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(320px, 1fr));
      gap: 12px;
    }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 13px 14px;
      display: flex;
      flex-direction: column;
      gap: 8px;
      cursor: pointer;
      transition: border-color 0.12s ease, transform 0.12s ease;
    }
    .card:hover { border-color: var(--accent); transform: translateY(-1px); }
    .card-head { display: flex; gap: 10px; align-items: center; min-width: 0; }
    .icon {
      width: 34px;
      height: 34px;
      border-radius: 8px;
      object-fit: contain;
      background: rgba(127, 127, 127, 0.12);
      flex-shrink: 0;
      display: flex;
      align-items: center;
      justify-content: center;
      font-weight: 700;
      font-size: 14px;
      color: #fff;
    }
    .card-titles { min-width: 0; flex: 1; }
    .card-title {
      font-weight: 600;
      font-size: 14px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .card-id {
      font: 11.5px/1.3 ui-monospace, SFMono-Regular, Menlo, monospace;
      color: var(--muted);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .card-desc {
      font-size: 12.5px;
      color: var(--muted);
      display: -webkit-box;
      -webkit-line-clamp: 2;
      -webkit-box-orient: vertical;
      overflow: hidden;
      min-height: 2.6em;
    }
    .badges { display: flex; flex-wrap: wrap; gap: 5px; margin-top: auto; }
    .tag {
      font: 11px/1.2 ui-monospace, SFMono-Regular, Menlo, monospace;
      padding: 2px 7px;
      border-radius: 999px;
      border: 1px solid var(--border);
      color: var(--muted);
    }
    .tag.remote { border-color: rgba(34, 197, 94, 0.4); color: var(--ok); }
    .tag.pkg { border-color: rgba(168, 85, 247, 0.4); color: var(--purple); }
    .tag.verified { border-color: rgba(59, 130, 246, 0.45); color: var(--accent); }
    .pager { display: flex; justify-content: center; margin-top: 20px; }
    .modal-backdrop {
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(6, 9, 14, 0.72);
      backdrop-filter: blur(4px);
      z-index: 50;
      align-items: center;
      justify-content: center;
      padding: 18px;
    }
    .modal-backdrop.open { display: flex; }
    .modal {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      max-width: 640px;
      width: 100%;
      max-height: 88vh;
      overflow-y: auto;
      padding: 18px 20px;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    .modal-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; }
    .modal pre {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      overflow-x: auto;
      font-size: 12px;
      margin: 4px 0 0;
    }
    .modal-section-title {
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div class="brand">
        <h1>MCP Registry Index</h1>
        <p>Instant search over the daily-curated <a href="https://registry.modelcontextprotocol.io" target="_blank" rel="noreferrer">official MCP Registry</a> mirror (spam-filtered &amp; quality-ranked).</p>
      </div>
      <div class="header-links">
        <button id="apiToggleBtn" class="btn" type="button">Files &amp; SDK</button>
        <a class="btn" href="https://github.com/phil65/mcp-registry-index" target="_blank" rel="noreferrer">GitHub ↗</a>
      </div>
    </header>

    <div class="stats-bar">
      <span class="pill"><strong id="statTotal">${meta.serverCount.toLocaleString("en-US")}</strong> servers</span>
      <span class="pill"><strong id="statRemote">${meta.remoteCount.toLocaleString("en-US")}</strong> remote HTTP/SSE</span>
      <span class="pill"><strong id="statPkg">${meta.packageCount.toLocaleString("en-US")}</strong> stdio packages</span>
      <span class="pill"><strong id="statBulk">${meta.bulkRemoved.toLocaleString("en-US")}</strong> bulk spam removed</span>
      <span class="pill">Updated <strong id="statUpdated">${meta.builtAt.slice(0, 10)}</strong></span>
    </div>

    <section id="apiDrawer" class="api-drawer">
      <div><strong>Static CDN Artifacts</strong> (updated daily via GitHub Actions):</div>
      <div id="filesTableWrap">Loading <code>meta.json</code>…</div>
      <pre><code>import { createRegistryIndex } from "mcp-registry-index";

const registry = createRegistryIndex();
const { servers } = await registry.search("linear issues", { remoteOnly: true });</code></pre>
    </section>

    <div class="toolbar">
      <div class="search-row">
        <input id="searchInput" class="search-input" type="search" placeholder="Search MCP servers by name, publisher, or capability… (press /)" autocomplete="off" />
      </div>
      <div class="filters-row">
        <div class="filter-group">
          <button class="btn active" data-filter="all" type="button">All</button>
          <button class="btn" data-filter="remote" type="button">Remote HTTP/SSE</button>
          <button class="btn" data-filter="stdio" type="button">Stdio Packages</button>
          <button class="btn" data-filter="verified" type="button">Verified Domain</button>
          <select id="sortSelect" class="btn" aria-label="Sort order">
            <option value="quality">Sort: Best / Quality</option>
            <option value="updated">Sort: Recently Updated</option>
          </select>
        </div>
        <div id="statusLine" class="status-line">Loading top servers…</div>
      </div>
    </div>

    <div id="grid" class="grid"></div>
    <div class="pager">
      <button id="loadMoreBtn" class="btn" type="button" style="display:none">Load more</button>
    </div>
  </div>

  <div id="modalBackdrop" class="modal-backdrop" role="dialog" aria-modal="true">
    <div id="modalContent" class="modal"></div>
  </div>

  <script type="module">
    const searchInput = document.getElementById("searchInput");
    const sortSelect = document.getElementById("sortSelect");
    const statusLine = document.getElementById("statusLine");
    const grid = document.getElementById("grid");
    const loadMoreBtn = document.getElementById("loadMoreBtn");
    const apiToggleBtn = document.getElementById("apiToggleBtn");
    const apiDrawer = document.getElementById("apiDrawer");
    const filesTableWrap = document.getElementById("filesTableWrap");
    const modalBackdrop = document.getElementById("modalBackdrop");
    const modalContent = document.getElementById("modalContent");

    const PAGE_SIZE = 60;
    let items = [];
    let fullLoaded = false;
    let activeFilter = "all";
    let filtered = [];
    let shown = 0;

    function colorFor(str) {
      let h = 0;
      for (let i = 0; i < str.length; i++) h = (h * 31 + str.charCodeAt(i)) | 0;
      return "hsl(" + (Math.abs(h) % 360) + " 58% 42%)";
    }

    // As in src/search.ts
    const STOPWORDS = new Set(["a", "an", "and", "for", "in", "mcp", "me", "my", "of", "on", "server", "the", "to", "with"]);

    function singular(w) {
      return w.length > 4 && w.endsWith("s") ? w.slice(0, -1) : w;
    }

    function tokenize(q) {
      const raw = q.toLowerCase().split(/[^\\p{L}\\p{N}]+/u).filter((w) => w.length >= 2).map(singular);
      const words = raw.filter((w) => !STOPWORDS.has(w));
      return [...new Set(words.length > 0 ? words : raw)];
    }

    // "github" for "github mcp server"
    function queryCore(q) {
      return q.split(/\\s+/).filter((w) => !STOPWORDS.has(singular(w))).join(" ") || q;
    }

    function prep(raw) {
      return raw.map((it) => ({
        ...it,
        _n: it.n.toLowerCase(),
        _s: it.s.toLowerCase(),
        _t: (it.t || "").toLowerCase(),
        _d: (it.d || "").toLowerCase(),
        _p: (it.p || "").toLowerCase(),
      }));
    }

    function runFilter() {
      const q = searchInput.value.trim().toLowerCase();
      const words = q ? tokenize(q) : [];
      const core = queryCore(q);
      const sortBy = sortSelect.value;

      const matches = [];
      for (let i = 0; i < items.length; i++) {
        const it = items[i];
        if (activeFilter === "remote" && !(it.rt && it.rt.length)) continue;
        if (activeFilter === "stdio" && !it.io) continue;
        if (activeFilter === "verified" && !it.v) continue;

        if (!q) {
          matches.push({ it, score: it.q });
          continue;
        }
        let score = 0;
        if (it._n === q || it._n === core) score += 20;
        if (it._p === q || it._p === core) score += 8;
        if (it._s === q || it._t === q) score += 6;
        else if (it._s.startsWith(q) || it._t.startsWith(q)) score += 3;

        for (let w = 0; w < words.length; w++) {
          const word = words[w];
          if (it._s.includes(word) || it._t.includes(word) || it._p.includes(word)) score += 2;
          else if (it._d.includes(word)) score += 0.6;
        }
        if (score > 0) {
          matches.push({ it, score: score + it.q * 0.15 });
        }
      }

      if (q) {
        matches.sort((a, b) => b.score - a.score || b.it.q - a.it.q);
      } else if (sortBy === "updated") {
        matches.sort((a, b) => (b.it.u > a.it.u ? 1 : b.it.u < a.it.u ? -1 : b.it.q - a.it.q));
      } else {
        matches.sort((a, b) => b.it.q - a.it.q || (b.it.u > a.it.u ? 1 : -1));
      }

      filtered = matches.map((m) => m.it);
      shown = 0;
      grid.innerHTML = "";
      renderMore();
      const scopeLabel = fullLoaded ? "all " + items.length.toLocaleString() : "top " + items.length.toLocaleString() + " (loading full index…)";
      statusLine.textContent = filtered.length.toLocaleString() + " matches across " + scopeLabel;
    }

    function makeIcon(it) {
      if (it.i) {
        const img = document.createElement("img");
        img.className = "icon";
        img.src = it.i;
        img.alt = "";
        img.loading = "lazy";
        img.onerror = () => {
          const fb = makeMonogram(it);
          img.replaceWith(fb);
        };
        return img;
      }
      return makeMonogram(it);
    }

    function makeMonogram(it) {
      const div = document.createElement("div");
      div.className = "icon";
      div.style.background = colorFor(it.n);
      div.textContent = (it.t || it.s || it.n).slice(0, 2).toUpperCase();
      return div;
    }

    function renderMore() {
      const slice = filtered.slice(shown, shown + PAGE_SIZE);
      const frag = document.createDocumentFragment();
      for (const it of slice) {
        const card = document.createElement("article");
        card.className = "card";
        card.tabIndex = 0;
        card.addEventListener("click", () => openModal(it));
        card.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            openModal(it);
          }
        });

        const head = document.createElement("div");
        head.className = "card-head";
        const titles = document.createElement("div");
        titles.className = "card-titles";
        const title = document.createElement("div");
        title.className = "card-title";
        title.textContent = it.t || it.s || it.n;
        const idEl = document.createElement("div");
        idEl.className = "card-id";
        idEl.textContent = it.n;
        titles.append(title, idEl);
        head.append(makeIcon(it), titles);

        const desc = document.createElement("div");
        desc.className = "card-desc";
        desc.textContent = it.d || "No description provided.";

        const badges = document.createElement("div");
        badges.className = "badges";
        if (it.v) {
          const b = document.createElement("span");
          b.className = "tag verified";
          b.textContent = "verified";
          badges.appendChild(b);
        }
        for (const rt of it.rt || []) {
          const b = document.createElement("span");
          b.className = "tag remote";
          b.textContent = rt;
          badges.appendChild(b);
        }
        for (const pt of it.pt || []) {
          const b = document.createElement("span");
          b.className = "tag pkg";
          b.textContent = pt;
          badges.appendChild(b);
        }

        card.append(head, desc, badges);
        frag.appendChild(card);
      }
      grid.appendChild(frag);
      shown += slice.length;
      loadMoreBtn.style.display = shown < filtered.length ? "inline-block" : "none";
      if (shown < filtered.length) {
        loadMoreBtn.textContent = "Load more (" + (filtered.length - shown).toLocaleString() + " remaining)";
      }
    }

    function buildConfigSnippet(it) {
      const key = it.s || it.p || "mcp-server";
      const fillIn = (values) => Object.fromEntries(
        Object.entries(values).map(([name, value]) => [name, value || "<YOUR_" + name.toUpperCase().replace(/[^A-Z0-9]+/g, "_") + ">"]),
      );
      if (it.r && it.r.length > 0) {
        const rem = it.r[0];
        const cfg = { type: rem.t, url: rem.u };
        if (rem.h) {
          const headers = Array.isArray(rem.h) ? Object.fromEntries(rem.h.map((h) => [h, ""])) : rem.h;
          if (Object.keys(headers).length > 0) cfg.headers = fillIn(headers);
        }
        return JSON.stringify({ mcpServers: { [key]: cfg } }, null, 2);
      }
      if (it.k && it.k.length > 0) {
        const p = it.k[0];
        const t = (p.t || "").toLowerCase();
        const env = p.e ? fillIn(p.e) : undefined;
        const extra = p.a || [];
        const config = (command, args) => JSON.stringify({ mcpServers: { [key]: { command, args, env } } }, null, 2);
        if (t === "pypi") return config("uvx", [p.id, ...extra]);
        if (t === "npm") return config("npx", ["-y", p.id, ...extra]);
        if (t === "oci") {
          // Docker passes on only the variables it is told to
          const names = Object.keys(env || {}).flatMap((name) => ["-e", name]);
          return config("docker", ["run", "-i", "--rm", ...names, p.id, ...extra]);
        }
        if (t === "nuget") return config("dnx", [p.id, "--yes", ...(extra.length > 0 ? ["--", ...extra] : [])]);
        const needs =
          (extra.length > 0 ? "\\n# Arguments: " + extra.join(" ") : "") +
          Object.entries(env || {}).map(([name, value]) => "\\n# Environment: " + name + "=" + value).join("");
        if (t === "cargo") {
          return "# Install with Cargo, then run the installed binary:\\ncargo install " + p.id + needs;
        }
        if (t === "mcpb") {
          return "# Download and open in an MCPB-compatible client:\\n" + p.id + needs;
        }
        return "# Package (" + (p.t || "unknown") + "):\\n" + p.id + needs;
      }
      return JSON.stringify({ name: it.n }, null, 2);
    }

    function openModal(it) {
      modalContent.innerHTML = "";
      const top = document.createElement("div");
      top.className = "modal-top";
      const head = document.createElement("div");
      head.className = "card-head";
      const titles = document.createElement("div");
      const h2 = document.createElement("div");
      h2.style.cssText = "font-size:17px;font-weight:600";
      h2.textContent = it.t || it.s || it.n;
      const sub = document.createElement("div");
      sub.className = "card-id";
      sub.textContent = it.n + " · quality " + it.q + " · updated " + it.u;
      titles.append(h2, sub);
      head.append(makeIcon(it), titles);
      const closeBtn = document.createElement("button");
      closeBtn.className = "btn";
      closeBtn.textContent = "✕";
      closeBtn.addEventListener("click", () => modalBackdrop.classList.remove("open"));
      top.append(head, closeBtn);

      const desc = document.createElement("div");
      desc.textContent = it.d || "No description provided.";

      function safeHttpUrl(raw) {
        if (typeof raw !== "string") return null;
        try {
          const u = new URL(raw);
          return u.protocol === "https:" || u.protocol === "http:" ? u.href : null;
        } catch {
          return null;
        }
      }

      const links = document.createElement("div");
      links.className = "filter-group";
      const webUrl = safeHttpUrl(it.web);
      if (webUrl) {
        const a = document.createElement("a");
        a.className = "btn";
        a.href = webUrl;
        a.target = "_blank";
        a.rel = "noreferrer";
        a.textContent = "Website ↗";
        links.appendChild(a);
      }
      const repoUrl = safeHttpUrl(it.repo);
      if (repoUrl) {
        const a = document.createElement("a");
        a.className = "btn";
        a.href = repoUrl;
        a.target = "_blank";
        a.rel = "noreferrer";
        a.textContent = "Repository ↗";
        links.appendChild(a);
      }

      const snippet = buildConfigSnippet(it);
      const isJsonSnippet = snippet.startsWith("{");
      const cfgTitle = document.createElement("div");
      cfgTitle.className = "modal-section-title";
      const cfgLabel = document.createElement("span");
      cfgLabel.textContent = isJsonSnippet ? "MCP Client Config Snippet" : "Install Instructions";
      const copyBtn = document.createElement("button");
      copyBtn.className = "btn";
      const copyIdleLabel = isJsonSnippet ? "Copy JSON" : "Copy";
      copyBtn.textContent = copyIdleLabel;
      copyBtn.addEventListener("click", async () => {
        try {
          await navigator.clipboard?.writeText(snippet);
          copyBtn.textContent = "Copied!";
          setTimeout(() => (copyBtn.textContent = copyIdleLabel), 1200);
        } catch {}
      });
      cfgTitle.append(cfgLabel, copyBtn);

      const pre = document.createElement("pre");
      const code = document.createElement("code");
      code.textContent = snippet;
      pre.appendChild(code);

      modalContent.append(top, desc);
      if (links.childNodes.length > 0) modalContent.append(links);
      modalContent.append(cfgTitle, pre);
      modalBackdrop.classList.add("open");
    }

    modalBackdrop.addEventListener("click", (e) => {
      if (e.target === modalBackdrop) modalBackdrop.classList.remove("open");
    });
    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape") modalBackdrop.classList.remove("open");
      if (e.key === "/" && document.activeElement !== searchInput) {
        e.preventDefault();
        searchInput.focus();
      }
    });

    apiToggleBtn.addEventListener("click", () => {
      apiDrawer.classList.toggle("open");
      apiToggleBtn.classList.toggle("active");
    });

    for (const btn of document.querySelectorAll("[data-filter]")) {
      btn.addEventListener("click", () => {
        for (const b of document.querySelectorAll("[data-filter]")) b.classList.remove("active");
        btn.classList.add("active");
        activeFilter = btn.dataset.filter;
        runFilter();
      });
    }
    searchInput.addEventListener("input", runFilter);
    sortSelect.addEventListener("change", runFilter);
    loadMoreBtn.addEventListener("click", renderMore);

    // Load live meta.json for the Files & SDK drawer (includes potion-256 & openai-256)
    fetch("./meta.json")
      .then((r) => r.json())
      .then((m) => {
        document.getElementById("statTotal").textContent = (m.serverCount || 0).toLocaleString();
        document.getElementById("statRemote").textContent = (m.remoteCount || 0).toLocaleString();
        document.getElementById("statPkg").textContent = (m.packageCount || 0).toLocaleString();
        document.getElementById("statBulk").textContent = (m.bulkRemoved || 0).toLocaleString();
        document.getElementById("statUpdated").textContent = String(m.builtAt || "").slice(0, 10);

        const tbl = document.createElement("table");
        const thead = document.createElement("thead");
        thead.innerHTML = "<tr><th>Artifact</th><th>Model / Contents</th><th>Size</th></tr>";
        const tbody = document.createElement("tbody");
        const rows = [
          ["meta.json", "Manifest & vector checksums", "—"],
          [m.serversFile || "servers.json", "Full MCP Registry entries (TS/Python SDK)", "—"],
          ["browser.json", "Compact search index for web UI", "—"],
        ];
        for (const [key, info] of Object.entries(m.vectors || {})) {
          rows.push([info.file, key + " (" + info.modelId + ", " + info.dimensions + "d " + info.dtype + ")", (info.byteLength / (1024 * 1024)).toFixed(2) + " MB"]);
        }
        for (const [file, desc, size] of rows) {
          const tr = document.createElement("tr");
          const td1 = document.createElement("td");
          const a = document.createElement("a");
          a.href = "./" + file;
          a.textContent = file;
          td1.appendChild(a);
          const td2 = document.createElement("td");
          td2.textContent = desc;
          const td3 = document.createElement("td");
          td3.textContent = size;
          tr.append(td1, td2, td3);
          tbody.appendChild(tr);
        }
        tbl.append(thead, tbody);
        filesTableWrap.innerHTML = "";
        filesTableWrap.appendChild(tbl);
      })
      .catch(() => {});

    // Instant load: top.json first (~120 KB), then full browser.json in background
    async function boot() {
      try {
        const topRes = await fetch("./top.json");
        if (topRes.ok) {
          items = prep(await topRes.json());
          runFilter();
        }
      } catch {}
      try {
        const fullRes = await fetch("./browser.json");
        if (fullRes.ok) {
          items = prep(await fullRes.json());
          fullLoaded = true;
          runFilter();
        }
      } catch (err) {
        statusLine.textContent = "Failed to load index: " + String(err);
      }
    }
    boot();
  </script>
</body>
</html>
`;
}

/** Load previous `meta.json` from disk or URL for crawl drop validation. */
async function loadPreviousMeta(options: {
  previousDir?: string;
  previousUrl?: string;
  fetchImpl?: FetchLike;
  log?: (msg: string) => void;
}): Promise<IndexMeta | null> {
  if (options.previousDir) {
    try {
      const raw = await readFile(path.join(options.previousDir, "meta.json"), "utf8");
      const parsed = JSON.parse(raw) as Partial<IndexMeta>;
      if (typeof parsed.serverCount === "number") return parsed as IndexMeta;
    } catch {
      // No local previous meta.json available.
    }
  }
  if (options.previousUrl) {
    const base = options.previousUrl.replace(/\/+$/, "");
    const fetchImpl = options.fetchImpl ?? fetch;
    try {
      const res = await fetchImpl(`${base}/meta.json`, {
        headers: { Accept: "application/json" },
      });
      if (res.ok) {
        const parsed = (await res.json()) as Partial<IndexMeta>;
        if (typeof parsed.serverCount === "number") return parsed as IndexMeta;
      }
    } catch (error) {
      options.log?.(`Previous meta.json unavailable at ${base}: ${String(error)}`);
    }
  }
  return null;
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
  allowDrop?: boolean;
  maxDropFraction?: number;
  maxMalformedShare?: number;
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
export async function buildIndex(options: BuildIndexOptions): Promise<BuildIndexResult> {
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

  const hostDetail = Object.entries(crawl.bulkHostRemovals)
    .map(([host, count]) => `${host}: ${count}`)
    .join(", ");
  log(
    `Crawled ${crawl.pages} pages: ${crawl.entries.length} servers (${crawl.bulkPublisherRemoved} bulk-publisher entries removed, ${crawl.bulkHostRemoved} bulk-host entries removed${hostDetail ? ` [${hostDetail}]` : ""}, ${crawl.skippedMalformed} malformed skipped)`,
  );

  const builtAt = new Date().toISOString();
  const vectorsMeta: Partial<Record<"openai-256" | "potion-256", VectorModelInfo>> = {};

  let openaiReused = 0;
  let openaiEmbedded = 0;

  if (crawl.entries.length === 0) {
    throw new Error(`Crawl aborted: produced 0 indexed servers across ${crawl.pages} pages`);
  }

  const totalSeen = crawl.rawCount + crawl.skippedMalformed;
  const malformedShare = totalSeen > 0 ? crawl.skippedMalformed / totalSeen : 0;
  const maxMalformedShare = options.maxMalformedShare ?? (totalSeen >= 20 ? 0.2 : 0.5);
  if (malformedShare > maxMalformedShare) {
    throw new Error(
      `Crawl aborted: ${crawl.skippedMalformed}/${totalSeen} records (${(malformedShare * 100).toFixed(1)}%) were malformed`,
    );
  }

  if (!options.allowDrop && (options.previousDir || options.previousUrl)) {
    const prevMeta = await loadPreviousMeta({
      previousDir: options.previousDir,
      previousUrl: options.previousUrl,
      fetchImpl: options.fetchImpl,
      log,
    });
    if (prevMeta && prevMeta.serverCount > 0) {
      const maxDrop = options.maxDropFraction ?? 0.2;
      const minAllowed = Math.floor(prevMeta.serverCount * (1 - maxDrop));
      if (crawl.entries.length < minAllowed) {
        throw new Error(
          `Crawl aborted: serverCount dropped from ${prevMeta.serverCount} to ${crawl.entries.length} (below ${minAllowed}; pass --allow-drop to accept)`,
        );
      }
    }
  }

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
      const prev = reusable.get(`${entry.name}\n${getEmbedText(entry)}`);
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
      const texts = batch.map((idx) => getEmbedText(crawl.entries[idx]!) || crawl.entries[idx]!.name);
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

    const bytes = new Uint8Array(matrix.buffer, matrix.byteOffset, matrix.byteLength);
    await writeFile(path.join(options.outDir, vectorFile), bytes);
    vectorsMeta["openai-256"] = {
      file: vectorFile,
      dimensions: OPENAI_DIMENSIONS,
      dtype: "int8",
      modelId: OPENAI_EMBED_MODEL,
      byteLength: bytes.byteLength,
      sha256: sha256Hex(bytes),
    };
    log(`OpenAI vectors: ${openaiReused} reused, ${openaiEmbedded} newly embedded`);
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

  const browserItems = crawl.entries.map(toBrowserItem);
  const topItems = [...browserItems].sort((a, b) => b.q - a.q || (b.u > a.u ? 1 : -1)).slice(0, 1000);

  await Promise.all([
    writeFile(path.join(options.outDir, "servers.json"), JSON.stringify(serversPayload), "utf8"),
    writeFile(path.join(options.outDir, "browser.json"), JSON.stringify(browserItems), "utf8"),
    writeFile(path.join(options.outDir, "top.json"), JSON.stringify(topItems), "utf8"),
    writeFile(path.join(options.outDir, "meta.json"), JSON.stringify(meta, null, 2) + "\n", "utf8"),
    writeFile(path.join(options.outDir, "index.html"), renderStatusHtml(meta), "utf8"),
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
  allowDrop: boolean;
} {
  let outDir = "site";
  let previousDir: string | undefined;
  let previousUrl: string | undefined;
  let allowDrop = false;

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--out-dir" && argv[i + 1]) {
      outDir = argv[++i]!;
    } else if (arg === "--previous-dir" && argv[i + 1]) {
      previousDir = argv[++i]!;
    } else if (arg === "--previous-url" && argv[i + 1]) {
      previousUrl = argv[++i]!;
    } else if (arg === "--allow-drop") {
      allowDrop = true;
    }
  }
  return { outDir, previousDir, previousUrl, allowDrop };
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
    allowDrop: args.allowDrop,
    openaiApiKey: process.env["OPENAI_API_KEY"],
  }).catch((error) => {
    console.error(error);
    process.exit(1);
  });
}
