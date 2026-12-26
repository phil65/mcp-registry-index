import { ServerSearchIndex } from "./search.js";
import type {
  CacheAdapter,
  FetchLike,
  IndexedServerEntry,
  IndexMeta,
  RegistryIndexClient,
  RegistryIndexOptions,
  RegistryIndexStatus,
  SearchOptions,
  SearchResult,
  ServersFile,
  VectorModelInfo,
  VectorModelName,
} from "./types.js";
import { normalizeVector } from "./vectors.js";

/** Default CDN/GitHub Pages base URL hosting the daily MCP Registry snapshot. */
export const DEFAULT_INDEX_BASE_URL = "https://phil65.github.io/mcp-registry-index";

/** Default staleness window before `load()` revalidates `meta.json` (24 hours). */
export const DEFAULT_MAX_AGE_MS = 24 * 60 * 60 * 1000;

/** Default time without any data after which a request is given up (15 seconds). */
export const DEFAULT_FETCH_TIMEOUT_MS = 15_000;

/** Default backoff window after a failed refresh when serving a cached snapshot (5 minutes). */
export const DEFAULT_FAILURE_BACKOFF_MS = 5 * 60 * 1000;

const SUPPORTED_INDEX_VERSION = 1;
const CACHE_KEY_META = "meta.json";
const CACHE_KEY_ETAG = "meta.etag";
const CACHE_KEY_CHECKED_AT = "meta.checkedAt";
const CACHE_KEY_SERVERS = "servers.json";
const QUERY_EMBED_CACHE_MAX = 500;

function isSupportedVersion(version: unknown): boolean {
  return version === undefined || version === SUPPORTED_INDEX_VERSION;
}

function builtAtMatches(metaBuiltAt: unknown, serversBuiltAt: unknown): boolean {
  if (typeof metaBuiltAt === "string" && typeof serversBuiltAt === "string") {
    return metaBuiltAt === serversBuiltAt;
  }
  return true;
}

function vectorCacheKey(model: VectorModelName): string {
  return `vectors-${model}.i8.bin`;
}

function bytesToInt8Array(bytes: Uint8Array): Int8Array {
  return new Int8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
}

/**
 * Create an auto-refreshing, ETag-aware MCP Registry search client.
 *
 * Works identically in browsers, Workers, Node.js, and Bun with zero runtime
 * dependencies. Pass `createFsCache(dir)` from `mcp-registry-index/node` for
 * persistent disk caching in Node/Bun.
 */
export function createRegistryIndex(options: RegistryIndexOptions = {}): RegistryIndexClient {
  const baseUrl = (options.baseUrl ?? DEFAULT_INDEX_BASE_URL).replace(/\/+$/, "");
  const maxAgeMs = options.maxAgeMs ?? DEFAULT_MAX_AGE_MS;
  const fetchTimeoutMs = options.fetchTimeoutMs ?? DEFAULT_FETCH_TIMEOUT_MS;
  const failureBackoffMs = options.failureBackoffMs ?? DEFAULT_FAILURE_BACKOFF_MS;
  const cache: CacheAdapter | undefined = options.cache;
  const fetchImpl: FetchLike = options.fetch ?? fetch;
  const embedQueryFn = options.embedQuery;
  const requestedModel: VectorModelName | null | undefined = options.vectorModel;

  let index: ServerSearchIndex | null = null;
  let meta: IndexMeta | null = null;
  let activeVectorModel: VectorModelName | null = null;
  let etag: string | null = null;
  let lastCheckedAt: number | null = null;
  let retryAfter = 0;
  let hydrationPromise: Promise<boolean> | null = null;
  let inflightRefresh: Promise<RegistryIndexStatus> | null = null;

  const queryEmbeddings = new Map<string, Float32Array>();

  /**
   * Fetch and read a file; gives up when nothing arrives for `fetchTimeoutMs`. Not a limit for the whole
   * download: `servers.json` and the vectors are about 30 MB and may take minutes on a slow line.
   */
  async function fetchWithTimeout<T>(url: string, init: RequestInit, read: (res: Response) => Promise<T>): Promise<T> {
    if (!(fetchTimeoutMs > 0)) return read(await fetchImpl(url, init));
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    const restart = () => {
      clearTimeout(timer);
      timer = setTimeout(
        () => controller.abort(new DOMException(`No data from ${url} for ${fetchTimeoutMs} ms`, "TimeoutError")),
        fetchTimeoutMs,
      );
    };
    restart();
    try {
      const res = await fetchImpl(url, { ...init, signal: controller.signal });
      restart();
      if (!res.ok || !res.body) return await read(res);
      const body = res.body.pipeThrough(
        new TransformStream<Uint8Array, Uint8Array>({
          transform(chunk, out) {
            restart();
            out.enqueue(chunk);
          },
        }),
      );
      return await read(new Response(body, { status: res.status, statusText: res.statusText, headers: res.headers }));
    } finally {
      clearTimeout(timer);
    }
  }

  function resolveVectorModel(availableMeta: IndexMeta): { model: VectorModelName; info: VectorModelInfo } | null {
    if (requestedModel === null) return null;
    if (requestedModel !== undefined) {
      const info = availableMeta.vectors?.[requestedModel];
      return info ? { model: requestedModel, info } : null;
    }
    // When vectorModel is omitted, only fetch vectors if the caller supplied embedQuery.
    if (!embedQueryFn) return null;
    const preferredOrder: VectorModelName[] = ["openai-256", "potion-256"];
    for (const candidate of preferredOrder) {
      const info = availableMeta.vectors?.[candidate];
      if (info) return { model: candidate, info };
    }
    return null;
  }

  function isStale(): boolean {
    if (!index || lastCheckedAt === null) return true;
    return Date.now() - lastCheckedAt >= maxAgeMs;
  }

  function getStatus(): RegistryIndexStatus {
    return {
      loaded: index !== null,
      stale: isStale(),
      builtAt: meta?.builtAt ?? null,
      lastCheckedAt,
      etag,
      serverCount: index?.size ?? 0,
      vectorModel: activeVectorModel,
      hasVectors: index?.hasVectors ?? false,
    };
  }

  function needsVectors(): boolean {
    if (!meta) return false;
    const resolved = resolveVectorModel(meta);
    return resolved !== null && activeVectorModel !== resolved.model;
  }

  async function doHydrateFromCache(): Promise<boolean> {
    if (!cache) return false;

    try {
      const [metaRaw, serversRaw, cachedEtag, cachedCheckedAt] = await Promise.all([
        cache.getText(CACHE_KEY_META),
        cache.getText(CACHE_KEY_SERVERS),
        cache.getText(CACHE_KEY_ETAG),
        cache.getText(CACHE_KEY_CHECKED_AT),
      ]);

      if (!metaRaw || !serversRaw) return false;
      const parsedMeta = JSON.parse(metaRaw) as IndexMeta;
      const parsedServers = JSON.parse(serversRaw) as ServersFile;
      if (!Array.isArray(parsedServers.entries)) return false;
      if (!isSupportedVersion(parsedMeta.version) || !isSupportedVersion(parsedServers.version)) {
        return false;
      }
      if (!builtAtMatches(parsedMeta.builtAt, parsedServers.builtAt)) {
        return false;
      }

      const resolved = resolveVectorModel(parsedMeta);
      let vectors: Int8Array | null = null;
      let dimensions = 0;
      let loadedModel: VectorModelName | null = null;

      if (resolved) {
        const cachedBytes = await cache.getBytes(vectorCacheKey(resolved.model));
        const expectedBytes = parsedServers.entries.length * resolved.info.dimensions;
        if (cachedBytes && cachedBytes.byteLength === expectedBytes) {
          vectors = bytesToInt8Array(cachedBytes);
          dimensions = resolved.info.dimensions;
          loadedModel = resolved.model;
        }
      }

      index = new ServerSearchIndex(parsedServers.entries, vectors, dimensions || undefined);
      meta = parsedMeta;
      activeVectorModel = loadedModel;
      etag = cachedEtag?.trim() || null;
      const parsedChecked = cachedCheckedAt ? Number(cachedCheckedAt) : NaN;
      lastCheckedAt = Number.isFinite(parsedChecked) ? parsedChecked : null;
      return true;
    } catch {
      return false;
    }
  }

  function hydrateFromCache(): Promise<boolean> {
    hydrationPromise ??= doHydrateFromCache();
    return hydrationPromise;
  }

  async function downloadVectors(
    resolved: { model: VectorModelName; info: VectorModelInfo },
    entryCount: number,
  ): Promise<Int8Array> {
    const bytes = await fetchWithTimeout(`${baseUrl}/${resolved.info.file}`, {}, async (res) => {
      if (!res.ok) {
        throw new Error(`Failed to fetch vectors (${resolved.info.file}): ${res.status} ${res.statusText}`);
      }
      return new Uint8Array(await res.arrayBuffer());
    });
    const expected = entryCount * resolved.info.dimensions;
    if (bytes.byteLength !== expected) {
      throw new Error(
        `Vector file ${resolved.info.file} byte length mismatch: expected ${expected}, got ${bytes.byteLength}`,
      );
    }
    if (cache) {
      try {
        await cache.setBytes(vectorCacheKey(resolved.model), bytes);
      } catch {
        // Keep downloaded vectors in memory even if cache write fails.
      }
    }
    return bytesToInt8Array(bytes);
  }

  async function doRefresh(): Promise<RegistryIndexStatus> {
    await hydrateFromCache();

    const headers: Record<string, string> = { Accept: "application/json" };
    if (etag && index) {
      headers["If-None-Match"] = etag;
    }

    try {
      const { metaRes, nextMetaText } = await fetchWithTimeout(`${baseUrl}/meta.json`, { headers }, async (res) => ({
        metaRes: res,
        nextMetaText: res.ok ? await res.text() : "",
      }));

      if (metaRes.status === 304 && index && meta) {
        // Check if caller requested a vector model that wasn't cached yet.
        const resolved = resolveVectorModel(meta);
        if (resolved && activeVectorModel !== resolved.model) {
          const vectors = await downloadVectors(resolved, index.size);
          index = new ServerSearchIndex(index.entries, vectors, resolved.info.dimensions);
          activeVectorModel = resolved.model;
        }
        lastCheckedAt = Date.now();
        retryAfter = 0;
        if (cache) {
          try {
            await cache.setText(CACHE_KEY_CHECKED_AT, String(lastCheckedAt));
          } catch {
            // Non-fatal persistence error.
          }
        }
        return getStatus();
      }

      if (!metaRes.ok) {
        throw new Error(`Failed to fetch index meta.json: ${metaRes.status} ${metaRes.statusText}`);
      }

      const nextMeta = JSON.parse(nextMetaText) as IndexMeta;
      if (!isSupportedVersion(nextMeta.version)) {
        throw new Error(`Unsupported index meta version: ${String(nextMeta.version)}`);
      }
      const nextEtag = metaRes.headers.get("etag");
      const resolved = resolveVectorModel(nextMeta);

      // Skip re-downloading servers.json if builtAt is identical and we already hold it.
      if (index && meta && meta.builtAt && meta.builtAt === nextMeta.builtAt && index.size === nextMeta.serverCount) {
        if (resolved && activeVectorModel !== resolved.model) {
          const vectors = await downloadVectors(resolved, index.size);
          index = new ServerSearchIndex(index.entries, vectors, resolved.info.dimensions);
          activeVectorModel = resolved.model;
        }
        meta = nextMeta;
        etag = nextEtag;
        lastCheckedAt = Date.now();
        retryAfter = 0;
        if (cache) {
          try {
            await cache.setText(CACHE_KEY_META, nextMetaText);
            await Promise.all([
              nextEtag ? cache.setText(CACHE_KEY_ETAG, nextEtag) : Promise.resolve(),
              cache.setText(CACHE_KEY_CHECKED_AT, String(lastCheckedAt)),
            ]);
          } catch {
            // Non-fatal persistence error.
          }
        }
        return getStatus();
      }

      const serversFile = nextMeta.serversFile || "servers.json";
      const serversPromise = fetchWithTimeout(
        `${baseUrl}/${serversFile}`,
        { headers: { Accept: "application/json" } },
        async (res) => {
          if (!res.ok) {
            throw new Error(`Failed to fetch ${serversFile}: ${res.status} ${res.statusText}`);
          }
          return res.text();
        },
      );

      const vectorsPromise = resolved
        ? fetchWithTimeout(`${baseUrl}/${resolved.info.file}`, {}, async (res) => {
            if (!res.ok) {
              throw new Error(`Failed to fetch ${resolved.info.file}: ${res.status} ${res.statusText}`);
            }
            return new Uint8Array(await res.arrayBuffer());
          })
        : Promise.resolve<Uint8Array | null>(null);

      const [serversText, vectorBytes] = await Promise.all([serversPromise, vectorsPromise]);

      const parsedServers = JSON.parse(serversText) as ServersFile;
      if (!Array.isArray(parsedServers.entries)) {
        throw new Error(`Invalid ${serversFile}: missing entries array`);
      }
      if (!isSupportedVersion(parsedServers.version)) {
        throw new Error(`Unsupported ${serversFile} version: ${String(parsedServers.version)}`);
      }
      if (!builtAtMatches(nextMeta.builtAt, parsedServers.builtAt)) {
        throw new Error(
          `Snapshot mismatch between meta.json (${nextMeta.builtAt}) and ${serversFile} (${parsedServers.builtAt})`,
        );
      }

      let vectors: Int8Array | null = null;
      let dimensions = 0;
      let loadedModel: VectorModelName | null = null;

      if (resolved && vectorBytes) {
        const expected = parsedServers.entries.length * resolved.info.dimensions;
        if (vectorBytes.byteLength !== expected) {
          throw new Error(
            `Vector file ${resolved.info.file} byte length mismatch: expected ${expected}, got ${vectorBytes.byteLength}`,
          );
        }
        vectors = bytesToInt8Array(vectorBytes);
        dimensions = resolved.info.dimensions;
        loadedModel = resolved.model;
      }

      index = new ServerSearchIndex(parsedServers.entries, vectors, dimensions || undefined);
      meta = nextMeta;
      activeVectorModel = loadedModel;
      etag = nextEtag;
      lastCheckedAt = Date.now();
      retryAfter = 0;

      if (cache) {
        try {
          // Persist payloads first, then meta.json, then ETag/checkedAt last so a
          // partial write can never pair a new ETag with stale servers.json.
          const payloadWrites: Promise<void>[] = [cache.setText(CACHE_KEY_SERVERS, serversText)];
          if (loadedModel && vectorBytes) {
            payloadWrites.push(cache.setBytes(vectorCacheKey(loadedModel), vectorBytes));
          }
          await Promise.all(payloadWrites);
          await cache.setText(CACHE_KEY_META, nextMetaText);
          const metaWrites: Promise<void>[] = [cache.setText(CACHE_KEY_CHECKED_AT, String(lastCheckedAt))];
          if (nextEtag) {
            metaWrites.push(cache.setText(CACHE_KEY_ETAG, nextEtag));
          }
          await Promise.all(metaWrites);
        } catch {
          // Keep the freshly downloaded snapshot in memory even if disk persistence fails.
        }
      }

      return getStatus();
    } catch (error) {
      // Graceful fallback: keep the cached/in-memory snapshot when offline and back off.
      if (index) {
        retryAfter = Date.now() + failureBackoffMs;
        return getStatus();
      }
      throw error;
    }
  }

  async function refresh(): Promise<RegistryIndexStatus> {
    if (!inflightRefresh) {
      inflightRefresh = doRefresh().finally(() => {
        inflightRefresh = null;
      });
    }
    return inflightRefresh;
  }

  async function ensureLoaded(): Promise<ServerSearchIndex> {
    await hydrateFromCache();
    if (index && ((!isStale() && !needsVectors()) || Date.now() < retryAfter)) {
      return index;
    }
    await refresh();
    if (!index) {
      throw new Error("MCP Registry index failed to load");
    }
    return index;
  }

  async function resolveQueryVector(query: string, loadedIndex: ServerSearchIndex): Promise<Float32Array | null> {
    if (!embedQueryFn || !loadedIndex.hasVectors) return null;
    const key = query.toLowerCase();
    const cached = queryEmbeddings.get(key);
    if (cached) return cached;
    try {
      const raw = await embedQueryFn(query);
      if (!raw || raw.length !== loadedIndex.dimensions) return null;
      const unit = normalizeVector(raw);
      if (queryEmbeddings.size >= QUERY_EMBED_CACHE_MAX) {
        queryEmbeddings.clear();
      }
      queryEmbeddings.set(key, unit);
      return unit;
    } catch {
      // Keyword search still works cleanly if query embedding fails.
      return null;
    }
  }

  return {
    async load(): Promise<void> {
      await ensureLoaded();
    },

    refresh,

    async search(query?: string, opts: Omit<SearchOptions, "query"> = {}): Promise<SearchResult> {
      const loadedIndex = await ensureLoaded();
      const trimmed = query?.trim() ?? "";
      let queryVector = opts.queryVector;
      if (trimmed && queryVector === undefined && loadedIndex.hasVectors) {
        queryVector = await resolveQueryVector(trimmed, loadedIndex);
      }
      return loadedIndex.search({
        ...opts,
        query: trimmed,
        queryVector,
      });
    },

    async getByName(name: string): Promise<IndexedServerEntry | undefined> {
      const loadedIndex = await ensureLoaded();
      return loadedIndex.getByName(name);
    },

    async getIcons(names: readonly string[]): Promise<Map<string, string>> {
      const loadedIndex = await ensureLoaded();
      return loadedIndex.getIcons(names);
    },

    status: getStatus,
  };
}
