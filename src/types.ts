/** Input variable descriptor used inside templated headers, URLs, or env vars. */
export interface RegistryInputVariable {
  description?: string;
  isRequired?: boolean;
  isSecret?: boolean;
  default?: string;
  value?: string;
  choices?: string[];
  [key: string]: unknown;
}

/** Header definition declared by an MCP Registry remote endpoint. */
export interface RegistryHeader {
  name: string;
  description?: string;
  isRequired?: boolean;
  isSecret?: boolean;
  default?: string;
  value?: string;
  choices?: string[];
  variables?: Record<string, RegistryInputVariable>;
  [key: string]: unknown;
}

/** Remote endpoint entry in the official MCP Registry. */
export interface RegistryRemote {
  type: string;
  url: string;
  headers?: RegistryHeader[];
  variables?: Record<string, RegistryInputVariable>;
  [key: string]: unknown;
}

/** Package transport metadata (e.g. stdio or streamable-http). */
export interface RegistryPackageTransport {
  type?: string;
  url?: string;
  headers?: RegistryHeader[];
  variables?: Record<string, RegistryInputVariable>;
  [key: string]: unknown;
}

/** Installable package entry in the official MCP Registry (npm, pypi, oci, nuget, mcpb, ...). */
export interface RegistryPackage {
  registryType?: string;
  identifier?: string;
  version?: string;
  runtimeHint?: string;
  fileSha256?: string;
  transport?: RegistryPackageTransport;
  environmentVariables?: RegistryHeader[];
  packageArguments?: unknown[];
  runtimeArguments?: unknown[];
  [key: string]: unknown;
}

/** Icon descriptor attached to a registry server. */
export interface RegistryIcon {
  src: string;
  mimeType?: string;
  sizes?: string[];
  theme?: string;
  [key: string]: unknown;
}

/** Source repository metadata for a registry server. */
export interface RegistryRepository {
  url?: string;
  source?: string;
  id?: string;
  subfolder?: string;
  [key: string]: unknown;
}

/** Server record from the official MCP Registry API (`v0.1`). */
export interface RegistryServer {
  name: string;
  title?: string;
  description?: string;
  version?: string;
  websiteUrl?: string;
  icons?: RegistryIcon[];
  repository?: RegistryRepository;
  remotes?: RegistryRemote[];
  packages?: RegistryPackage[];
  [key: string]: unknown;
}

/** Official MCP Registry envelope metadata. */
export interface RegistryOfficialMeta {
  status?: string;
  publishedAt?: string;
  updatedAt?: string;
  isLatest?: boolean;
  [key: string]: unknown;
}

/** Raw server wrapper returned by `/v0.1/servers`. */
export interface RegistryServerEntry {
  server: RegistryServer;
  _meta?: {
    "io.modelcontextprotocol.registry/official"?: RegistryOfficialMeta;
    [key: string]: unknown;
  };
}

/** Enriched server record stored in `servers.json` and searched by `ServerSearchIndex`. */
export interface IndexedServerEntry {
  name: string;
  title: string | null;
  description: string;
  /** The segment after the reverse-DNS namespace (e.g. `github-mcp-server`). */
  shortName: string;
  /** Last segment of the namespace, typically the vendor/publisher (e.g. `notion`). */
  publisher: string;
  /** Reverse-DNS namespace before `/` (e.g. `com.notion`). */
  namespace: string;
  /** Heuristic quality score derived from registry metadata. */
  quality: number;
  /** ISO-8601 timestamp from `updatedAt` or `publishedAt`. */
  updatedAt: string;
  /** Canonical text used to compute semantic embeddings (optional on wire; derived via `getEmbedText`). */
  embedText?: string;
  /** True when the server exposes at least one connectable remote (`streamable-http` or `sse`). */
  hasRemote: boolean;
  /** True when the server declares at least one installable package (stdio / local). */
  hasPackages: boolean;
  /** Lowercased unique connectable remote transport types (e.g. `["streamable-http"]`). */
  remoteTypes: string[];
  /** Lowercased unique package registry types (e.g. `["npm", "pypi"]`). */
  packageTypes: string[];
  /** Original registry server record. */
  server: RegistryServer;
}

/** Supported precomputed int8 embedding vector models published alongside the index. */
export type VectorModelName = "potion-256" | "openai-256";

/** Metadata describing a published binary int8 vector matrix. */
export interface VectorModelInfo {
  file: string;
  dimensions: number;
  dtype: "int8";
  modelId: string;
  byteLength: number;
  sha256?: string;
}

/** Top-level manifest published at `meta.json`. */
export interface IndexMeta {
  version: number;
  builtAt: string;
  serverCount: number;
  remoteCount: number;
  packageCount: number;
  bulkRemoved: number;
  serversFile: string;
  vectors: Partial<Record<VectorModelName, VectorModelInfo>>;
}

/** Payload published at `servers.json`. */
export interface ServersFile {
  version: number;
  builtAt: string;
  entries: IndexedServerEntry[];
}

/** Parameters for `ServerSearchIndex.search`. */
export interface SearchOptions {
  query?: string;
  queryVector?: Float32Array | readonly number[] | null;
  remoteOnly?: boolean;
  stdioOnly?: boolean;
  transport?: string;
  packageType?: string;
  limit?: number;
  offset?: number;
}

/** Single ranked search hit. */
export interface SearchHit {
  entry: IndexedServerEntry;
  server: RegistryServer;
  score: number;
}

/** Paginated search result. */
export interface SearchResult {
  entries: IndexedServerEntry[];
  servers: RegistryServer[];
  hits: SearchHit[];
  total: number;
  nextOffset?: number;
}

/** Pluggable persistence adapter (e.g. filesystem in Node, IndexedDB/Cache API in browsers). */
export interface CacheAdapter {
  getText(key: string): Promise<string | null>;
  setText(key: string, value: string): Promise<void>;
  getBytes(key: string): Promise<Uint8Array | null>;
  setBytes(key: string, value: Uint8Array): Promise<void>;
}

/** Minimal Fetch API signature so custom/mocked fetch implementations work cleanly. */
export type FetchLike = (input: string | URL | Request, init?: RequestInit) => Promise<Response>;

/** Options for `createRegistryIndex`. */
export interface RegistryIndexOptions {
  /** Base URL where `meta.json`, `servers.json`, and vector files are hosted. */
  baseUrl?: string;
  /**
   * Precomputed vector model to download alongside `servers.json`.
   * Defaults to `null` (keyword-only) unless `embedQuery` is provided, in which
   * case the client automatically picks an available model (`openai-256` then `potion-256`).
   */
  vectorModel?: VectorModelName | null;
  /** Optional query embedding function for hybrid semantic + keyword search. */
  embedQuery?: (query: string) => Promise<Float32Array | number[] | null>;
  /** Maximum age (ms) before `load()` checks `meta.json` with `If-None-Match`. Default: 24h. */
  maxAgeMs?: number;
  /** Give a request up when no data arrives for this long (ms); 0 turns it off. Default: 15s. */
  fetchTimeoutMs?: number;
  /** Backoff (ms) after a failed refresh before automatic refreshes retry. Default: 5m. */
  failureBackoffMs?: number;
  /** Optional persistent cache adapter (see `mcp-registry-index/node` for `createFsCache`). */
  cache?: CacheAdapter;
  /** Custom `fetch` implementation. Defaults to global `fetch`. */
  fetch?: FetchLike;
}

/** Diagnostic status snapshot returned by `client.status()`. */
export interface RegistryIndexStatus {
  loaded: boolean;
  stale: boolean;
  builtAt: string | null;
  lastCheckedAt: number | null;
  etag: string | null;
  serverCount: number;
  vectorModel: VectorModelName | null;
  hasVectors: boolean;
}

/** High-level client returned by `createRegistryIndex`. */
export interface RegistryIndexClient {
  /** Ensure the index is loaded (from memory, cache, or remote), refreshing if stale. */
  load(): Promise<void>;
  /** Force a conditional refresh (`If-None-Match`) against `meta.json`. */
  refresh(): Promise<RegistryIndexStatus>;
  /** Search servers with optional filters and hybrid vector fusion. */
  search(query?: string, options?: Omit<SearchOptions, "query">): Promise<SearchResult>;
  /** Look up an indexed server by its full reverse-DNS name. */
  getByName(name: string): Promise<IndexedServerEntry | undefined>;
  /** Resolve HTTPS icon URLs for a list of server names. */
  getIcons(names: readonly string[]): Promise<Map<string, string>>;
  /** Synchronous status snapshot of the client. */
  status(): RegistryIndexStatus;
}
