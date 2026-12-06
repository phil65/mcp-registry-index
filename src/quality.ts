import type {
  IndexedServerEntry,
  RegistryRemote,
  RegistryServer,
  RegistryServerEntry,
} from "./types.js";

/** Remote transports MCP clients can connect to directly over HTTP(S). */
export const SUPPORTED_REMOTE_TYPES: ReadonlySet<string> = new Set([
  "streamable-http",
  "sse",
]);

/** Namespaces with more entries than this are bulk-generated spam/wrappers. */
export const DEFAULT_BULK_PUBLISHER_LIMIT = 50;

/** Remote hosts referenced by more entries than this are multi-tenant wrapper farms (e.g. Apify). */
export const DEFAULT_BULK_HOST_LIMIT = 150;

/** Free hosting tiers where anyone can deploy throwaway servers: weak quality signal. */
export const FREE_HOSTS: readonly string[] = [
  "workers.dev",
  "vercel.app",
  "onrender.com",
  "railway.app",
  "ngrok-free.app",
  "ngrok.app",
  "herokuapp.com",
  "fly.dev",
  "netlify.app",
  "replit.app",
  "glitch.me",
  "deno.dev",
  "pages.dev",
];

function hostOf(url: string): string {
  try {
    return new URL(url).hostname.toLowerCase();
  } catch {
    return "";
  }
}

/** Remote endpoints of a server that MCP HTTP clients can connect to. */
export function getConnectableRemotes(server: RegistryServer): RegistryRemote[] {
  return (server.remotes ?? []).filter(
    (remote) =>
      typeof remote?.type === "string" &&
      typeof remote?.url === "string" &&
      SUPPORTED_REMOTE_TYPES.has(remote.type.toLowerCase()),
  );
}

/**
 * Headers a remote declares, as a `name -> prefilled value` map for forms/editors.
 * Values the registry provides (`value` or `default`) are prefilled; the rest stay empty.
 */
export function getRemoteHeaderTemplate(
  remote: RegistryRemote,
): Record<string, string> {
  return Object.fromEntries(
    (remote.headers ?? []).map((header) => [
      header.name,
      header.value ?? header.default ?? "",
    ]),
  );
}

/** Headers a remote requires from the user (required with neither fixed value nor default). */
export function remoteRequiredHeaders(remote: RegistryRemote): string[] {
  return (remote.headers ?? [])
    .filter((header) => header.isRequired && !header.value && !header.default)
    .map((header) => header.name);
}

/** Display name: the server's title, or the last segment of its reverse-DNS name. */
export function getServerDisplayName(server: RegistryServer): string {
  return server.title || server.name.split("/").pop() || server.name;
}

/** Best icon URL, preferring an HTTPS icon source. */
export function getServerIcon(server: RegistryServer): string | undefined {
  return server.icons?.find(
    (icon) => typeof icon?.src === "string" && icon.src.startsWith("https://"),
  )?.src;
}

/** Unique lowercased package registry types (e.g. `npm`, `pypi`, `oci`, `nuget`, `mcpb`). */
export function getPackageTypes(server: RegistryServer): string[] {
  const seen = new Set<string>();
  for (const pkg of server.packages ?? []) {
    if (!pkg || typeof pkg !== "object") continue;
    const raw =
      typeof pkg.registryType === "string"
        ? pkg.registryType
        : typeof pkg["registry_type"] === "string"
          ? (pkg["registry_type"] as string)
          : typeof pkg["registryName"] === "string"
            ? (pkg["registryName"] as string)
            : "";
    const normalized = raw.trim().toLowerCase();
    if (normalized) seen.add(normalized);
  }
  return [...seen];
}

/**
 * Heuristic quality score from metadata available in the official MCP Registry
 * (which does not publish download counts or ratings):
 * - Verified own-domain hosting: +2
 * - Icon: +0.5
 * - Source repository URL: +0.5
 * - Human-readable title: +0.5
 * - Free-tier throwaway host: -1
 */
export function qualityOf(server: RegistryServer, namespace: string): number {
  const hosts = getConnectableRemotes(server)
    .map((remote) => hostOf(remote.url))
    .filter(Boolean);

  // A reverse-DNS namespace other than io.github.* represents a domain verified by the publisher.
  const domain =
    namespace.startsWith("io.github.") || !namespace.includes(".")
      ? null
      : namespace.split(".").reverse().join(".").toLowerCase();

  const ownHosted =
    !!domain && hosts.some((h) => h === domain || h.endsWith(`.${domain}`));
  const freeHosted = hosts.some((h) =>
    FREE_HOSTS.some((f) => h === f || h.endsWith(`.${f}`)),
  );

  return (
    (ownHosted ? 2 : 0) +
    (server.icons?.length ? 0.5 : 0) +
    (server.repository?.url ? 0.5 : 0) +
    (server.title ? 0.5 : 0) -
    (freeHosted ? 1 : 0)
  );
}

/** Canonical text embedded for semantic search (computed lazily when omitted from wire JSON). */
export function getEmbedText(entry: {
  title?: string | null;
  shortName: string;
  description: string;
  embedText?: string;
}): string {
  if (entry.embedText) return entry.embedText;
  return [entry.title, entry.shortName.replace(/[-_.]/g, " "), entry.description]
    .filter(Boolean)
    .join(". ")
    .slice(0, 2000);
}

/** Strips redundant schema/metadata bloat from raw registry server records to keep `servers.json` compact. */
function slimServer(raw: RegistryServer): RegistryServer {
  const out: RegistryServer = { name: raw.name };
  if (raw.title) out.title = raw.title;
  if (raw.description) out.description = raw.description;
  if (raw.version) out.version = raw.version;
  if (raw.websiteUrl) out.websiteUrl = raw.websiteUrl;
  if (Array.isArray(raw.icons) && raw.icons.length > 0) {
    const httpsIcons = raw.icons
      .filter((ic) => typeof ic?.src === "string" && ic.src.startsWith("https://"))
      .slice(0, 2)
      .map((ic) => ({ src: ic.src, ...(ic.mimeType ? { mimeType: ic.mimeType } : {}) }));
    if (httpsIcons.length > 0) out.icons = httpsIcons;
  }
  if (raw.repository?.url) {
    out.repository = {
      url: raw.repository.url,
      ...(raw.repository.source ? { source: raw.repository.source } : {}),
    };
  }
  const remotes = getConnectableRemotes(raw);
  if (remotes.length > 0) {
    out.remotes = remotes.map((r) => ({
      type: r.type,
      url: r.url,
      ...(Array.isArray(r.headers) && r.headers.length > 0
        ? {
            headers: r.headers.map((h) => ({
              name: h.name,
              ...(h.isRequired ? { isRequired: true } : {}),
              ...(h.isSecret ? { isSecret: true } : {}),
              ...(h.default !== undefined ? { default: h.default } : {}),
              ...(h.value !== undefined ? { value: h.value } : {}),
            })),
          }
        : {}),
    }));
  }
  if (Array.isArray(raw.packages) && raw.packages.length > 0) {
    out.packages = raw.packages.slice(0, 4).map((p) => ({
      ...(p.registryType ? { registryType: p.registryType } : {}),
      ...(p.identifier ? { identifier: p.identifier } : {}),
      ...(p.version ? { version: p.version } : {}),
      ...(p.runtimeHint ? { runtimeHint: p.runtimeHint } : {}),
      ...(p.transport?.type ? { transport: { type: p.transport.type } } : {}),
    }));
  }
  return out;
}

/**
 * Convert a raw official MCP Registry entry into an `IndexedServerEntry`, or
 * return `null` if it is inactive, non-latest, or exposes neither connectable
 * remotes nor installable packages.
 */
export function toIndexedEntry(
  entry: RegistryServerEntry,
): IndexedServerEntry | null {
  const meta = entry._meta?.["io.modelcontextprotocol.registry/official"];
  if (meta?.status && meta.status !== "active") return null;
  if (meta?.isLatest === false) return null;

  const rawServer = entry.server;
  if (!rawServer || typeof rawServer.name !== "string" || !rawServer.name.trim()) {
    return null;
  }

  const connectableRemotes = getConnectableRemotes(rawServer);
  const remoteTypes = [
    ...new Set(connectableRemotes.map((r) => r.type.toLowerCase())),
  ];
  const hasRemote = remoteTypes.length > 0;

  const packages = Array.isArray(rawServer.packages) ? rawServer.packages : [];
  const hasPackages = packages.length > 0;
  const packageTypes = getPackageTypes(rawServer);

  if (!hasRemote && !hasPackages) return null;

  const slash = rawServer.name.indexOf("/");
  const namespace = slash === -1 ? rawServer.name : rawServer.name.slice(0, slash);
  const shortName = slash === -1 ? rawServer.name : rawServer.name.slice(slash + 1);
  const description = typeof rawServer.description === "string" ? rawServer.description : "";

  const server = slimServer(rawServer);

  return {
    name: server.name,
    title: server.title ?? null,
    description,
    shortName,
    publisher: (namespace.split(".").pop() ?? namespace).toLowerCase(),
    namespace,
    quality: qualityOf(server, namespace),
    updatedAt: meta?.updatedAt ?? meta?.publishedAt ?? new Date(0).toISOString(),
    hasRemote,
    hasPackages,
    remoteTypes,
    packageTypes,
    server,
  };
}

/**
 * Remove entries from bulk publishers (namespaces publishing more than `limit`
 * servers — typically auto-generated wrappers or spam farms).
 */
export function withoutBulkPublishers<T extends { namespace: string }>(
  entries: readonly T[],
  limit = DEFAULT_BULK_PUBLISHER_LIMIT,
): T[] {
  const perNamespace = new Map<string, number>();
  for (const entry of entries) {
    perNamespace.set(entry.namespace, (perNamespace.get(entry.namespace) ?? 0) + 1);
  }
  return entries.filter(
    (entry) => (perNamespace.get(entry.namespace) ?? 0) <= limit,
  );
}

/**
 * Remove entries pointing to multi-tenant wrapper hosts referenced by more than `limit`
 * distinct entries (e.g. auto-generated actor/API proxy farms across many `io.github.*` namespaces).
 */
export function withoutBulkRemoteHosts<T extends { server: RegistryServer }>(
  entries: readonly T[],
  limit = DEFAULT_BULK_HOST_LIMIT,
): T[] {
  const perHost = new Map<string, number>();
  for (const entry of entries) {
    const hosts = new Set(
      getConnectableRemotes(entry.server)
        .map((r) => hostOf(r.url))
        .filter(Boolean),
    );
    for (const h of hosts) {
      perHost.set(h, (perHost.get(h) ?? 0) + 1);
    }
  }
  return entries.filter((entry) => {
    const remotes = getConnectableRemotes(entry.server);
    if (remotes.length === 0) return true;
    return !remotes.every((r) => {
      const h = hostOf(r.url);
      return h !== "" && (perHost.get(h) ?? 0) > limit;
    });
  });
}
