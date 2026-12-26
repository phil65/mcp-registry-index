import { getServerIcon } from "./quality.js";
import type { IndexedServerEntry, SearchHit, SearchOptions, SearchResult } from "./types.js";
import { dotInt8WithFloat32, normalizeVector } from "./vectors.js";

/**
 * Namespace words appearing in more than this fraction of servers are treated as
 * hosting/registry noise (`io`, `github`, `com`, etc.) rather than vendor names.
 */
export const NAMESPACE_WORD_MAX_SHARE = 0.005;

/** Reciprocal Rank Fusion constant. */
export const RRF_K = 60;

/** Quality nudge weight (a rank-1 RRF hit is 1/60 ≈ 0.0167). */
export const QUALITY_WEIGHT = 0.002;

/** Maximum candidates retained per ranking list before RRF fusion. */
const CANDIDATES = 200;

/** Maximum unique query words scored per search to avoid blocking on huge pasted queries. */
const MAX_QUERY_WORDS = 32;

/** Minimum cosine similarity required for a vector-only hit to enter RRF fusion. */
const MIN_SEMANTIC_SIMILARITY = 0.1;

/**
 * Weight of an exact match with the query without words like "mcp" and "server": a vendor (5) stays ahead of a
 * title that is the full query (3), and that one ahead of a short name (3 + 1).
 */
const CORE_WEIGHT = 0.7;

const GENERIC_NAME_WORDS = new Set(["mcp", "server"]);

/** Score of a query word at the start of another word, and inside of one. A whole word counts 1. */
const WORD_START_SCORE = 0.8;
const WORD_INSIDE_SCORE = 0.5;

/** Words up to this length are often part of others by chance ("aws" in "laws"), so inside of one they count less. */
const SHORT_WORD_LENGTH = 4;
const SHORT_WORD_INSIDE_SCORE = 0.1;

/** Weight of a query word in the description compared to one in the name or title. */
const DESCRIPTION_WEIGHT = 0.3;

/** Host labels in front of a vendor's domain: `com.figma.mcp` is Figma's. */
const HOST_LABELS = new Set(["api", "app", "mcp", "server", "www"]);

const QUERY_STOPWORDS = new Set([
  "a",
  "an",
  "and",
  "for",
  "in",
  "mcp",
  "me",
  "my",
  "of",
  "on",
  "server",
  "the",
  "to",
  "with",
]);

function splitWords(text: string): string[] {
  return text
    .toLowerCase()
    .split(/[^\p{L}\p{N}]+/u)
    .filter((w) => w.length >= 2);
}

/** Strip a simple trailing plural. */
function singular(word: string): string {
  return word.length > 4 && word.endsWith("s") ? word.slice(0, -1) : word;
}

/** The publisher, for a namespace like `com.figma.mcp` the label of the domain instead of the host. */
function vendorOf(entry: IndexedServerEntry): string {
  const labels = entry.namespace.toLowerCase().split(".");
  const isDomain = labels.length > 2 && !entry.namespace.startsWith("io.github.");
  return isDomain && HOST_LABELS.has(entry.publisher) ? labels.at(-2)! : entry.publisher;
}

/** What a query is about: "github" for "github mcp server". The query itself when nothing else is left. */
function queryCore(term: string): string {
  const words = term.split(/\s+/);
  return words.filter((w) => !QUERY_STOPWORDS.has(singular(w))).join(" ") || term;
}

interface QueryWord {
  /** As typed, in lower case. */
  word: string;
  /** Without a simple plural; for "redis" that is "redi", so only whole words count for it. */
  stem: string;
}

/** Tokenize a search query, stripping simple trailing plurals, deduplicating, and capping length. */
function queryWords(query: string): QueryWord[] {
  const raw = splitWords(query).map((word) => ({ word, stem: singular(word) }));
  const filtered = raw.filter(({ stem }) => !QUERY_STOPWORDS.has(stem));
  const source = filtered.length > 0 ? filtered : raw;
  const unique = new Map<string, QueryWord>();
  for (const w of source) {
    if (!unique.has(w.stem)) unique.set(w.stem, w);
    if (unique.size >= MAX_QUERY_WORDS) break;
  }
  return [...unique.values()];
}

/** Whether a letter or digit of a-z stands at `at`; scripts without spaces between words have no such borders. */
function isLatin(text: string, at: number): boolean {
  const c = text.charCodeAt(at);
  return (c >= 97 && c <= 122) || (c >= 48 && c <= 57);
}

/** How well `text` contains a query word: 1 for the word itself, less at the start or inside of another, or 0. */
function matchWord(text: string, { word, stem }: QueryWord): number {
  const inside = stem.length <= SHORT_WORD_LENGTH ? SHORT_WORD_INSIDE_SCORE : WORD_INSIDE_SCORE;
  let best = 0;
  for (let at = text.indexOf(stem); at >= 0; at = text.indexOf(stem, at + 1)) {
    if (isLatin(text, at - 1)) {
      best = Math.max(best, inside);
      continue;
    }
    const end = at + stem.length;
    if (!isLatin(text, end) || (text[end] === "s" && !isLatin(text, end + 1))) return 1;
    best = Math.max(best, text.startsWith(word, at) ? WORD_START_SCORE : inside);
  }
  return best;
}

/** Whether a package of the server talks over stdio, which is also assumed where the registry says nothing. */
export function hasStdioPackage(entry: IndexedServerEntry): boolean {
  if (!entry.hasPackages) return false;
  const packages = entry.server?.packages;
  if (!Array.isArray(packages) || packages.length === 0) return true;
  return packages.some((pkg) => {
    const type = pkg?.transport?.type;
    return typeof type !== "string" || type.trim() === "" || type.trim().toLowerCase() === "stdio";
  });
}

/** Lead of an entry whose name, namespace, vendor or title is `term`. */
function exactLead(t: IndexedText, term: string): number {
  return (
    (t.name === term ? 10 : 0) +
    (t.namespace === term ? 5 : 0) +
    (t.vendor === term ? 5 : 0) +
    (t.shortName === term || t.title === term ? 3 : 0) +
    (t.shortName.startsWith(term) ? 1 : 0)
  );
}

interface IndexedText {
  name: string;
  namespace: string;
  vendor: string;
  shortName: string;
  title: string;
  description: string;
  nameWords: ReadonlySet<string>;
}

/**
 * In-memory hybrid search index over MCP Registry entries.
 *
 * Combines exact publisher/name/title boosts, statistical namespace-noise
 * filtering, keyword matching, optional int8 cosine vector search via
 * Reciprocal Rank Fusion (`RRF_K = 60`), and metadata quality nudges.
 */
export class ServerSearchIndex {
  private readonly _entries: readonly IndexedServerEntry[];
  private readonly _vectors: Int8Array | null;
  private readonly _dimensions: number;
  private readonly _text: readonly IndexedText[];
  private readonly _byName: Map<string, IndexedServerEntry>;
  private readonly _commonNamespaceWords: ReadonlySet<string>;

  constructor(entries: readonly IndexedServerEntry[], vectors?: Int8Array | null, dimensions?: number) {
    this._entries = entries;

    if (vectors != null && entries.length > 0) {
      const inferred = dimensions ?? (vectors.length % entries.length === 0 ? vectors.length / entries.length : 0);
      if (!Number.isInteger(inferred) || inferred <= 0) {
        throw new Error(`Invalid vector dimensions for ${entries.length} entries and ${vectors.length} int8 values`);
      }
      if (vectors.length !== entries.length * inferred) {
        throw new Error(`Vector length mismatch: expected ${entries.length * inferred}, got ${vectors.length}`);
      }
      this._vectors = vectors;
      this._dimensions = inferred;
    } else {
      this._vectors = null;
      this._dimensions = dimensions ?? 0;
    }

    // Statistically identify common namespace tokens (e.g. "io", "github", "com")
    // so generic hosting prefixes do not pollute vendor/name matching.
    const nsWordSets = entries.map((e) => new Set(splitWords(e.namespace)));
    const nsCounts = new Map<string, number>();
    for (const words of nsWordSets) {
      for (const word of words) {
        nsCounts.set(word, (nsCounts.get(word) ?? 0) + 1);
      }
    }
    const commonThreshold = Math.max(1, NAMESPACE_WORD_MAX_SHARE * entries.length);
    const common = new Set<string>();
    for (const [word, count] of nsCounts) {
      if (count > commonThreshold) common.add(word);
    }
    this._commonNamespaceWords = common;

    this._byName = new Map();
    this._text = entries.map((entry, idx) => {
      this._byName.set(entry.name, entry);
      const nameWords = new Set<string>();
      for (const word of splitWords(entry.shortName)) {
        if (!GENERIC_NAME_WORDS.has(word)) nameWords.add(word);
      }
      for (const word of nsWordSets[idx]!) {
        if (!common.has(word)) nameWords.add(word);
      }
      return {
        name: entry.name.toLowerCase(),
        namespace: entry.namespace.toLowerCase(),
        vendor: vendorOf(entry),
        shortName: entry.shortName.toLowerCase(),
        title: (entry.title ?? "").toLowerCase(),
        description: entry.description.toLowerCase(),
        nameWords,
      };
    });
  }

  get entries(): readonly IndexedServerEntry[] {
    return this._entries;
  }

  get size(): number {
    return this._entries.length;
  }

  get hasVectors(): boolean {
    return this._vectors !== null && this._dimensions > 0;
  }

  get dimensions(): number {
    return this._dimensions;
  }

  /** Namespace words filtered out as common hosting/registry noise. */
  get commonNamespaceWords(): ReadonlySet<string> {
    return this._commonNamespaceWords;
  }

  /** Look up an indexed server by its full reverse-DNS name. */
  getByName(name: string): IndexedServerEntry | undefined {
    return this._byName.get(name);
  }

  /** Resolve HTTPS icon URLs for a list of server names present in the index. */
  getIcons(names: readonly string[]): Map<string, string> {
    const icons = new Map<string, string>();
    for (const name of names) {
      const entry = this._byName.get(name);
      if (!entry) continue;
      const src = getServerIcon(entry.server);
      if (src) icons.set(name, src);
    }
    return icons;
  }

  /** Search and filter indexed servers. */
  search(options: SearchOptions = {}): SearchResult {
    const limit = Math.max(0, options.limit ?? 30);
    const offset = Math.max(0, options.offset ?? 0);
    const query = options.query?.trim() ?? "";
    const transportFilter = options.transport?.trim().toLowerCase() || null;
    const packageTypeFilter = options.packageType?.trim().toLowerCase() || null;

    // 1. Apply structural filters up front so pagination/totals stay exact.
    const eligible: number[] = [];
    for (let i = 0; i < this._entries.length; i++) {
      const entry = this._entries[i]!;
      if (options.remoteOnly && !entry.hasRemote) continue;
      if (options.stdioOnly && !hasStdioPackage(entry)) continue;
      if (transportFilter) {
        const matchesTransport =
          transportFilter === "stdio" ? hasStdioPackage(entry) : entry.remoteTypes.includes(transportFilter);
        if (!matchesTransport) continue;
      }
      if (packageTypeFilter && !entry.packageTypes.includes(packageTypeFilter)) {
        continue;
      }
      eligible.push(i);
    }

    let ranked: { i: number; score: number }[];

    if (!query) {
      // No query: sort by quality desc, then updatedAt desc, then name asc.
      eligible.sort((a, b) => {
        const ea = this._entries[a]!;
        const eb = this._entries[b]!;
        return eb.quality - ea.quality || eb.updatedAt.localeCompare(ea.updatedAt) || ea.name.localeCompare(eb.name);
      });
      ranked = eligible.map((i) => ({ i, score: this._entries[i]!.quality }));
    } else {
      const term = query.toLowerCase();
      const core = queryCore(term);
      const words = queryWords(query);
      const exactBoost = new Map<number, number>();
      const keyword: { i: number; score: number }[] = [];

      for (const i of eligible) {
        const t = this._text[i]!;
        let boost = exactLead(t, term);
        if (core !== term) boost = Math.max(boost, CORE_WEIGHT * exactLead(t, core));

        let score = boost;
        for (const word of words) {
          let match = t.nameWords.has(word.word) || t.nameWords.has(word.stem) ? 1 : matchWord(t.shortName, word);
          if (match < 1) match = Math.max(match, matchWord(t.title, word));
          if (match < DESCRIPTION_WEIGHT) {
            match = Math.max(match, DESCRIPTION_WEIGHT * matchWord(t.description, word));
          }
          score += match;
        }
        if (score > 0) {
          keyword.push({ i, score });
          if (boost > 0) exactBoost.set(i, boost);
        }
      }

      keyword.sort((a, b) => b.score - a.score || this._entries[b.i]!.quality - this._entries[a.i]!.quality);

      // Optional semantic vector ranking over quantized int8 embeddings.
      const semantic: number[] = [];
      if (
        options.queryVector &&
        this._vectors &&
        this._dimensions > 0 &&
        options.queryVector.length === this._dimensions
      ) {
        const unitQuery = normalizeVector(options.queryVector);
        const scored: { i: number; sim: number }[] = [];
        for (let k = 0; k < eligible.length; k++) {
          const i = eligible[k]!;
          const sim = dotInt8WithFloat32(this._vectors, i * this._dimensions, unitQuery);
          if (sim > MIN_SEMANTIC_SIMILARITY) {
            scored.push({ i, sim });
          }
        }
        scored.sort((a, b) => b.sim - a.sim);
        const topK = Math.min(CANDIDATES, scored.length);
        for (let k = 0; k < topK; k++) {
          semantic.push(scored[k]!.i);
        }
      }

      // Reciprocal Rank Fusion + exact publisher/name/title lead + quality nudge.
      const fused = new Map<number, number>();
      const topKeyword = Math.min(CANDIDATES, keyword.length);
      for (let rank = 0; rank < topKeyword; rank++) {
        const { i } = keyword[rank]!;
        fused.set(i, (fused.get(i) ?? 0) + 1 / (RRF_K + rank) + (exactBoost.get(i) ?? 0));
      }
      for (let rank = 0; rank < semantic.length; rank++) {
        const i = semantic[rank]!;
        fused.set(i, (fused.get(i) ?? 0) + 1 / (RRF_K + rank));
      }
      for (const [i, score] of fused) {
        fused.set(i, score + this._entries[i]!.quality * QUALITY_WEIGHT);
      }

      ranked = [...fused.entries()]
        .map(([i, score]) => ({ i, score }))
        .sort(
          (a, b) => b.score - a.score || this._entries[b.i]!.updatedAt.localeCompare(this._entries[a.i]!.updatedAt),
        );
      // The remaining keyword matches follow in keyword order; their scores stay below the last fused one.
      const lastFused = ranked.at(-1)?.score ?? 0;
      for (let rank = topKeyword; rank < keyword.length; rank++) {
        const { i } = keyword[rank]!;
        if (!fused.has(i)) ranked.push({ i, score: (lastFused * CANDIDATES) / (rank + 1) });
      }
    }

    const page = ranked.slice(offset, offset + limit);
    const hits: SearchHit[] = page.map(({ i, score }) => {
      const entry = this._entries[i]!;
      return { entry, server: entry.server, score };
    });

    return {
      entries: hits.map((h) => h.entry),
      servers: hits.map((h) => h.server),
      hits,
      total: ranked.length,
      nextOffset: ranked.length > offset + limit ? offset + limit : undefined,
    };
  }
}
