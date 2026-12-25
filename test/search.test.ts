import { describe, expect, test } from "bun:test";
import { ServerSearchIndex, toIndexedEntry, type IndexedServerEntry, type RegistryServerEntry } from "../src/index.js";

function makeEntry(overrides: {
  name: string;
  title?: string;
  description?: string;
  remotes?: { type: string; url: string }[];
  packages?: { registryType: string; identifier: string; transport?: { type: string } }[];
  updatedAt?: string;
}): IndexedServerEntry {
  const raw: RegistryServerEntry = {
    server: {
      name: overrides.name,
      title: overrides.title,
      description: overrides.description ?? "",
      remotes: overrides.remotes,
      packages: overrides.packages,
    },
    _meta: {
      "io.modelcontextprotocol.registry/official": {
        status: "active",
        isLatest: true,
        updatedAt: overrides.updatedAt ?? "2026-06-01T00:00:00.000Z",
      },
    },
  };
  return toIndexedEntry(raw)!;
}

describe("issue #6: exact full registry name and namespace search", () => {
  test("ranks exact registry name first even when shortName is generic 'mcp' and 'com' is a common namespace word", () => {
    const entries: IndexedServerEntry[] = [];
    for (let i = 0; i < 250; i++) {
      entries.push(
        makeEntry({
          name: `com.comment${i}/comment-notion-${i}`,
          title: `Comment Notion ${i}`,
          description: "Compare common comments and notion docs",
          remotes: [{ type: "streamable-http", url: `https://comment${i}.com/mcp` }],
        }),
      );
    }
    entries.push(
      makeEntry({
        name: "com.notion/mcp",
        title: "Notion",
        description: "Workspace docs",
        remotes: [{ type: "streamable-http", url: "https://mcp.notion.com/mcp" }],
      }),
    );

    const index = new ServerSearchIndex(entries);

    const byFullName = index.search({ query: "com.notion/mcp" });
    expect(byFullName.entries[0]?.name).toBe("com.notion/mcp");

    const byNamespace = index.search({ query: "com.notion" });
    expect(byNamespace.entries[0]?.name).toBe("com.notion/mcp");
  });
});

describe("issue #10: full totals/paging past 200 and accurate stdio filtering", () => {
  test("reports exact total and paginates beyond 200 keyword matches", () => {
    const entries: IndexedServerEntry[] = [];
    for (let i = 0; i < 260; i++) {
      entries.push(
        makeEntry({
          name: `org.mail${i}/email-tool-${i}`,
          title: `Email Tool ${i}`,
          description: "Send and receive email messages",
          packages: [{ registryType: "npm", identifier: `email-${i}`, transport: { type: "stdio" } }],
        }),
      );
    }

    const index = new ServerSearchIndex(entries);
    const page1 = index.search({ query: "email", limit: 150, offset: 0 });
    expect(page1.total).toBe(260);
    expect(page1.entries).toHaveLength(150);
    expect(page1.nextOffset).toBe(150);

    const page2 = index.search({ query: "email", limit: 150, offset: 150 });
    expect(page2.total).toBe(260);
    expect(page2.entries).toHaveLength(110);
    expect(page2.nextOffset).toBeUndefined();

    // Entries past the first 200 keep falling scores, also when their quality is better.
    const mixed = entries.map((entry, i) => ({ ...entry, title: i % 2 ? entry.title : null, quality: i % 4 }));
    const scores = new ServerSearchIndex(mixed).search({ query: "email tool", limit: 260 }).hits.map((h) => h.score);
    expect(scores).toEqual([...scores].sort((x, y) => y - x));
  });

  test("stdioOnly and transport: 'stdio' exclude packages whose transport is not stdio", () => {
    const entries = [
      makeEntry({
        name: "ai.sosumi/sosumi",
        packages: [{ registryType: "npm", identifier: "sosumi", transport: { type: "streamable-http" } }],
      }),
      makeEntry({
        name: "com.example/stdio-srv",
        packages: [{ registryType: "npm", identifier: "stdio-srv", transport: { type: "stdio" } }],
      }),
      makeEntry({
        name: "com.example/mixed-srv",
        packages: [
          { registryType: "npm", identifier: "mixed-http", transport: { type: "streamable-http" } },
          { registryType: "pypi", identifier: "mixed-stdio", transport: { type: "stdio" } },
        ],
      }),
    ];

    const index = new ServerSearchIndex(entries);
    const stdioOnlyNames = index
      .search({ stdioOnly: true })
      .entries.map((e) => e.name)
      .sort();
    expect(stdioOnlyNames).toEqual(["com.example/mixed-srv", "com.example/stdio-srv"]);

    const transportStdioNames = index
      .search({ transport: "stdio" })
      .entries.map((e) => e.name)
      .sort();
    expect(transportStdioNames).toEqual(["com.example/mixed-srv", "com.example/stdio-srv"]);
  });
});

describe("issue #14: query word deduplication and cap", () => {
  test("repeated words do not inflate score or multiply work, and words past the cap are ignored", () => {
    const target = makeEntry({
      name: "com.example/needle",
      title: "Needle",
      description: "Contains needle token",
      packages: [{ registryType: "npm", identifier: "needle", transport: { type: "stdio" } }],
    });
    const decoy = makeEntry({
      name: "com.example/other",
      title: "Other",
      description: "Contains alpha token",
      packages: [{ registryType: "npm", identifier: "other", transport: { type: "stdio" } }],
    });
    const index = new ServerSearchIndex([target, decoy]);

    // Repeating "alpha" 50 times must NOT outrank a query with "alpha" once when scoring against "needle"
    const repeated = `${Array(50).fill("alpha").join(" ")} needle`;
    const once = "alpha needle";
    const resRepeated = index.search({ query: repeated });
    const resOnce = index.search({ query: once });
    expect(resRepeated.entries.map((e) => e.name)).toEqual(resOnce.entries.map((e) => e.name));

    // A word placed after 40 distinct words is beyond the 32-word cap and does not match
    const prefix = Array.from({ length: 40 }, (_, i) => `filler${i}`).join(" ");
    const cappedRes = index.search({ query: `${prefix} needle` });
    expect(cappedRes.entries).toHaveLength(0);
  });
});

describe("finding a vendor's own server", () => {
  const packages = [{ registryType: "npm", identifier: "x", transport: { type: "stdio" } }];
  const entries = [
    ...["a", "b", "c"].map((user) =>
      makeEntry({
        name: `io.github.${user}/github-mcp-server`,
        title: "GitHub MCP Server",
        description: "GitHub from user " + user,
        remotes: [{ type: "streamable-http", url: `https://${user}.example.com/mcp` }],
      }),
    ),
    makeEntry({ name: "io.github.github/github-mcp-server", description: "Repos and issues", packages }),
    ...["a", "b", "c"].map((user) =>
      makeEntry({
        name: `com.${user}/figma`,
        title: "Figma",
        remotes: [{ type: "streamable-http", url: `https://mcp.${user}.com/mcp` }],
      }),
    ),
    makeEntry({ name: "com.figma.mcp/mcp", description: "Design files", packages }),
    makeEntry({ name: "io.github.mcp/other", description: "A user called mcp", packages }),
  ];
  const index = new ServerSearchIndex(entries);
  const first = (query: string) => index.search({ query }).entries[0]?.name;

  test("words like 'mcp' and 'server' do not hide the vendor", () => {
    for (const query of ["github", "GitHub MCP", "github mcp server", "mcp servers for github"]) {
      expect(first(query)).toBe("io.github.github/github-mcp-server");
    }
    // A name that is the whole query still leads
    expect(first("io.github.a/github-mcp-server")).toBe("io.github.a/github-mcp-server");
    expect(index.search({ query: "mcp server" }).total).toBeGreaterThan(0);
  });

  test("the vendor of a host like mcp.figma.com is its domain", () => {
    for (const query of ["figma", "figma mcp"]) expect(first(query)).toBe("com.figma.mcp/mcp");
    expect(first("mcp")).toBe("io.github.mcp/other");
  });
});

describe("query words in names, titles and descriptions", () => {
  const packages = [{ registryType: "npm", identifier: "x", transport: { type: "stdio" } }];
  /** The names found, in order; all entries have the same quality, which would move neighbours otherwise. */
  const names = (query: string, ...entries: IndexedServerEntry[]) =>
    new ServerSearchIndex(entries.map((e) => ({ ...e, quality: 1 }))).search({ query }).entries.map((e) => e.name);

  test("a word counts more than the same letters inside another word", () => {
    const laws = makeEntry({ name: "com.a/homeschool-laws", title: "Homeschool Laws", packages });
    const groups = makeEntry({ name: "com.b/groups", title: "User groups", packages });
    const lambda = makeEntry({ name: "com.c/functions", description: "Deploy to AWS Lambda", packages });
    const parcels = makeEntry({ name: "com.d/parcels", description: "Track parcels of UPS and others", packages });
    const all = [laws, groups, lambda, parcels];
    expect(names("aws lambda", ...all)).toEqual(["com.c/functions", "com.a/homeschool-laws"]);
    expect(names("ups", ...all)).toEqual(["com.d/parcels", "com.b/groups"]);
  });

  test("a word that only looks like a plural finds itself first", () => {
    const redirect = makeEntry({ name: "com.a/redirects", title: "Redirect credits", packages });
    const redis = makeEntry({ name: "com.b/cache", description: "Keys in Redis", packages });
    expect(names("redis", redirect, redis)).toEqual(["com.b/cache", "com.a/redirects"]);
    // Also in a namespace, and real plurals find the singular
    const labs = makeEntry({ name: "io.github.redis-labs/mcp", packages });
    expect(names("redis", redirect, labs)[0]).toBe("io.github.redis-labs/mcp");
    const databricks = makeEntry({ name: "com.databricks/mcp", packages });
    expect(names("databricks sql", databricks)).toEqual(["com.databricks/mcp"]);
    const invoice = makeEntry({ name: "com.c/tool", title: "Invoice tool", packages });
    expect(names("invoices", invoice)).toEqual(["com.c/tool"]);
  });

  test("compounds and scripts without spaces are still found", () => {
    const figma = makeEntry({ name: "com.a/myfigmamcp", packages });
    expect(names("figma", figma)).toEqual(["com.a/myfigmamcp"]);
    const weather = makeEntry({ name: "com.b/w", title: "查询天气预报", packages });
    const other = makeEntry({ name: "com.c/w", description: "天气", packages });
    expect(names("天气", other, weather)).toEqual(["com.b/w", "com.c/w"]);
  });
});
