import { describe, expect, test } from "bun:test";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { buildIndex } from "../scripts/build-index.js";
import {
  getRemoteHeaderTemplate,
  remoteRequiredHeaders,
  toIndexedEntry,
  withoutBulkRemoteHosts,
  type IndexedServerEntry,
  type RegistryRemote,
  type RegistryServerEntry,
} from "../src/index.js";

function makeRaw(name: string, extra: Partial<RegistryServerEntry["server"]> = {}): RegistryServerEntry {
  return {
    server: { name, ...extra },
    _meta: {
      "io.modelcontextprotocol.registry/official": {
        status: "active",
        isLatest: true,
        updatedAt: "2026-06-01T00:00:00.000Z",
      },
    },
  };
}

describe("issue #1: withoutBulkRemoteHosts keeps host owner's own server", () => {
  test("preserves verified domain owner while removing wrapper entries on bulk host", () => {
    const entries: IndexedServerEntry[] = [];
    const owner = toIndexedEntry(
      makeRaw("com.apify/apify-mcp-server", {
        remotes: [{ type: "streamable-http", url: "https://mcp.apify.com/" }],
      }),
    )!;
    entries.push(owner);

    for (let i = 0; i < 5; i++) {
      entries.push(
        toIndexedEntry(
          makeRaw(`io.github.user${i}/actor-${i}`, {
            remotes: [{ type: "streamable-http", url: "https://mcp.apify.com/" }],
          }),
        )!,
      );
    }

    const removedHosts = new Map<string, number>();
    const kept = withoutBulkRemoteHosts(entries, 3, removedHosts);
    expect(kept.map((e) => e.name)).toEqual(["com.apify/apify-mcp-server"]);
    expect(removedHosts.get("mcp.apify.com")).toBe(5);
  });

  test("buildIndex logs removed bulk-host counts separately from bulk publishers", async () => {
    const outDir = await mkdtemp(path.join(tmpdir(), "mcp-reg-bulk-host-"));
    const logs: string[] = [];
    try {
      const servers: RegistryServerEntry[] = [
        makeRaw("com.apify/apify-mcp-server", {
          remotes: [{ type: "streamable-http", url: "https://mcp.apify.com/" }],
        }),
      ];
      for (let i = 0; i < 155; i++) {
        servers.push(
          makeRaw(`io.github.u${i}/wrap-${i}`, {
            remotes: [{ type: "streamable-http", url: "https://mcp.apify.com/" }],
          }),
        );
      }
      const res = await buildIndex({
        outDir,
        log: (msg) => logs.push(msg),
        fetchImpl: async () =>
          new Response(JSON.stringify({ servers, metadata: {} }), {
            status: 200,
            headers: { "content-type": "application/json" },
          }),
      });
      expect(res.meta.serverCount).toBe(1);
      expect(logs.some((l) => l.includes("mcp.apify.com"))).toBe(true);
    } finally {
      await rm(outDir, { recursive: true, force: true });
    }
  });
});

describe("issue #7: remoteRequiredHeaders handles template placeholders", () => {
  test("treats required headers with unresolved {placeholders} as required", () => {
    const remote: RegistryRemote = {
      type: "streamable-http",
      url: "https://example.com/mcp",
      headers: [
        { name: "Authorization", isRequired: true, isSecret: true, value: "Bearer {api_key}" },
        {
          name: "X-Defaulted-Template",
          isRequired: true,
          value: "Bearer {token}",
          variables: { token: { default: "demo-token" } },
        },
        {
          name: "X-Partial-Template",
          isRequired: true,
          default: "{scheme} {secret}",
          variables: {
            scheme: { default: "Token" },
            secret: { isSecret: true },
          },
        },
        { name: "X-Fixed", isRequired: true, value: "1" },
        { name: "X-Optional-Template", isRequired: false, value: "Bearer {opt_key}" },
      ],
    };

    expect(remoteRequiredHeaders(remote)).toEqual(["Authorization", "X-Partial-Template"]);
    expect(getRemoteHeaderTemplate(remote)["Authorization"]).toBe("Bearer {api_key}");
  });

  test("slimServer preserves variables on remote headers", () => {
    const entry = toIndexedEntry(
      makeRaw("com.example/auth", {
        remotes: [
          {
            type: "streamable-http",
            url: "https://example.com/mcp",
            headers: [
              {
                name: "Authorization",
                isRequired: true,
                isSecret: true,
                value: "Bearer {api_key}",
                variables: {
                  api_key: { description: "Your API key", isSecret: true, isRequired: true },
                },
              },
            ],
          },
        ],
      }),
    )!;
    expect(entry.server.remotes?.[0]?.headers?.[0]?.variables).toEqual({
      api_key: { description: "Your API key", isSecret: true, isRequired: true },
    });
  });
});

describe("issue #8: slimServer preserves env vars, arguments, URL variables, fileSha256, transport.url, and all packages", () => {
  test("keeps all required installation and connection metadata", () => {
    const raw = makeRaw("com.example/full", {
      remotes: [
        {
          type: "streamable-http",
          url: "https://{tenant}.example.com/mcp",
          variables: {
            tenant: { description: "Tenant slug", isRequired: true },
          },
        },
      ],
      packages: [
        {
          registryType: "npm",
          identifier: "@example/mcp",
          transport: { type: "streamable-http", url: "http://localhost:3000/mcp" },
          environmentVariables: [
            { name: "API_KEY", isRequired: true, isSecret: true },
            { name: "REGION", default: "us-east-1" },
          ],
          packageArguments: [{ type: "positional", value: "serve" }],
          runtimeArguments: [{ type: "named", name: "--experimental-sqlite" }],
        },
        {
          registryType: "mcpb",
          identifier: "https://example.com/x.mcpb",
          fileSha256: "d66e1234567890abcdef",
          transport: { type: "stdio" },
        },
        { registryType: "pypi", identifier: "ex-3", transport: { type: "stdio" } },
        { registryType: "oci", identifier: "ghcr.io/ex/4", transport: { type: "stdio" } },
        { registryType: "nuget", identifier: "Ex.Five", transport: { type: "stdio" } },
      ],
    });

    const entry = toIndexedEntry(raw)!;
    expect(entry.server.remotes?.[0]?.variables).toEqual({
      tenant: { description: "Tenant slug", isRequired: true },
    });
    expect(entry.server.packages).toHaveLength(5);
    expect(entry.server.packages?.[0]?.transport).toEqual({
      type: "streamable-http",
      url: "http://localhost:3000/mcp",
    });
    expect(entry.server.packages?.[0]?.environmentVariables).toEqual([
      { name: "API_KEY", isRequired: true, isSecret: true },
      { name: "REGION", default: "us-east-1" },
    ]);
    expect(entry.server.packages?.[0]?.packageArguments).toEqual([{ type: "positional", value: "serve" }]);
    expect(entry.server.packages?.[0]?.runtimeArguments).toEqual([{ type: "named", name: "--experimental-sqlite" }]);
    expect(entry.server.packages?.[1]?.fileSha256).toBe("d66e1234567890abcdef");
  });

  test("keeps allowed values, and headers and URL variables of a package that serves HTTP", () => {
    const transport = {
      type: "streamable-http",
      url: "http://localhost:{port}/mcp",
      headers: [{ name: "Authorization", isRequired: true, isSecret: true, value: "Bearer {token}" }],
      variables: { port: { default: "3000" } },
    };
    const environmentVariables = [{ name: "SCOPE", isRequired: true, choices: ["public", "participant"] }];
    const headers = [{ name: "X-Region", choices: ["eu", "us"] }];
    const entry = toIndexedEntry(
      makeRaw("com.example/choices", {
        remotes: [{ type: "sse", url: "https://example.com/sse", headers }],
        packages: [{ registryType: "npm", identifier: "x", transport, environmentVariables }],
      }),
    )!;
    expect(entry.server.remotes?.[0]?.headers).toEqual(headers);
    expect(entry.server.packages).toEqual([{ registryType: "npm", identifier: "x", transport, environmentVariables }]);
  });
});

/** Builds the index of `servers`; returns the page, its items by name and its `buildConfigSnippet`. */
async function buildPage(servers: RegistryServerEntry[]) {
  const outDir = await mkdtemp(path.join(tmpdir(), "mcp-reg-browser-"));
  try {
    await buildIndex({
      outDir,
      log: () => {},
      fetchImpl: async () => Response.json({ servers, metadata: {} }),
    });
    const html = await readFile(path.join(outDir, "index.html"), "utf8");
    const items = JSON.parse(await readFile(path.join(outDir, "browser.json"), "utf8")) as Record<string, unknown>[];
    const from = html.indexOf("function buildConfigSnippet");
    const snippetFn = new Function(
      `${html.slice(from, html.indexOf("function openModal"))}; return buildConfigSnippet;`,
    )() as (it: Record<string, unknown>) => string;
    return { html, byName: new Map(items.map((it) => [String(it["n"]), it])), snippetFn };
  } finally {
    await rm(outDir, { recursive: true, force: true });
  }
}

describe("issue #9 & #7: browser page snippets and verified domain flag", () => {
  test("renders usable snippets for oci, nuget, cargo, mcpb, templated headers, and marks own-domain servers as verified", async () => {
    const servers: RegistryServerEntry[] = [
      makeRaw("com.example/oci", {
        packages: [{ registryType: "oci", identifier: "ghcr.io/org/srv:v1", transport: { type: "stdio" } }],
      }),
      makeRaw("com.example/nuget", {
        packages: [{ registryType: "nuget", identifier: "My.Mcp", transport: { type: "stdio" } }],
      }),
      makeRaw("com.example/cargo", {
        packages: [{ registryType: "cargo", identifier: "my-mcp-cli", transport: { type: "stdio" } }],
      }),
      makeRaw("com.example/mcpb", {
        packages: [{ registryType: "mcpb", identifier: "https://example.com/srv.mcpb", transport: { type: "stdio" } }],
      }),
      makeRaw("com.example/own-domain", {
        remotes: [
          {
            type: "streamable-http",
            url: "https://mcp.example.com/mcp",
            headers: [{ name: "Authorization", isRequired: true, isSecret: true, value: "Bearer {api_key}" }],
          },
        ],
      }),
    ];

    const { html, byName, snippetFn } = await buildPage(servers);

    const ociCfg = JSON.parse(snippetFn(byName.get("com.example/oci")!)) as {
      mcpServers: Record<string, { command: string; args: string[] }>;
    };
    expect(ociCfg.mcpServers["oci"]).toEqual({
      command: "docker",
      args: ["run", "-i", "--rm", "ghcr.io/org/srv:v1"],
    });

    const nugetCfg = JSON.parse(snippetFn(byName.get("com.example/nuget")!)) as {
      mcpServers: Record<string, { command: string; args: string[] }>;
    };
    expect(nugetCfg.mcpServers["nuget"]).toEqual({
      command: "dnx",
      args: ["My.Mcp", "--yes"],
    });

    const cargoSnippet = snippetFn(byName.get("com.example/cargo")!);
    expect(cargoSnippet).toContain("cargo install my-mcp-cli");
    expect(cargoSnippet).not.toContain('"command": "cargo"');

    const mcpbSnippet = snippetFn(byName.get("com.example/mcpb")!);
    expect(mcpbSnippet).toContain("https://example.com/srv.mcpb");
    expect(mcpbSnippet).not.toContain('"command": "mcpb"');

    // Issue #7: templated header value included in browser snippet
    const ownItem = byName.get("com.example/own-domain")!;
    const ownCfg = JSON.parse(snippetFn(ownItem)) as {
      mcpServers: Record<string, { headers?: Record<string, string> }>;
    };
    expect(ownCfg.mcpServers["own-domain"]?.headers).toEqual({
      Authorization: "Bearer {api_key}",
    });

    // Issue #9: explicit verified domain flag even with quality === 2.0
    expect(ownItem["q"]).toBe(2);
    expect(ownItem["v"]).toBe(1);
    expect(html).not.toContain("it.q < 2.5");
    expect(html).not.toContain("it.q >= 2.5");
  });

  test("snippets of packages contain the environment variables and arguments the server needs", async () => {
    const environmentVariables = [
      { name: "API_KEY", isRequired: true, isSecret: true },
      { name: "REGION", isRequired: true, default: "eu" },
      { name: "MODE", value: "stdio" },
      { name: "DEBUG", default: "0" },
      { name: "CACHE_DIR", value: "{dir}", variables: { dir: { description: "Optional" } } },
    ];
    const packageArguments = [
      { type: "positional", value: "mcp" },
      { type: "named", name: "--config", isRequired: true, format: "filepath" },
      { type: "named", name: "--root", value: "{root}", variables: { root: { isRequired: true } } },
      { type: "named", name: "--api", value: "http://{host}/", variables: { host: { default: "localhost" } } },
      { type: "named", name: "--local", isRequired: true, format: "boolean" },
      { type: "positional", valueHint: "project_dir", isRequired: true },
      { type: "named", name: "--port", format: "number", default: "80" },
    ];
    const env = { API_KEY: "<YOUR_API_KEY>", REGION: "eu", MODE: "stdio" };
    const args = "mcp --config <YOUR_CONFIG> --root {root} --api http://localhost/ --local <YOUR_PROJECT_DIR>".split(
      " ",
    );
    const types = ["npm", "pypi", "oci", "nuget", "cargo"];
    const { byName, snippetFn } = await buildPage(
      types.map((registryType) =>
        makeRaw(`com.example/${registryType}`, {
          packages: [{ registryType, identifier: "srv", environmentVariables, packageArguments }],
        }),
      ),
    );
    const config = (type: string) =>
      (JSON.parse(snippetFn(byName.get(`com.example/${type}`)!)) as { mcpServers: unknown }).mcpServers;
    expect(config("npm")).toEqual({ npm: { command: "npx", args: ["-y", "srv", ...args], env } });
    expect(config("pypi")).toEqual({ pypi: { command: "uvx", args: ["srv", ...args], env } });
    const passed = ["-e", "API_KEY", "-e", "REGION", "-e", "MODE"];
    expect(config("oci")).toEqual({
      oci: { command: "docker", args: ["run", "-i", "--rm", ...passed, "srv", ...args], env },
    });
    expect(config("nuget")).toEqual({ nuget: { command: "dnx", args: ["srv", "--yes", "--", ...args], env } });
    expect(snippetFn(byName.get("com.example/cargo")!).split("\n").slice(1)).toEqual([
      "cargo install srv",
      `# Arguments: ${args.join(" ")}`,
      "# Environment: API_KEY=<YOUR_API_KEY>",
      "# Environment: REGION=eu",
      "# Environment: MODE=stdio",
    ]);
  });
});

describe("search of the browser page", () => {
  /** Runs the page's `runFilter` on its items without a DOM. */
  function searchPage(html: string, items: Record<string, unknown>[], query: string, filter = "all"): string[] {
    const from = html.indexOf("function colorFor");
    const run = new Function(
      "raw",
      "searchInput",
      "activeFilter",
      `let items, filtered, shown, fullLoaded = true;
      const sortSelect = { value: "quality" }, grid = {}, statusLine = {}, renderMore = () => {};
      ${html.slice(from, html.indexOf("function makeIcon"))}
      items = prep(raw);
      runFilter();
      return filtered.map((it) => it.n);`,
    ) as (raw: unknown, searchInput: { value: string }, activeFilter: string) => string[];
    return run(items, { value: query }, filter);
  }

  test("finds registry names, words of any script, and only stdio packages with that filter", async () => {
    const npm = (type: string) => ({ registryType: "npm", identifier: "x", transport: { type } });
    const own = { type: "streamable-http", url: "https://mcp.acme-company.com/mcp" };
    const { html, byName } = await buildPage([
      makeRaw("com.acme-company/notion-mcp-server", {
        title: "MCP server for com.notion",
        repository: { url: "https://github.com/a/b" },
        remotes: [own],
      }),
      makeRaw("com.notion/mcp", { remotes: [{ ...own, url: "https://notion.example.com/mcp" }] }),
      makeRaw("io.github.x/tianqi", { title: "查询天气预报", packages: [npm("streamable-http")] }),
      makeRaw("io.github.y/погода", { description: "Прогноз погоды", packages: [npm("stdio")] }),
    ]);
    const search = (query: string, filter?: string) => searchPage(html, [...byName.values()], query, filter);

    expect(search("com.notion/mcp")[0]).toBe("com.notion/mcp");
    expect(search("notion mcp server")[0]).toBe("com.notion/mcp");
    expect(search("天气")).toEqual(["io.github.x/tianqi"]);
    expect(search("Погода")).toEqual(["io.github.y/погода"]);
    // "server" alone finds nothing more than what is asked for
    expect(search("погода mcp server")).toEqual(["io.github.y/погода"]);
    expect(search("", "stdio")).toEqual(["io.github.y/погода"]);
  });
});

describe("issue #21: browser page validates http/https scheme for websiteUrl and repository.url", () => {
  /** Runs the rendered page's `openModal` with a minimal fake DOM and returns created anchor hrefs. */
  function openModalAnchors(html: string, item: Record<string, unknown>): { href: string; text: string }[] {
    const anchors: { href: string; text: string }[] = [];
    const from = html.indexOf("function openModal");
    const to = html.indexOf('modalBackdrop.addEventListener("click"');
    const makeEl = (tag: string) => {
      const el = {
        tag,
        className: "",
        href: "",
        target: "",
        rel: "",
        textContent: "",
        style: { cssText: "" },
        childNodes: [] as unknown[],
        append(...nodes: unknown[]) {
          this.childNodes.push(...nodes);
        },
        appendChild(node: unknown) {
          this.childNodes.push(node);
          return node;
        },
        addEventListener() {},
      };
      return el;
    };
    const modalContent = makeEl("div");
    const fakeDoc = {
      createElement(tag: string) {
        const el = makeEl(tag);
        if (tag === "a") {
          anchors.push({
            get href() {
              return el.href;
            },
            get text() {
              return el.textContent;
            },
          });
        }
        return el;
      },
    };
    const run = new Function(
      "document",
      "modalContent",
      "modalBackdrop",
      "makeIcon",
      "buildConfigSnippet",
      "it",
      `${html.slice(from, to)}\nopenModal(it);`,
    ) as (...args: unknown[]) => void;
    run(
      fakeDoc,
      modalContent,
      { classList: { add() {}, remove() {} } },
      () => makeEl("div"),
      () => "{}",
      item,
    );
    return anchors;
  }

  test("strips non-http(s) websiteUrl and repository.url in browser.json, top.json, and openModal", async () => {
    const outDir = await mkdtemp(path.join(tmpdir(), "mcp-reg-url-scheme-"));
    try {
      const servers: RegistryServerEntry[] = [
        makeRaw("com.example/safe", {
          websiteUrl: "https://example.com/docs",
          repository: { url: "http://git.example.com/org/repo" },
          remotes: [{ type: "streamable-http", url: "https://mcp.example.com/mcp" }],
        }),
        makeRaw("com.example/xss-js", {
          websiteUrl: "javascript:alert(1)",
          repository: { url: "JAVASCRIPT:alert(2)" },
          remotes: [{ type: "streamable-http", url: "https://mcp.example.com/mcp" }],
        }),
        makeRaw("com.example/xss-data", {
          websiteUrl: "data:text/html,<script>alert(1)</script>",
          repository: { url: "vbscript:msgbox(1)" },
          remotes: [{ type: "streamable-http", url: "https://mcp.example.com/mcp" }],
        }),
        makeRaw("com.example/invalid", {
          websiteUrl: "/relative/path",
          repository: { url: "file:///etc/passwd" },
          remotes: [{ type: "streamable-http", url: "https://mcp.example.com/mcp" }],
        }),
      ];

      await buildIndex({
        outDir,
        log: () => {},
        fetchImpl: async () => Response.json({ servers, metadata: {} }),
      });

      const html = await readFile(path.join(outDir, "index.html"), "utf8");
      const browserItems = JSON.parse(await readFile(path.join(outDir, "browser.json"), "utf8")) as Record<
        string,
        unknown
      >[];
      const topItems = JSON.parse(await readFile(path.join(outDir, "top.json"), "utf8")) as Record<string, unknown>[];

      for (const list of [browserItems, topItems]) {
        const byName = new Map(list.map((it) => [String(it["n"]), it]));
        expect(byName.get("com.example/safe")?.["web"]).toBe("https://example.com/docs");
        expect(byName.get("com.example/safe")?.["repo"]).toBe("http://git.example.com/org/repo");

        for (const bad of ["com.example/xss-js", "com.example/xss-data", "com.example/invalid"]) {
          expect(byName.get(bad)?.["web"]).toBeUndefined();
          expect(byName.get(bad)?.["repo"]).toBeUndefined();
        }
      }

      // Defensive check directly in openModal even if untrusted URLs reach the browser JSON
      expect(
        openModalAnchors(html, {
          n: "com.example/untrusted",
          s: "untrusted",
          d: "",
          q: 0,
          u: "2026-06-01",
          web: "javascript:alert(1)",
          repo: "data:text/html,<script>alert(1)</script>",
        }),
      ).toEqual([]);

      expect(
        openModalAnchors(html, {
          n: "com.example/trusted",
          s: "trusted",
          d: "",
          q: 0,
          u: "2026-06-01",
          web: "https://example.com/docs",
          repo: "http://git.example.com/org/repo",
        }),
      ).toEqual([
        { href: "https://example.com/docs", text: "Website ↗" },
        { href: "http://git.example.com/org/repo", text: "Repository ↗" },
      ]);
    } finally {
      await rm(outDir, { recursive: true, force: true });
    }
  });
});
