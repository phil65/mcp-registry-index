import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const rootDir = resolve(__dirname, "..");

const workDir = mkdtempSync(join(tmpdir(), "mcp-registry-index-pack-smoke-"));
let tarballPath = "";

try {
  // 1. Pack actual npm tarball
  const packOut = execFileSync("npm", ["pack", "--json"], {
    cwd: rootDir,
    encoding: "utf8",
  });
  const [{ filename }] = JSON.parse(packOut);
  tarballPath = resolve(rootDir, filename);
  console.log(`Packed ${filename}`);

  // 2. Install into isolated external consumer project
  const consumerDir = join(workDir, "consumer");
  execFileSync("mkdir", ["-p", consumerDir]);
  writeFileSync(
    join(consumerDir, "package.json"),
    JSON.stringify(
      {
        name: "mcp-registry-index-consumer-smoke",
        private: true,
        type: "module",
        dependencies: {
          "mcp-registry-index": `file:${tarballPath}`,
        },
      },
      null,
      2,
    ),
  );
  execFileSync("npm", ["install", "--no-audit", "--no-fund"], {
    cwd: consumerDir,
    stdio: "pipe",
  });

  // 3. External TypeScript typecheck under NodeNext AND Bundler with skipLibCheck: false & lib: ["ES2022", "DOM"]
  const consumerTs = `
import {
  createRegistryIndex,
  DEFAULT_INDEX_BASE_URL,
  dotInt8WithFloat32,
  getConnectableRemotes,
  getRemoteHeaderTemplate,
  getServerDisplayName,
  getServerIcon,
  normalizeVector,
  qualityOf,
  quantizeNormalizedInt8,
  remoteRequiredHeaders,
  ServerSearchIndex,
  toIndexedEntry,
  withoutBulkPublishers,
  type CacheAdapter,
  type FetchLike,
  type IndexedServerEntry,
  type IndexMeta,
  type RegistryHeader,
  type RegistryPackage,
  type RegistryRemote,
  type RegistryServer,
  type SearchOptions,
  type SearchResult,
  type VectorModelName,
} from "mcp-registry-index";
import { createFsCache } from "mcp-registry-index/node";

export const check = {
  createRegistryIndex,
  DEFAULT_INDEX_BASE_URL,
  dotInt8WithFloat32,
  getConnectableRemotes,
  getRemoteHeaderTemplate,
  getServerDisplayName,
  getServerIcon,
  normalizeVector,
  qualityOf,
  quantizeNormalizedInt8,
  remoteRequiredHeaders,
  ServerSearchIndex,
  toIndexedEntry,
  withoutBulkPublishers,
  createFsCache,
};
export type CheckTypes = [
  CacheAdapter,
  FetchLike,
  IndexedServerEntry,
  IndexMeta,
  RegistryHeader,
  RegistryPackage,
  RegistryRemote,
  RegistryServer,
  SearchOptions,
  SearchResult,
  VectorModelName,
];
`;
  writeFileSync(join(consumerDir, "check.ts"), consumerTs);

  const tscBin = resolve(rootDir, "node_modules/.bin/tsc");
  for (const mode of ["NodeNext", "Bundler"]) {
    const cfg = {
      compilerOptions: {
        strict: true,
        skipLibCheck: false,
        noEmit: true,
        target: "ES2022",
        lib: ["ES2022", "DOM"],
        module: mode === "NodeNext" ? "NodeNext" : "ESNext",
        moduleResolution: mode,
      },
      files: ["check.ts"],
    };
    const cfgPath = join(consumerDir, `tsconfig.${mode}.json`);
    writeFileSync(cfgPath, JSON.stringify(cfg, null, 2));
    execFileSync(tscBin, ["-p", cfgPath], { cwd: consumerDir, stdio: "pipe" });
    console.log(`PASS: TypeScript (${mode}, skipLibCheck: false)`);
  }

  // 4. Verify root export bundles cleanly for browser with ZERO node:* imports
  writeFileSync(
    join(consumerDir, "browser-entry.js"),
    `import {
  createRegistryIndex,
  ServerSearchIndex,
  toIndexedEntry,
  withoutBulkPublishers,
  normalizeVector,
  quantizeNormalizedInt8,
  dotInt8WithFloat32,
} from "mcp-registry-index";
console.log(
  createRegistryIndex,
  ServerSearchIndex,
  toIndexedEntry,
  withoutBulkPublishers,
  normalizeVector,
  quantizeNormalizedInt8,
  dotInt8WithFloat32,
);
`,
  );
  execFileSync(
    "bun",
    ["build", "browser-entry.js", "--target=browser", "--outfile=browser-bundle.js"],
    { cwd: consumerDir, stdio: "pipe" },
  );
  const bundleText = readFileSync(join(consumerDir, "browser-bundle.js"), "utf8");
  assert.equal(
    /node:[a-z0-9_/-]+/i.test(bundleText),
    false,
    "Browser bundle must contain ZERO node:* imports",
  );
  console.log(
    `PASS: Browser bundle clean (${(bundleText.length / 1024).toFixed(1)} KB, zero node:* imports)`,
  );

  // 5. External Node ESM runtime check (both "." and "./node")
  writeFileSync(
    join(consumerDir, "runtime-check.mjs"),
    `import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createRegistryIndex, toIndexedEntry } from "mcp-registry-index";
import { createFsCache } from "mcp-registry-index/node";

const entry = toIndexedEntry({
  server: {
    name: "com.stripe/mcp",
    title: "Stripe",
    description: "Payments API",
    remotes: [{ type: "streamable-http", url: "https://mcp.stripe.com" }],
  },
});
assert.ok(entry);

const dir = mkdtempSync(join(tmpdir(), "mcp-reg-ext-"));
try {
  const client = createRegistryIndex({
    baseUrl: "https://example.invalid",
    cache: createFsCache(dir),
    fetch: async (u) => {
      if (String(u).endsWith("/meta.json")) {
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
          { status: 200, headers: { ETag: '"ext-1"' } },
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
    },
  });
  const res = await client.search("stripe");
  assert.equal(res.entries[0]?.name, "com.stripe/mcp");
  console.log("PASS: External Node ESM runtime");
} finally {
  rmSync(dir, { recursive: true, force: true });
}
`,
  );
  execFileSync(process.execPath, [join(consumerDir, "runtime-check.mjs")], {
    cwd: consumerDir,
    stdio: "inherit",
  });
} finally {
  if (tarballPath) rmSync(tarballPath, { force: true });
  rmSync(workDir, { recursive: true, force: true });
}
